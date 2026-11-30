"""Compact MobileNet-style Depthwise-Separable U-Net for Lunar Hazard Segmentation.

Takes monocular optical input enriched with purely image-derived solar-frame directional
gradients `(intensity, dI/d_sun, dI/d_perp)` — zero DTM leakage at inference — and predicts
pixel-level probabilities for `[crater, boulder, deep_shadow]`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.config import resolve_path


def build_optical_solar_features(image: np.ndarray, solar: dict[str, Any]) -> np.ndarray:
    """Build 3-channel `(3, H, W)` optical-only tensor in the solar illumination frame.

    Channels:
      0: Normalized panchromatic reflectance `I` in [0, 1]
      1: Spatial gradient projected along sun vector `dI/d_sun` (captures rim/boulder polarity)
      2: Spatial gradient perpendicular to sun vector `dI/d_perp`
    """
    img = image.astype(np.float32)
    gy, gx = np.gradient(img)
    sx, sy = solar["sun_vector_xy"]
    # Perpendicular unit vector (-sy, sx)
    g_sun = np.clip((gx * sx + gy * sy) * 4.0, -1.0, 1.0)
    g_perp = np.clip((gx * (-sy) + gy * sx) * 4.0, -1.0, 1.0)
    return np.stack([img, g_sun, g_perp], axis=0).astype(np.float32)


class DepthwiseSeparableConv(nn.Module):
    """MobileNet-style depthwise separable conv block with BatchNorm + SiLU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CompactHazardUNet(nn.Module):
    """Lightweight U-Net (64,707 params at base_channels=16) for embedded optical hazard estimation."""

    def __init__(self, in_channels: int = 3, num_classes: int = 3, base_channels: int = 16) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8

        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(inplace=True),
            DepthwiseSeparableConv(c1, c1),
        )
        self.enc2 = nn.Sequential(nn.MaxPool2d(2), DepthwiseSeparableConv(c1, c2), DepthwiseSeparableConv(c2, c2))
        self.enc3 = nn.Sequential(nn.MaxPool2d(2), DepthwiseSeparableConv(c2, c3), DepthwiseSeparableConv(c3, c3))
        self.bottleneck = nn.Sequential(
            nn.MaxPool2d(2), DepthwiseSeparableConv(c3, c4), DepthwiseSeparableConv(c4, c4)
        )

        self.dec3 = nn.Sequential(DepthwiseSeparableConv(c4 + c3, c3), DepthwiseSeparableConv(c3, c3))
        self.dec2 = nn.Sequential(DepthwiseSeparableConv(c3 + c2, c2), DepthwiseSeparableConv(c2, c2))
        self.dec1 = nn.Sequential(DepthwiseSeparableConv(c2 + c1, c1), DepthwiseSeparableConv(c1, c1))
        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        b = self.bottleneck(e3)

        u3 = F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))

        u2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))

        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))
        return self.head(d1)


class LunarTileDataset(Dataset):
    """PyTorch Dataset loading non-overlapping OHRC tiles with per-strip solar geometry."""

    def __init__(
        self,
        tile_records: list[dict[str, Any]],
        default_solar: dict[str, Any] | None = None,
        augment: bool = False,
    ) -> None:
        self.records = tile_records
        self.default_solar = default_solar
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        data = np.load(rec["path"])
        img = data["image"].astype(np.float32)
        mask = data["mask"].astype(np.float32)
        solar = rec.get("solar") or self.default_solar
        assert solar is not None, "Tile record missing solar geometry metadata."

        if self.augment:
            gain = np.random.uniform(0.90, 1.10)
            bias = np.random.uniform(-0.03, 0.03)
            img = np.clip(img * gain + bias, 0.0, 1.0)
            if np.random.rand() < 0.35:
                noise = np.random.normal(0.0, 0.01, size=img.shape).astype(np.float32)
                img = np.clip(img + noise, 0.0, 1.0)

        feats = build_optical_solar_features(img, solar)
        return torch.from_numpy(feats), torch.from_numpy(mask)


def _soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(0, 2, 3))
    denom = probs.sum(dim=(0, 2, 3)) + targets.sum(dim=(0, 2, 3))
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_hazard_unet(cfg: dict[str, Any]) -> dict[str, Any]:
    """Train CompactHazardUNet on leak-free train blocks and select best checkpoint on val blocks."""
    _seed_everything(int(cfg["project"]["seed"]))

    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    with open(processed_dir / "tiles_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    solar = manifest.get("solar")
    train_tiles = [t for t in manifest["tiles"] if t["split"] == "train"]
    val_tiles = [t for t in manifest["tiles"] if t["split"] == "val"]

    train_ds = LunarTileDataset(train_tiles, default_solar=solar, augment=True)
    val_ds = LunarTileDataset(val_tiles, default_solar=solar, augment=False)

    tcfg = cfg["training"]
    device = torch.device(tcfg.get("device", "cpu"))
    train_loader = DataLoader(train_ds, batch_size=int(tcfg["batch_size"]), shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=int(tcfg["batch_size"]), shuffle=False, num_workers=0)

    # Compute capped positive class weights from training tiles only (zero val/test leakage)
    pos_counts = np.zeros(3, dtype=np.float64)
    total_px = 0.0
    for rec in train_tiles:
        m = np.load(rec["path"])["mask"]
        pos_counts += m.sum(axis=(1, 2))
        total_px += float(m.shape[1] * m.shape[2])
    pos_frac = np.clip(pos_counts / max(total_px, 1.0), 1e-4, 0.99)
    pos_weights = np.clip((1.0 - pos_frac) / pos_frac, 1.0, float(tcfg["pos_weight_cap"]))
    pos_weight_tensor = torch.tensor(pos_weights, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    model = CompactHazardUNet(
        in_channels=3,
        num_classes=3,
        base_channels=int(tcfg["base_channels"]),
    ).to(device)
    num_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    epochs = int(tcfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    models_dir = resolve_path(cfg, cfg["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    best_path = models_dir / "drishti_hazard_unet_best.pt"

    history: list[dict[str, float]] = []
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight_tensor)
            dice = _soft_dice_loss(logits, y)
            loss = 0.5 * bce + 0.5 * dice
            loss.backward()
            optimizer.step()
            train_loss_sum += float(loss.item()) * x.size(0)
        scheduler.step()

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight_tensor)
                dice = _soft_dice_loss(logits, y)
                val_loss_sum += float((0.5 * bce + 0.5 * dice).item()) * x.size(0)

        tr_loss = train_loss_sum / max(len(train_ds), 1)
        va_loss = val_loss_sum / max(len(val_ds), 1)
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 5), "val_loss": round(va_loss, 5)})

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "base_channels": int(tcfg["base_channels"]),
                    "num_params": num_params,
                    "epoch": epoch,
                    "val_loss": va_loss,
                },
                best_path,
            )

    summary = {
        "model_path": str(best_path),
        "num_params": num_params,
        "epochs": epochs,
        "best_val_loss": round(best_val_loss, 5),
        "pos_weights": [round(float(w), 3) for w in pos_weights],
        "history": history,
    }
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def load_trained_unet(model_path: str | Path, device: str = "cpu") -> CompactHazardUNet:
    """Load trained CompactHazardUNet checkpoint."""
    ckpt = torch.load(model_path, map_location=device, weights_only=True)
    model = CompactHazardUNet(in_channels=3, num_classes=3, base_channels=int(ckpt["base_channels"]))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_tile_unet(model: CompactHazardUNet, image: np.ndarray, solar: dict[str, Any]) -> np.ndarray:
    """Predict `(3, H, W)` float32 probabilities for a single lunar tile."""
    feats = build_optical_solar_features(image, solar)
    x = torch.from_numpy(feats).unsqueeze(0)
    probs = torch.sigmoid(model(x)).squeeze(0).cpu().numpy()
    return probs.astype(np.float32)


@torch.no_grad()
def predict_full_scene_unet(
    model: CompactHazardUNet,
    ortho: np.ndarray,
    solar: dict[str, Any],
    tile_size: int = 256,
) -> np.ndarray:
    """Run non-overlapping tiled inference over the full lunar orthophoto."""
    h, w = ortho.shape
    out = np.zeros((3, h, w), dtype=np.float32)
    for r0 in range(0, h, tile_size):
        r1 = min(h, r0 + tile_size)
        for c0 in range(0, w, tile_size):
            c1 = min(w, c0 + tile_size)
            patch = ortho[r0:r1, c0:c1]
            # Pad edge patches if needed to multiple of 8
            ph = (8 - patch.shape[0] % 8) % 8
            pw = (8 - patch.shape[1] % 8) % 8
            if ph > 0 or pw > 0:
                patch_in = np.pad(patch, ((0, ph), (0, pw)), mode="reflect")
            else:
                patch_in = patch
            probs = predict_tile_unet(model, patch_in, solar)
            out[:, r0:r1, c0:c1] = probs[:, : r1 - r0, : c1 - c0]
    return out
