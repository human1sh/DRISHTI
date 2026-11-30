"""Physics-aware lunar rover Traversability Cost Map.

Fuses Stage 1 predicted hazard probabilities (`crater`, `boulder`, `deep_shadow`)
with co-registered ISRO TMC-2 DEM slope (and Frankot-Chellappa SfS slope fallback):
    cost = w_slope * (slope / max_slope_deg) + w_hazard * p_hazard + w_shadow * p_shadow
while hard-masking slopes exceeding the rover tip-over limit (`> 15 deg`) and sensor borders.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from scipy.ndimage import binary_dilation

from src.data.audit import compute_terrain_slope_deg
from src.data.ingest import SensorCoRegisteredDEM, normalize_ohrc_patch
from src.models.hazard_unet import build_optical_solar_features
from src.physics.photometry import reconstruct_sfs_dem_and_slope


def _block_max_downsample(arr: np.ndarray, factor: int) -> np.ndarray:
    """Conservative max-pooling downsample so small boulders/steep rims are never averaged away."""
    if factor <= 1:
        return arr.astype(np.float32)
    h, w = arr.shape
    nh, nw = h // factor, w // factor
    trimmed = arr[: nh * factor, : nw * factor]
    return trimmed.reshape(nh, factor, nw, factor).max(axis=(1, 3)).astype(np.float32)


def build_traversability_map(
    slope_deg: np.ndarray,
    pred_probs: np.ndarray,
    cfg: dict[str, Any],
    pixel_scale_m: float = 0.25,
) -> dict[str, Any]:
    """Build downsampled conservative traversability cost grid and impassable mask."""
    pcfg = cfg["planning"]
    factor = int(pcfg["grid_downsample"])
    max_slope = float(pcfg["max_slope_deg"])
    w_slope = float(pcfg["w_slope"])
    w_hazard = float(pcfg["w_hazard"])
    w_shadow = float(pcfg["w_shadow"])
    clearance = int(pcfg["clearance_radius_cells"])

    slope_grid = _block_max_downsample(slope_deg, factor)
    p_crater = _block_max_downsample(pred_probs[0], factor)
    p_boulder = _block_max_downsample(pred_probs[1], factor)
    p_shadow = _block_max_downsample(pred_probs[2], factor)
    hazard_grid = np.clip(np.maximum(p_crater, p_boulder), 0.0, 1.0)

    hard_slope_mask = slope_grid > max_slope
    impassable = binary_dilation(hard_slope_mask, iterations=clearance) if clearance > 0 else hard_slope_mask

    slope_norm = np.clip(slope_grid / max(max_slope, 1e-6), 0.0, 1.0)
    cost_map = (w_slope * slope_norm + w_hazard * hazard_grid + w_shadow * p_shadow).astype(np.float32)
    cost_map = np.where(impassable, np.inf, np.clip(cost_map, 0.0, 1.0)).astype(np.float32)

    return {
        "cost_map": cost_map,
        "impassable": impassable,
        "hard_slope_mask": hard_slope_mask,
        "slope_grid": slope_grid,
        "hazard_grid": hazard_grid,
        "shadow_grid": p_shadow,
        "cell_size_m": float(pixel_scale_m * factor),
        "downsample_factor": factor,
    }


@torch.no_grad()
def build_streaming_strip_traversability(
    mm: np.memmap,
    solar: dict[str, Any],
    predict_patch_fn,
    cfg: dict[str, Any],
    tmc2_dem_path: str | list[str] | None = None,
    geometry_csv: str | None = None,
    model: torch.nn.Module | None = None,
    ort_session: Any = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Stream full-strip OHRC inference tile-by-tile directly into a downsampled traversability grid.

    Uses ONNX Runtime FP32 when `ort_session` is supplied (3-6x faster than PyTorch CPU with ~4e-6
    probability parity) or batched PyTorch inference via `model`, with co-registered TMC-2 + SfS slope.
    """
    pcfg = cfg["planning"]
    factor = int(pcfg["grid_downsample"])
    tile_size = int(cfg["tiling"]["tile_size"])
    if tile_size % factor != 0:
        raise ValueError(f"tile_size ({tile_size}) must be divisible by grid_downsample ({factor}).")

    h, w = mm.shape
    gh, gw = h // factor, w // factor
    scale_m = float(solar["pixel_scale_m"])
    shadow_dn_thr = float(cfg["labeling"]["deep_shadow_max_dn"])

    slope_grid = np.zeros((gh, gw), dtype=np.float32)
    hazard_grid = np.zeros((gh, gw), dtype=np.float32)
    shadow_grid = np.zeros((gh, gw), dtype=np.float32)
    invalid_border = np.zeros((gh, gw), dtype=bool)

    # Co-register TMC-2 DEM on the exact (gh, gw) planning grid if available
    dem_valid_grid = np.zeros((gh, gw), dtype=bool)
    if tmc2_dem_path and geometry_csv:
        tmc2_list = [tmc2_dem_path] if isinstance(tmc2_dem_path, str) else list(tmc2_dem_path)
        coreg = SensorCoRegisteredDEM(geometry_csv, tmc2_list)
        dem_g, dem_v = coreg.sample_window(0, gh * factor, 0, gw * factor, step=factor)
        dem_g = dem_g[:gh, :gw]
        dem_valid_grid = dem_v[:gh, :gw]
        slope_grid = compute_terrain_slope_deg(dem_g, scale_m * factor)

    pending_coords: list[tuple[int, int, int, int, int, int, np.ndarray]] = []

    ort_input_name = ort_session.get_inputs()[0].name if ort_session is not None else None

    def _flush_batch() -> None:
        if not pending_coords:
            return
        if ort_session is not None:
            feats = np.stack([build_optical_solar_features(item[6], solar) for item in pending_coords], axis=0)
            logits_np = ort_session.run(None, {ort_input_name: feats})[0]
            probs_batch = (1.0 / (1.0 + np.exp(-np.clip(logits_np, -30.0, 30.0)))).astype(np.float32)
        elif model is not None:
            feats = np.stack([build_optical_solar_features(item[6], solar) for item in pending_coords], axis=0)
            logits = model(torch.from_numpy(feats))
            probs_batch = torch.sigmoid(logits).cpu().numpy()
        else:
            probs_batch = np.stack([predict_patch_fn(item[6], solar) for item in pending_coords], axis=0)

        for idx, (gr0, gr1, gc0, gc1, oh, ow, _) in enumerate(pending_coords):
            probs = probs_batch[idx][:, :oh, :ow]
            p_haz = np.maximum(probs[0], probs[1])
            hazard_grid[gr0:gr1, gc0:gc1] = _block_max_downsample(p_haz, factor)[: gr1 - gr0, : gc1 - gc0]
            shadow_grid[gr0:gr1, gc0:gc1] = _block_max_downsample(probs[2], factor)[: gr1 - gr0, : gc1 - gc0]
        pending_coords.clear()

    for r0 in range(0, gh * factor, tile_size):
        r1 = min(gh * factor, r0 + tile_size)
        gr0, gr1 = r0 // factor, r1 // factor
        for c0 in range(0, gw * factor, tile_size):
            c1 = min(gw * factor, c0 + tile_size)
            gc0, gc1 = c0 // factor, c1 // factor
            patch = normalize_ohrc_patch(np.asarray(mm[r0:r1, c0:c1]))

            if not np.any(patch > 0.0):
                invalid_border[gr0:gr1, gc0:gc1] = True
                continue

            # Check if tile is purely deep PSR shadow (no sunlit features)
            if float(patch.max()) <= shadow_dn_thr:
                shadow_grid[gr0:gr1, gc0:gc1] = 1.0
                hazard_grid[gr0:gr1, gc0:gc1] = 0.0
                continue

            # Fill SfS slope where TMC-2 DEM has voids (or no TMC-2 available)
            if not np.all(dem_valid_grid[gr0:gr1, gc0:gc1]):
                _, s_patch = reconstruct_sfs_dem_and_slope(
                    patch, solar, smooth_sigma=1.5, sunlit_shadow_dn=shadow_dn_thr
                )
                s_down = _block_max_downsample(s_patch, factor)[: gr1 - gr0, : gc1 - gc0]
                local_mask = ~dem_valid_grid[gr0:gr1, gc0:gc1]
                slope_grid[gr0:gr1, gc0:gc1][local_mask] = s_down[local_mask]

            # Pad partial edge patches to full (tile_size, tile_size) so batched tensors stack uniformly
            oh, ow = patch.shape
            ph = max(0, tile_size - oh)
            pw = max(0, tile_size - ow)
            patch_in = np.pad(patch, ((0, ph), (0, pw)), mode="reflect") if (ph > 0 or pw > 0) else patch

            if ort_session is not None or model is not None:
                pending_coords.append((gr0, gr1, gc0, gc1, oh, ow, patch_in))
                if len(pending_coords) >= batch_size:
                    _flush_batch()
            else:
                probs = predict_patch_fn(patch_in, solar)[:, :oh, :ow]
                p_haz = np.maximum(probs[0], probs[1])
                hazard_grid[gr0:gr1, gc0:gc1] = _block_max_downsample(p_haz, factor)[: gr1 - gr0, : gc1 - gc0]
                shadow_grid[gr0:gr1, gc0:gc1] = _block_max_downsample(probs[2], factor)[: gr1 - gr0, : gc1 - gc0]

    _flush_batch()

    max_slope = float(pcfg["max_slope_deg"])
    w_slope = float(pcfg["w_slope"])
    w_hazard = float(pcfg["w_hazard"])
    w_shadow = float(pcfg["w_shadow"])
    clearance = int(pcfg["clearance_radius_cells"])

    hard_slope_mask = slope_grid > max_slope
    impassable = (binary_dilation(hard_slope_mask, iterations=clearance) if clearance > 0 else hard_slope_mask) | invalid_border
    slope_norm = np.clip(slope_grid / max(max_slope, 1e-6), 0.0, 1.0)
    cost_map = (w_slope * slope_norm + w_hazard * hazard_grid + w_shadow * shadow_grid).astype(np.float32)
    cost_map = np.where(impassable, np.inf, np.clip(cost_map, 0.0, 1.0)).astype(np.float32)

    return {
        "cost_map": cost_map,
        "impassable": impassable,
        "hard_slope_mask": hard_slope_mask,
        "slope_grid": slope_grid,
        "hazard_grid": hazard_grid,
        "shadow_grid": shadow_grid,
        "tmc2_valid_grid": dem_valid_grid,
        "cell_size_m": float(scale_m * factor),
        "downsample_factor": factor,
    }
