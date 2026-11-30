"""Unit tests for CompactHazardUNet architecture and ONNX export equivalence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from src.data.ingest import build_solar_geometry
from src.models.hazard_unet import CompactHazardUNet, build_optical_solar_features


def test_optical_solar_features_and_unet_forward() -> None:
    geom = build_solar_geometry(
        product_id="TEST",
        instrument="CH2-OHRC",
        source_mode="ch2_ohrc_pds4",
        acquisition_utc="2023-07-03T04:18:08Z",
        pixel_scale_m=0.25,
        solar_incidence_deg=73.84,
        solar_azimuth_deg=328.0,
    )
    img = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    feats = build_optical_solar_features(img, geom.__dict__)
    assert feats.shape == (3, 64, 64)

    model = CompactHazardUNet(in_channels=3, num_classes=3, base_channels=16)
    model.eval()
    x = torch.from_numpy(feats).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (1, 3, 64, 64)
    assert sum(p.numel() for p in model.parameters()) < 200_000


def test_onnx_export_numerical_parity(tmp_path: Path) -> None:
    model = CompactHazardUNet(in_channels=3, num_classes=3, base_channels=16)
    model.eval()
    dummy = torch.randn(1, 3, 64, 64, dtype=torch.float32)
    onnx_path = tmp_path / "test_unet.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        opset_version=17,
        input_names=["optical_solar_input"],
        output_names=["hazard_logits"],
    )
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"optical_solar_input": dummy.numpy()})[0]
    with torch.no_grad():
        pt_out = model(dummy).numpy()
    assert np.allclose(pt_out, ort_out, atol=1e-4)
