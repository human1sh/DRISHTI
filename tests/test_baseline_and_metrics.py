"""Unit tests for Stage 1 solar-geometry baseline and hazard evaluation metrics."""

from __future__ import annotations

import numpy as np

from src.config import load_config
from src.data.ingest import build_solar_geometry
from src.eval.metrics import evaluate_hazard_predictions
from src.models.solar_baseline import SolarGeometryBaseline


def test_solar_baseline_output_shape_and_bounds() -> None:
    cfg = load_config()
    geom = build_solar_geometry(
        product_id="UNIT",
        instrument="CH2-OHRC",
        source_mode="ch2_ohrc_pds4",
        acquisition_utc="2023-07-03T04:18:08Z",
        pixel_scale_m=0.25,
        solar_incidence_deg=73.84,
        solar_azimuth_deg=328.0,
    )
    baseline = SolarGeometryBaseline(cfg, geom.__dict__)
    rng = np.random.default_rng(0)
    tile = np.clip(rng.normal(0.45, 0.12, size=(128, 128)), 0.01, 0.99).astype(np.float32)
    tile[20:40, 20:40] = 0.02  # cast shadow patch

    probs = baseline.predict_tile(tile)
    assert probs.shape == (3, 128, 128)
    assert probs.dtype == np.float32
    assert float(probs.min()) >= 0.0
    assert float(probs.max()) <= 1.0
    assert probs[2, 30, 30] >= 0.5  # deep shadow detected


def test_metrics_perfect_and_shadow_far() -> None:
    gt = np.zeros((3, 64, 64), dtype=np.uint8)
    gt[0, 10:25, 10:25] = 1  # crater
    gt[1, 40:44, 40:44] = 1  # boulder
    gt[2, 5:15, 45:55] = 1   # deep shadow

    class_names = {0: "crater", 1: "boulder", 2: "deep_shadow"}
    perfect = evaluate_hazard_predictions([gt], [gt.astype(np.float32)], class_names)
    assert perfect["macro"]["f1"] == 1.0
    assert perfect["macro"]["iou"] == 1.0
    assert perfect["obstacle_macro"]["classes"] == ["crater", "boulder"]
    assert perfect["obstacle_macro"]["f1"] == 1.0
    assert perfect["low_sun_shadow_false_alarm_rate"]["mean_obstacle_far_in_shadow_zone"] == 0.0

    # Inject false-positive crater inside deep shadow zone
    noisy_pred = gt.astype(np.float32).copy()
    noisy_pred[0, 5:15, 45:55] = 0.9
    noisy_res = evaluate_hazard_predictions([gt], [noisy_pred], class_names)
    assert noisy_res["low_sun_shadow_false_alarm_rate"]["crater_far_in_shadow_zone"] > 0.2
    assert noisy_res["obstacle_macro"]["f1"] < noisy_res["macro"]["f1"]
