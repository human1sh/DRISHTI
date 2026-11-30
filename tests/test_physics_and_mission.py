"""Unit tests for lunar photometry, Frankot-Chellappa SfS, georef/GeoJSON, SLZ, energy & ECE."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.config import load_config
from src.data.georef import OHRCGeoreferencer, export_mission_geojson
from src.eval.metrics import compute_calibration_metrics
from src.physics.photometry import (
    frankot_chellappa_integrate,
    lommel_seeliger_factor,
    normalize_lommel_seeliger,
    reconstruct_sfs_dem_and_slope,
)
from src.physics.sfd import compute_sfd_power_law, extract_equivalent_diameters_m
from src.planning.astar import astar_plan, smooth_path_collision_free, summarize_route_metrics
from src.planning.landing_site import evaluate_safe_landing_zones
from src.planning.traversability import build_traversability_map


def test_lommel_seeliger_and_frankot_chellappa_exact_recovery() -> None:
    # Lommel-Seeliger decreases monotonically with incidence angle
    assert lommel_seeliger_factor(20.0, 0.0) > lommel_seeliger_factor(75.0, 0.0)
    normed = normalize_lommel_seeliger(np.full((8, 8), 0.2, dtype=np.float32), incidence_deg=78.0)
    assert float(normed.mean()) > 0.2

    # Analytical Gaussian crater bowl z(x, y) -> exact gradients (p, q) -> FFT recovery
    n = 64
    scale_m = 1.0
    yy, xx = np.mgrid[0:n, 0:n]
    r2 = (xx - 32.0) ** 2 + (yy - 32.0) ** 2
    sigma = 7.0
    z_true = -10.0 * np.exp(-r2 / (2.0 * sigma**2))
    z_true = z_true - z_true.mean()
    q_true, p_true = np.gradient(z_true, scale_m)

    z_rec = frankot_chellappa_integrate(p_true, q_true, pixel_scale_m=scale_m)
    corr = float(np.corrcoef(z_true.ravel(), z_rec.ravel())[0, 1])
    assert corr > 0.99

    # End-to-end monocular SfS reconstruction
    solar = {"solar_incidence_deg": 75.0, "emission_angle_deg": 5.0, "sun_vector_xy": (-0.6, -0.8), "pixel_scale_m": 0.25}
    img = np.clip(0.5 - 0.15 * p_true, 0.05, 0.95).astype(np.float32)
    z_sfs, slope_sfs = reconstruct_sfs_dem_and_slope(img, solar)
    assert z_sfs.shape == (n, n) and slope_sfs.shape == (n, n)
    assert float(slope_sfs.max()) > 0.5


def test_georef_csv_and_geojson_export(tmp_path: Path) -> None:
    csv_path = tmp_path / "ch2_ohr_ncp_test_g_grd.csv"
    csv_path.write_text(
        "Longitude,Latitude,Pixel,Scanline\n"
        "32.70,-84.20,0,0\n"
        "32.90,-84.20,100,0\n"
        "32.70,-84.40,0,100\n"
        "32.90,-84.40,100,100\n",
        encoding="utf-8",
    )
    georef = OHRCGeoreferencer(shape=(100, 100), geometry_csv=csv_path)
    assert georef.mode == "pradan_geometry_csv"
    lat, lon = georef.pixel_to_latlon(50, 50)
    assert abs(lat - (-84.30)) < 1e-3
    assert abs(lon - 32.80) < 1e-3

    out_gj = export_mission_geojson(
        out_path=tmp_path / "mission.geojson",
        georef=georef,
        strip_id="ch2_ohr_cy4_test",
        target_tag="CY4_MM4",
        downsample_factor=1,
        safe_path_cells=[(10, 10), (50, 50), (80, 80)],
        landing_sites=[{"center_cell": [10, 10], "safety_score": 0.92, "max_slope_deg": 3.1, "max_hazard_prob": 0.05, "shadow_fraction": 0.0}],
    )
    data = json.loads(out_gj.read_text(encoding="utf-8"))
    assert data["type"] == "FeatureCollection"
    assert len(data["features"]) == 2


def test_safe_landing_zone_24m_and_energy_smoothing() -> None:
    cfg = load_config()
    cfg["planning"]["grid_downsample"] = 1
    cfg["planning"]["clearance_radius_cells"] = 0

    slope = np.full((60, 60), 2.5, dtype=np.float32)
    slope[:30, :] = 18.0  # North half is steep cliff (>15 deg)
    probs = np.zeros((3, 60, 60), dtype=np.float32)
    probs[0, 35:55, 35:55] = 0.85  # SE quadrant has crater hazard

    trav = build_traversability_map(slope, probs, cfg, pixel_scale_m=4.0)
    slz = evaluate_safe_landing_zones(trav, pad_size_m=24.0, max_lander_slope_deg=10.0)
    assert 0.0 < slz["safe_landing_grid_fraction"] < 0.5
    assert len(slz["top_landing_pads"]) >= 1
    # Top landing pad must lie in the flat, hazard-free SW quadrant (row >= 30, col < 35)
    top_r, top_c = slz["top_landing_pads"][0]["center_cell"]
    assert top_r >= 30 and top_c < 35

    res = astar_plan(trav["cost_map"], (45, 10), (45, 55), trav["cell_size_m"], risk_multiplier=6.0)
    assert res["found"]
    metrics = summarize_route_metrics(res["path"], trav)
    assert metrics["mechanical_energy_wh"] > 0.0
    smoothed = smooth_path_collision_free(res["path"], trav["impassable"])
    assert len(smoothed) == len(res["path"])


def test_calibration_ece_and_brier() -> None:
    gt = np.zeros((3, 32, 32), dtype=np.uint8)
    gt[0, :16, :] = 1
    perfect_prob = gt.astype(np.float32)
    res = compute_calibration_metrics([gt], [perfect_prob], {0: "crater", 1: "boulder", 2: "deep_shadow"})
    assert res["macro_ece"] == 0.0
    assert res["macro_brier"] == 0.0


def test_sfd_power_law_and_polar_shadow_sfs() -> None:
    # Verify South Pole SfS avoids deep-shadow i0 distortion when >65% of pixels are shadowed
    solar = {"solar_incidence_deg": 89.5, "emission_angle_deg": 0.0, "sun_vector_xy": (1.0, 0.0), "pixel_scale_m": 0.25}
    img = np.full((64, 64), 0.01, dtype=np.float32)  # 75% PSR shadow
    img[:16, :] = 0.45  # sunlit regolith
    img[:16, 20:40] = 0.60  # sunlit tilted crater wall
    _, slope_polar = reconstruct_sfs_dem_and_slope(img, solar, smooth_sigma=1.0, sunlit_shadow_dn=0.055)
    assert float(np.median(slope_polar[:12, :12])) < 10.0

    # Verify SFD power-law recovery on synthetic component diameters
    mask = np.zeros((200, 200), dtype=np.uint8)
    rng = np.random.default_rng(7)
    r_cur = 2
    for size in [24, 16, 12, 8, 6, 4, 4, 3, 3, 2, 2, 2]:
        c_cur = int(rng.integers(2, 170))
        if r_cur + size < 198:
            mask[r_cur : r_cur + size, c_cur : c_cur + size] = 1
            r_cur += size + 3
    diams = extract_equivalent_diameters_m(mask, pixel_scale_m=0.5)
    sfd = compute_sfd_power_law(diams, surveyed_area_km2=0.01)
    assert sfd["count"] >= 8
    assert sfd["power_law_alpha"] is not None and sfd["power_law_alpha"] > 0.3
