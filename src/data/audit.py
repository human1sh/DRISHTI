"""Solar-geometry, radiometric, and terrain-slope audit across all Chandrayaan-2 OHRC strips."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

from src.config import resolve_path
from src.data.ingest import (
    SensorCoRegisteredDEM,
    estimate_monocular_slope_deg,
    ingest_ohrc_catalog,
    normalize_ohrc_patch,
    open_ohrc_memmap,
)
from src.physics.photometry import normalize_lommel_seeliger


def compute_terrain_slope_deg(dtm: np.ndarray, pixel_scale_m: float, smooth_sigma: float = 1.5) -> np.ndarray:
    """Compute terrain slope in degrees from a meter-valued DEM."""
    dtm_smooth = gaussian_filter(dtm.astype(np.float32), sigma=smooth_sigma) if smooth_sigma > 0 else dtm
    gy, gx = np.gradient(dtm_smooth, pixel_scale_m)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)


def audit_ohrc_catalog(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run solar-geometry, radiometric, and terrain-slope audit over all discovered OHRC strips."""
    raw_dir = resolve_path(cfg, cfg["paths"]["raw_dir"])
    cat_path = raw_dir / "ohrc_catalog.json"
    if not cat_path.exists():
        catalog = ingest_ohrc_catalog(cfg)
    else:
        with open(cat_path, "r", encoding="utf-8") as f:
            catalog = json.load(f)

    max_slope_limit = float(cfg["planning"]["max_slope_deg"])
    shadow_thresh = float(cfg["labeling"]["deep_shadow_max_dn"])
    strip_reports: list[dict[str, Any]] = []

    for strip in catalog["strips"]:
        mm, _ = open_ohrc_memmap(strip["xml_path"])
        h, w = mm.shape
        # Strided full-strip sample (every 16th pixel for fast 100k-line strip audit)
        step = max(1, min(16, min(h, w) // 64))
        sample = normalize_ohrc_patch(np.asarray(mm[::step, ::step]))
        valid = sample > 0.0
        solar = strip["solar"]
        scale_m = float(solar["pixel_scale_m"])

        sfs_slope = estimate_monocular_slope_deg(sample, solar)
        sample_ls = normalize_lommel_seeliger(
            sample,
            incidence_deg=float(solar["solar_incidence_deg"]),
            emission_deg=float(solar.get("emission_angle_deg") or 0.0),
        )
        sunlit_mask = valid & (sample > shadow_thresh)
        tmc2_paths = strip.get("tmc2_dem_paths") or ([strip["tmc2_dem_path"]] if strip.get("tmc2_dem_path") else [])
        tmc2_valid_frac = 0.0
        if strip.get("geometry_csv") and tmc2_paths:
            coreg = SensorCoRegisteredDEM(strip["geometry_csv"], tmc2_paths)
            dem_sub, dem_valid = coreg.sample_window(0, h, 0, w, step=step)
            dem_sub = dem_sub[: sample.shape[0], : sample.shape[1]]
            dem_valid = dem_valid[: sample.shape[0], : sample.shape[1]]
            tmc2_slope = compute_terrain_slope_deg(dem_sub, scale_m * step)
            slope_sub = np.where(dem_valid, tmc2_slope, sfs_slope)
            tmc2_valid_frac = round(float(dem_valid.mean()), 4)
            slope_source = "isro_tmc2_dem+sfs_fill"
        else:
            slope_sub = sfs_slope
            slope_source = "ohrc_lommel_seeliger_sfs"

        strip_reports.append(
            {
                "strip_id": strip["strip_id"],
                "target_tag": strip["target_tag"],
                "target_name": strip["target_name"],
                "shape_px": [h, w],
                "ground_footprint_km": [round(h * scale_m / 1000.0, 2), round(w * scale_m / 1000.0, 2)],
                "pixel_scale_m": scale_m,
                "valid_pixel_fraction": round(float(np.mean(valid)), 5),
                "slope_source": slope_source,
                "tmc2_valid_fraction": tmc2_valid_frac,
                "radiometry": {
                    "dn_p05": round(float(np.percentile(sample[valid], 5)) if valid.any() else 0.0, 4),
                    "dn_p50": round(float(np.percentile(sample[valid], 50)) if valid.any() else 0.0, 4),
                    "dn_p95": round(float(np.percentile(sample[valid], 95)) if valid.any() else 0.0, 4),
                    "ls_sunlit_albedo_p50": round(float(np.median(sample_ls[sunlit_mask])) if sunlit_mask.any() else 0.0, 4),
                    "deep_shadow_fraction": round(float(np.mean((sample <= shadow_thresh) & valid)), 4),
                },
                "solar_geometry": {
                    "incidence_deg": solar["solar_incidence_deg"],
                    "elevation_deg": solar["solar_elevation_deg"],
                    "azimuth_cw_north_deg": solar["solar_azimuth_cw_from_north_deg"],
                    "sensor_sun_vector_xy": solar["sun_vector_xy"],
                    "shadow_length_per_m_height": solar["shadow_length_per_meter_height"],
                },
                "topography": {
                    "slope_mean_deg": round(float(np.mean(slope_sub)), 2),
                    "slope_p95_deg": round(float(np.percentile(slope_sub, 95)), 2),
                    "impassable_slope_gt_limit_fraction": round(float(np.mean(slope_sub > max_slope_limit)), 4),
                },
            }
        )

    report = {
        "mission_scope": catalog["mission_scope"],
        "num_strips_audited": len(strip_reports),
        "counts_by_target": catalog["counts_by_target"],
        "strips": strip_reports,
    }
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "solar_geometry_audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
