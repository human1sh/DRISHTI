"""Planetary geology Size-Frequency Distribution (CSFD & Boulder SFD) diagnostics.

Extracts connected crater and boulder components from reference or predicted binary masks,
converts pixel footprints to equivalent circular physical diameters D (meters) via each
OHRC strip's ground sampling distance, and fits cumulative log-log power laws:
    N(> D) = K * D^(-alpha)
as a physical sanity check against canonical lunar crater equilibrium (~2.0) and primary
production / boulder fragmentation exponents (~3.0-3.5).
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
from scipy.ndimage import label

from src.config import resolve_path


def extract_equivalent_diameters_m(mask: np.ndarray, pixel_scale_m: float) -> np.ndarray:
    """Return equivalent circular diameters `D = 2 * sqrt(Area / pi)` (meters) per component."""
    labeled, num = label(mask > 0)
    if num == 0:
        return np.empty(0, dtype=np.float64)
    counts = np.bincount(labeled.ravel())[1:]
    areas_m2 = counts.astype(np.float64) * (float(pixel_scale_m) ** 2)
    return 2.0 * np.sqrt(areas_m2 / math.pi)


def compute_sfd_power_law(
    diameters_m: np.ndarray,
    surveyed_area_km2: float,
    num_bins: int = 10,
) -> dict[str, Any]:
    """Compute cumulative SFD density `N(> D) / km^2` and fit power-law slope `-alpha`."""
    d = np.asarray(diameters_m, dtype=np.float64)
    d = d[np.isfinite(d) & (d > 0.0)]
    if len(d) < 3 or surveyed_area_km2 <= 0.0:
        return {
            "count": int(len(d)),
            "surveyed_area_km2": round(float(surveyed_area_km2), 6),
            "density_per_km2": round(float(len(d) / max(surveyed_area_km2, 1e-9)), 2),
            "d_min_m": round(float(d.min()), 3) if len(d) else 0.0,
            "d_median_m": round(float(np.median(d)), 3) if len(d) else 0.0,
            "d_max_m": round(float(d.max()), 3) if len(d) else 0.0,
            "power_law_alpha": None,
            "loglog_r2": None,
            "bins": [],
        }

    # Restrict power-law fit between 10th and 90th diameter percentiles to avoid binning roll-offs
    d_lo = max(float(np.percentile(d, 10)), float(d.min()))
    d_hi = max(float(np.percentile(d, 95)), d_lo * 1.25)
    edges = np.geomspace(d_lo, min(d_hi, float(d.max()) * 0.99), num=num_bins)
    xs, ys, bins_out = [], [], []
    for val in edges:
        n_gt = int(np.sum(d >= val))
        if n_gt >= 2:
            dens = n_gt / surveyed_area_km2
            xs.append(math.log10(val))
            ys.append(math.log10(dens))
            bins_out.append({"d_m": round(float(val), 3), "n_gt": n_gt, "cum_per_km2": round(float(dens), 2)})

    alpha, r2 = None, None
    if len(xs) >= 3:
        x_arr = np.asarray(xs, dtype=np.float64)
        y_arr = np.asarray(ys, dtype=np.float64)
        slope, intercept = np.polyfit(x_arr, y_arr, 1)
        y_hat = slope * x_arr + intercept
        ss_res = float(np.sum((y_arr - y_hat) ** 2))
        ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        alpha = round(float(-slope), 3)
        r2 = round(float(1.0 - ss_res / max(ss_tot, 1e-12)), 4)

    return {
        "count": int(len(d)),
        "surveyed_area_km2": round(float(surveyed_area_km2), 6),
        "density_per_km2": round(float(len(d) / surveyed_area_km2), 2),
        "d_min_m": round(float(d.min()), 3),
        "d_median_m": round(float(np.median(d)), 3),
        "d_max_m": round(float(d.max()), 3),
        "power_law_alpha": alpha,
        "loglog_r2": r2,
        "bins": bins_out,
    }


def compute_manifest_sfd(cfg: dict[str, Any]) -> dict[str, Any]:
    """Compute reference CSFD & Boulder SFD across all prepared OHRC tiles."""
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    with open(processed_dir / "tiles_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    crater_diams: list[np.ndarray] = []
    boulder_diams: list[np.ndarray] = []
    surveyed_area_km2 = 0.0

    for rec in manifest["tiles"]:
        d = np.load(rec["path"])
        scale_m = float(rec["solar"]["pixel_scale_m"])
        img = d["image"]
        mask = d["mask"]
        valid_px = int(np.sum(img > 0.0))
        surveyed_area_km2 += valid_px * (scale_m**2) * 1e-6
        crater_diams.append(extract_equivalent_diameters_m(mask[0], scale_m))
        boulder_diams.append(extract_equivalent_diameters_m(mask[1], scale_m))

    all_craters = np.concatenate(crater_diams) if crater_diams else np.empty(0)
    all_boulders = np.concatenate(boulder_diams) if boulder_diams else np.empty(0)

    report = {
        "mission_scope": manifest.get("mission_scope"),
        "num_tiles_analyzed": len(manifest["tiles"]),
        "surveyed_area_km2": round(surveyed_area_km2, 6),
        "canonical_lunar_references": {
            "crater_equilibrium_shoemaker_alpha": "approx 2.0",
            "crater_primary_production_alpha": "approx 3.0-3.5",
            "boulder_fragmentation_alpha": "approx 2.5-3.5",
        },
        "crater_csfd": compute_sfd_power_law(all_craters, surveyed_area_km2),
        "boulder_sfd": compute_sfd_power_law(all_boulders, surveyed_area_km2),
    }
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "planetary_sfd_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
