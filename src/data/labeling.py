"""Multi-cue physical reference hazard inventory for ISRO Chandrayaan-2 OHRC strips.

Constructs pixel-level reference masks for three lunar rover hazard classes:
  0: crater       — ISRO TMC-2 DEM topographic depressions + steep inner walls
                    (augmented by Frankot-Chellappa SfS + multi-scale OHRC bowl pairing where
                    TMC-2 has PSR voids or 10 m/px coarseness)
  1: boulder      — compact positive-relief sunward glint + down-sun cast shadow dipole
  2: deep_shadow  — calibrated cast shadows below the OHRC radiometric noise floor
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter, label, shift

from src.data.audit import compute_terrain_slope_deg
from src.physics.photometry import reconstruct_sfs_dem_and_slope


def _filter_components_by_area(
    mask: np.ndarray,
    min_area: int = 1,
    max_area: int | None = None,
) -> np.ndarray:
    labeled, num = label(mask)
    if num == 0:
        return np.zeros_like(mask, dtype=bool)
    counts = np.bincount(labeled.ravel())
    keep = np.zeros(num + 1, dtype=bool)
    for idx in range(1, num + 1):
        area = int(counts[idx])
        if area >= min_area and (max_area is None or area <= max_area):
            keep[idx] = True
    return keep[labeled]


def build_reference_hazard_masks(
    ortho: np.ndarray,
    dtm: np.ndarray | None,
    solar: dict[str, Any],
    cfg: dict[str, Any],
    dtm_valid: np.ndarray | None = None,
) -> np.ndarray:
    """Build `(3, H, W)` uint8 reference masks for `[crater, boulder, deep_shadow]`."""
    lcfg = cfg["labeling"]
    scale_m = float(solar["pixel_scale_m"])
    shadow_vx, shadow_vy = solar["shadow_vector_xy"]

    valid = ortho > 0.0
    if not valid.any():
        return np.zeros((3, ortho.shape[0], ortho.shape[1]), dtype=np.uint8)

    # 1. Deep shadow mask (calibrated low-DN cast shadows + PSR floors)
    shadow_thresh = float(lcfg["deep_shadow_max_dn"])
    deep_shadow = (ortho <= shadow_thresh) & valid
    deep_shadow = binary_closing(binary_opening(deep_shadow, iterations=1), iterations=1)

    # 2. Crater mask: fuse ISRO TMC-2 DEM geometry (where valid) with Frankot-Chellappa SfS & bowl pairing
    z_sfs, sfs_slope = reconstruct_sfs_dem_and_slope(
        ortho, solar, smooth_sigma=1.5, sunlit_shadow_dn=shadow_thresh
    )
    radius_px = max(4.0, min(64.0, float(lcfg["crater_tpi_radius_m"]) / max(scale_m, 0.1)))
    sfs_tpi = z_sfs - gaussian_filter(z_sfs, sigma=radius_px)
    crater_sfs = (sfs_tpi <= -0.9) | ((sfs_tpi <= -0.4) & (sfs_slope >= float(lcfg["crater_slope_min_deg"])))

    # Multi-scale OHRC sunlit-far-wall / dark-floor bowl pairing
    z_img = (ortho - float(np.mean(ortho[valid]))) / (float(np.std(ortho[valid])) + 1e-6)
    z_smooth = gaussian_filter(z_img, sigma=2.5)
    dark = np.clip(-z_smooth / 1.5, 0.0, 1.0)
    resp = np.zeros_like(ortho, dtype=np.float32)
    for s_px in (10.0, 20.0, 36.0):
        down_z = shift(z_smooth, shift=(-s_px * shadow_vy, -s_px * shadow_vx), order=1, mode="nearest")
        bright = np.clip((down_z - 0.6) / 1.5, 0.0, 1.0)
        resp = np.maximum(resp, np.sqrt(dark * bright))
    crater_pair = resp >= 0.42

    if dtm is not None and (dtm_valid is None or float(np.mean(dtm_valid)) > 0.10):
        dtm_bg = gaussian_filter(dtm.astype(np.float32), sigma=radius_px)
        tpi = dtm.astype(np.float32) - dtm_bg
        slope_deg = compute_terrain_slope_deg(dtm, scale_m, smooth_sigma=1.5)
        crater_dtm = (tpi <= float(lcfg["crater_tpi_depth_m"])) | (
            (tpi <= -0.6) & (slope_deg >= float(lcfg["crater_slope_min_deg"]))
        )
        if dtm_valid is not None:
            crater_raw = np.where(dtm_valid, crater_dtm | crater_sfs, crater_sfs | crater_pair)
        else:
            crater_raw = crater_dtm | crater_sfs
    else:
        crater_raw = crater_sfs | crater_pair

    crater_clean = binary_closing(binary_opening(crater_raw, iterations=1), iterations=2)
    crater = _filter_components_by_area(crater_clean, min_area=int(lcfg["crater_min_area_px"]))

    # 3. Boulder / positive-relief rock hazard mask (compact sunward bright glint + down-sun shadow)
    s_small = float(lcfg["boulder_dog_sigma_small"])
    s_large = float(lcfg["boulder_dog_sigma_large"])
    dog = gaussian_filter(ortho, sigma=s_small) - gaussian_filter(ortho, sigma=s_large)
    dog_std = float(np.std(dog[valid])) + 1e-6
    dog_z = (dog - float(np.mean(dog[valid]))) / dog_std

    shift_px = float(lcfg["boulder_shadow_pair_shift_px"])
    down_sun_dog_z = shift(
        dog_z,
        shift=(-shift_px * shadow_vy, -shift_px * shadow_vx),
        order=1,
        mode="nearest",
    )
    boulder_raw = (
        (dog_z >= float(lcfg["boulder_zscore_min"]))
        & (down_sun_dog_z <= -0.8)
        & (~deep_shadow)
    )
    boulder = _filter_components_by_area(
        boulder_raw,
        min_area=4,
        max_area=int(lcfg["boulder_max_area_px"]),
    )

    return np.stack([crater, boulder, deep_shadow], axis=0).astype(np.uint8)
