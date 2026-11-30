"""Classical Physics/CV Solar-Geometry Baseline for Lunar Hazard Detection.

Operates strictly on single-band panchromatic imagery + solar azimuth/incidence metadata
(zero DTM input). Exploits lunar illumination polarity:
  - Concave craters: dark shadowed floor paired with a bright sunward-facing far wall
    displaced along the cast-shadow vector.
  - Convex boulders: compact bright sunward glint paired with a short dark cast shadow
    displaced along the cast-shadow vector.
  - Deep shadows: calibrated low-DN cast shadows below the radiometric noise floor.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter, label, shift


def _filter_area(mask: np.ndarray, min_area: int = 1, max_area: int | None = None) -> np.ndarray:
    labeled, num = label(mask)
    if num == 0:
        return np.zeros_like(mask, dtype=bool)
    counts = np.bincount(labeled.ravel())
    keep = np.zeros(num + 1, dtype=bool)
    for idx in range(1, num + 1):
        a = int(counts[idx])
        if a >= min_area and (max_area is None or a <= max_area):
            keep[idx] = True
    return keep[labeled]


class SolarGeometryBaseline:
    """Directional shadow-pair & morphological lunar hazard detector."""

    def __init__(self, cfg: dict[str, Any], solar: dict[str, Any]) -> None:
        self.cfg = cfg["baseline"]
        self.solar = solar
        self.sun_vx, self.sun_vy = solar["sun_vector_xy"]
        self.sh_vx, self.sh_vy = solar["shadow_vector_xy"]

    def predict_tile(self, image: np.ndarray) -> np.ndarray:
        """Return `(3, H, W)` float32 hazard probabilities `[crater, boulder, deep_shadow]`."""
        img = image.astype(np.float32)
        valid = img > 0.0
        mean_val = float(np.mean(img[valid])) if valid.any() else 0.5
        std_val = float(np.std(img[valid])) + 1e-6
        z_img = (img - mean_val) / std_val

        # 1. Deep shadow probability (smooth ramp around shadow DN threshold)
        sh_thr = float(self.cfg["shadow_dn_threshold"])
        p_shadow = np.clip((sh_thr - img) / max(sh_thr * 0.5, 0.02) + 0.5, 0.0, 1.0)
        p_shadow = np.where(valid, p_shadow, 0.0).astype(np.float32)
        sh_bin = binary_closing(binary_opening(p_shadow >= 0.5, iterations=1), iterations=1)
        p_shadow = np.where(sh_bin, np.maximum(p_shadow, 0.75), np.minimum(p_shadow, 0.25)).astype(np.float32)

        # 2. Concave crater shadow-pair response along cast-shadow direction
        # In a concave crater, the shadowed floor sits up-sun of the bright sun-facing inner wall.
        z_smooth = gaussian_filter(z_img, sigma=2.0)
        dark_cue = np.clip(-z_smooth / 1.8, 0.0, 1.0)
        bright_thr = float(self.cfg["bright_zscore_threshold"])

        crater_resp = np.zeros_like(img, dtype=np.float32)
        for s_px in self.cfg["crater_pair_shifts_px"]:
            s = float(s_px)
            # Sample down-sun pixel (x + s*sh_vx, y + s*sh_vy) -> array shift (-s*sh_vy, -s*sh_vx)
            down_sun_z = shift(z_smooth, shift=(-s * self.sh_vy, -s * self.sh_vx), order=1, mode="nearest")
            bright_wall = np.clip((down_sun_z - (bright_thr - 0.5)) / 1.8, 0.0, 1.0)
            # Geometric mean of dark floor + bright far wall
            pair_floor = np.sqrt(dark_cue * bright_wall)
            # Also credit the bright far wall itself if an up-sun dark floor exists
            up_sun_z = shift(z_smooth, shift=(s * self.sh_vy, s * self.sh_vx), order=1, mode="nearest")
            dark_up = np.clip(-up_sun_z / 1.8, 0.0, 1.0)
            bright_here = np.clip((z_smooth - (bright_thr - 0.5)) / 1.8, 0.0, 1.0)
            pair_wall = np.sqrt(dark_up * bright_here)
            crater_resp = np.maximum(crater_resp, np.maximum(pair_floor, 0.85 * pair_wall))

        crater_resp = gaussian_filter(crater_resp, sigma=1.5)
        crater_bin = _filter_area(
            crater_resp >= float(self.cfg["crater_pair_threshold"]),
            min_area=int(self.cfg["crater_min_area_px"]),
        )
        p_crater = np.where(crater_bin, np.clip(crater_resp / max(float(self.cfg["crater_pair_threshold"]), 0.1) * 0.6, 0.52, 0.98), crater_resp * 0.45).astype(np.float32)

        # 3. Convex boulder dipole response (bright sunward glint + short down-sun cast shadow)
        dog = gaussian_filter(img, sigma=1.0) - gaussian_filter(img, sigma=2.5)
        dog_z = (dog - float(np.mean(dog))) / (float(np.std(dog)) + 1e-6)
        b_shift = float(self.cfg["boulder_pair_shift_px"])
        down_sun_dog = shift(dog_z, shift=(-b_shift * self.sh_vy, -b_shift * self.sh_vx), order=1, mode="nearest")

        b_bright = np.clip((dog_z - (float(self.cfg["boulder_zscore_threshold"]) - 1.0)) / 2.2, 0.0, 1.0)
        b_dark = np.clip(-down_sun_dog / 1.8, 0.0, 1.0)
        boulder_resp = np.sqrt(b_bright * b_dark) * (1.0 - (sh_bin.astype(np.float32)))
        boulder_bin = _filter_area(
            boulder_resp >= 0.45,
            min_area=3,
            max_area=int(self.cfg["boulder_max_area_px"]),
        )
        p_boulder = np.where(boulder_bin, np.clip(boulder_resp, 0.55, 0.98), boulder_resp * 0.40).astype(np.float32)

        return np.stack([p_crater, p_boulder, p_shadow], axis=0).astype(np.float32)
