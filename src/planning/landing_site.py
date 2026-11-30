"""ISRO SAC-style 24 m x 24 m Sliding-Window Safe Landing Zone (SLZ) Evaluator.

Models the exact site-selection methodology used by ISRO Space Applications Centre (SAC)
for Chandrayaan-3 (Statio Shiv Shakti) and Chandrayaan-4 (Mons Mouton MM-4):
evaluates every 24 m x 24 m lander touchdown footprint for:
  - Maximum slope <= lander leg stability limit (default 10.0 deg)
  - Maximum crater/boulder hazard probability <= hazard threshold (default 0.35)
  - Deep-shadow fraction <= illumination limit (default 0.05)

Returns the continuous Safe Landing Score map, overall safe-grid fraction (%), and
top-K non-overlapping candidate landing pads.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter


def evaluate_safe_landing_zones(
    trav: dict[str, Any],
    pad_size_m: float = 24.0,
    max_lander_slope_deg: float = 10.0,
    max_pad_hazard_prob: float = 0.35,
    max_pad_shadow_frac: float = 0.05,
    top_k: int = 5,
    min_separation_m: float = 60.0,
) -> dict[str, Any]:
    """Score every 24 m x 24 m footprint on a traversability grid and rank top-K landing pads."""
    cell_m = float(trav["cell_size_m"])
    win_cells = max(1, int(round(pad_size_m / max(cell_m, 1e-6))))

    slope_grid = trav["slope_grid"].astype(np.float32)
    hazard_grid = trav["hazard_grid"].astype(np.float32)
    shadow_grid = trav["shadow_grid"].astype(np.float32)
    impassable = trav["impassable"]

    # Conservative worst-case slope & hazard inside each 24 m x 24 m lander touchdown footprint
    pad_max_slope = maximum_filter(slope_grid, size=win_cells, mode="nearest")
    pad_max_hazard = maximum_filter(hazard_grid, size=win_cells, mode="nearest")
    pad_shadow_frac = uniform_filter((shadow_grid >= 0.5).astype(np.float32), size=win_cells, mode="nearest")
    pad_has_impassable = maximum_filter(impassable.astype(np.uint8), size=win_cells, mode="nearest") > 0

    is_safe = (
        (~pad_has_impassable)
        & (pad_max_slope <= max_lander_slope_deg)
        & (pad_max_hazard <= max_pad_hazard_prob)
        & (pad_shadow_frac <= max_pad_shadow_frac)
    )

    # Continuous safety score in [0, 1] (1.0 = perfectly flat, hazard-free, sunlit 24m pad)
    slope_term = 1.0 - np.clip(pad_max_slope / max(max_lander_slope_deg, 1e-6), 0.0, 1.0)
    hazard_term = 1.0 - np.clip(pad_max_hazard / max(max_pad_hazard_prob, 1e-6), 0.0, 1.0)
    shadow_term = 1.0 - np.clip(pad_shadow_frac / max(max_pad_shadow_frac, 1e-6), 0.0, 1.0)
    safety_score = np.where(
        is_safe,
        0.45 * slope_term + 0.40 * hazard_term + 0.15 * shadow_term,
        0.0,
    ).astype(np.float32)

    # Greedy non-maximum suppression to select top-K well-separated landing pads
    min_sep_cells = max(1, int(round(min_separation_m / max(cell_m, 1e-6))))
    candidates: list[dict[str, Any]] = []
    work_score = safety_score.copy()
    # Mask border margin of half-pad so entire 24m footprint lies inside image
    margin = win_cells // 2
    if margin > 0 and work_score.shape[0] > 2 * margin and work_score.shape[1] > 2 * margin:
        work_score[:margin, :] = 0.0
        work_score[-margin:, :] = 0.0
        work_score[:, :margin] = 0.0
        work_score[:, -margin:] = 0.0

    for _ in range(top_k):
        idx = int(np.argmax(work_score))
        best_val = float(work_score.flat[idx])
        if best_val <= 0.0:
            break
        r, c = divmod(idx, work_score.shape[1])
        candidates.append(
            {
                "center_cell": [int(r), int(c)],
                "safety_score": round(best_val, 4),
                "max_slope_deg": round(float(pad_max_slope[r, c]), 2),
                "max_hazard_prob": round(float(pad_max_hazard[r, c]), 4),
                "shadow_fraction": round(float(pad_shadow_frac[r, c]), 4),
            }
        )
        r0 = max(0, r - min_sep_cells)
        r1 = min(work_score.shape[0], r + min_sep_cells + 1)
        c0 = max(0, c - min_sep_cells)
        c1 = min(work_score.shape[1], c + min_sep_cells + 1)
        work_score[r0:r1, c0:c1] = 0.0

    safe_fraction = float(np.mean(is_safe))
    return {
        "pad_size_m": pad_size_m,
        "pad_window_cells": win_cells,
        "max_lander_slope_deg": max_lander_slope_deg,
        "safe_landing_grid_fraction": round(safe_fraction, 5),
        "hazard_factor_pct": round((1.0 - safe_fraction) * 100.0, 2),
        "safety_score_map": safety_score,
        "top_landing_pads": candidates,
    }
