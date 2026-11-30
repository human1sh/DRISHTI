"""Unit tests for Stage 2 traversability cost map and A* safe rover routing."""

from __future__ import annotations

import numpy as np

from src.config import load_config
from src.planning.astar import astar_plan, summarize_route_metrics
from src.planning.traversability import build_traversability_map


def test_traversability_hard_masks_steep_slopes() -> None:
    cfg = load_config()
    cfg["planning"]["grid_downsample"] = 2
    cfg["planning"]["clearance_radius_cells"] = 0

    slope = np.full((64, 64), 4.0, dtype=np.float32)
    slope[20:30, 20:30] = 22.0  # exceeds 15 deg rover tip-over limit
    probs = np.zeros((3, 64, 64), dtype=np.float32)

    trav = build_traversability_map(slope, probs, cfg, pixel_scale_m=1.0)
    assert trav["cost_map"].shape == (32, 32)
    assert np.all(np.isinf(trav["cost_map"][10:15, 10:15]))
    assert np.isfinite(trav["cost_map"][0, 0])


def test_astar_safe_path_avoids_high_hazard_zone() -> None:
    cfg = load_config()
    cfg["planning"]["grid_downsample"] = 1
    cfg["planning"]["clearance_radius_cells"] = 0

    slope = np.full((50, 50), 3.0, dtype=np.float32)
    probs = np.zeros((3, 50, 50), dtype=np.float32)
    # Place a dense crater hazard patch right on the straight line between (25, 5) and (25, 45)
    probs[0, 18:32, 18:32] = 0.95

    trav = build_traversability_map(slope, probs, cfg, pixel_scale_m=2.0)
    start, goal = (25, 5), (25, 45)

    shortest = astar_plan(trav["cost_map"], start, goal, trav["cell_size_m"], risk_multiplier=0.0)
    safe = astar_plan(trav["cost_map"], start, goal, trav["cell_size_m"], risk_multiplier=8.0)

    assert shortest["found"] and safe["found"]
    m_short = summarize_route_metrics(shortest["path"], trav)
    m_safe = summarize_route_metrics(safe["path"], trav)

    # Safe path must take a slight detour but drastically cut cumulative hazard exposure
    assert m_safe["path_length_m"] >= m_short["path_length_m"]
    assert m_safe["cumulative_hazard_exposure_m"] < m_short["cumulative_hazard_exposure_m"] * 0.25
