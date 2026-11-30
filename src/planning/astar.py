"""Risk-aware A* / Dijkstra lunar rover route planner.

Compares Shortest-Path routing against Hazard-Aware Safe-Path routing from a
Chandrayaan-3-style landing point to a target science waypoint on real lunar terrain.
"""

from __future__ import annotations

import heapq
import json
import math
from typing import Any

import numpy as np

from src.config import resolve_path

_NEIGHBORS_8 = [
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (1, 1, math.sqrt(2.0)),
]


def _pick_safe_waypoint_in_box(
    trav: dict[str, Any],
    r_range: tuple[int, int],
    c_range: tuple[int, int],
) -> tuple[int, int]:
    """Pick the lowest-cost traversable cell inside a target search box."""
    cost = trav["cost_map"]
    r0, r1 = max(0, r_range[0]), min(cost.shape[0], r_range[1])
    c0, c1 = max(0, c_range[0]), min(cost.shape[1], c_range[1])
    sub = cost[r0:r1, c0:c1]
    if not np.isfinite(sub).any():
        # Fall back to global best finite cell
        if not np.isfinite(cost).any():
            raise ValueError("No traversable cell found in cost map.")
        idx = int(np.argmin(np.where(np.isfinite(cost), cost, 1e9)))
        return divmod(idx, cost.shape[1])
    idx = int(np.argmin(np.where(np.isfinite(sub), sub, 1e9)))
    dr, dc = divmod(idx, sub.shape[1])
    return (r0 + dr, c0 + dc)


def select_connected_landing_pad(
    cost_map: np.ndarray,
    landing_pads: list[dict[str, Any]],
) -> tuple[int, int] | None:
    """Pick the highest-ranked safe landing pad lying in the largest connected traversable component."""
    if not landing_pads:
        return None
    from scipy.ndimage import label

    labels, n_comp = label(np.isfinite(cost_map), structure=np.ones((3, 3), dtype=int))
    if n_comp == 0:
        return tuple(landing_pads[0]["center_cell"])
    comp_sizes = np.bincount(labels.ravel())
    comp_sizes[0] = 0
    best_pad = max(
        landing_pads,
        key=lambda p: (int(comp_sizes[labels[p["center_cell"][0], p["center_cell"][1]]]), float(p["safety_score"])),
    )
    return tuple(best_pad["center_cell"])


def _pick_science_waypoint(
    trav: dict[str, Any],
    start: tuple[int, int],
    target_dist_m: float = 1800.0,
) -> tuple[int, int]:
    """Pick a connected science waypoint ~1.8 km from `start` inside the same traversable basin."""
    from scipy.ndimage import label

    cost = trav["cost_map"]
    h, w = cost.shape
    cell_m = float(trav["cell_size_m"])
    sr, sc = start

    labels, _ = label(np.isfinite(cost), structure=np.ones((3, 3), dtype=int))
    comp_id = int(labels[sr, sc])
    reachable = (labels == comp_id) if comp_id > 0 else np.isfinite(cost)
    if not np.any(reachable):
        return _pick_safe_waypoint_in_box(trav, (int(0.1 * h), int(0.9 * h)), (int(0.1 * w), int(0.9 * w)))

    rr, cc = np.nonzero(reachable)
    dists_m = np.hypot(rr - sr, cc - sc) * cell_m
    costs = cost[rr, cc]

    # Prefer reachable low-cost cells inside [0.65, 1.35] * target_dist_m
    in_band = (dists_m >= 0.65 * target_dist_m) & (dists_m <= 1.35 * target_dist_m)
    if np.any(in_band):
        idx_band = np.where(in_band)[0]
        # Favor lower traversability cost near target_dist_m
        score = costs[idx_band] + 0.08 * np.abs(dists_m[idx_band] - target_dist_m) / max(target_dist_m, 1.0)
        pick = int(idx_band[int(np.argmin(score))])
        return (int(rr[pick]), int(cc[pick]))

    # Fallback: farthest reachable low-cost cell inside the connected traversable component up to target_dist_m
    score = np.minimum(dists_m, target_dist_m) - 250.0 * costs
    pick = int(np.argmax(score))
    return (int(rr[pick]), int(cc[pick]))


def astar_plan(
    cost_map: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    cell_size_m: float,
    risk_multiplier: float = 0.0,
    turn_penalty_m: float = 0.35,
) -> dict[str, Any]:
    """Run 8-connected heading-aware A* search on a 2D traversability cost grid.

    Args:
        cost_map: `(H, W)` float32 grid in `[0, 1]` with `np.inf` for impassable cells.
        start: `(row, col)` landing point.
        goal: `(row, col)` science target waypoint.
        cell_size_m: Grid cell spacing in meters.
        risk_multiplier: `0.0` yields pure Shortest-Path (respecting hard obstacles);
            `> 0.0` penalizes traversability cost proportionally (`1 + risk_multiplier * cost`).
        turn_penalty_m: Equivalent distance penalty (meters) for sharp heading changes
            to reduce lunar regolith wheel slip and steering wear.
    """
    h, w = cost_map.shape
    sr, sc = start
    gr, gc = goal
    if not np.isfinite(cost_map[sr, sc]) or not np.isfinite(cost_map[gr, gc]):
        raise ValueError("Start or goal cell is impassable.")

    g_score = np.full((h, w), np.inf, dtype=np.float64)
    g_score[sr, sc] = 0.0
    came_from: dict[tuple[int, int], tuple[int, int]] = {}

    def _heuristic(r: int, c: int) -> float:
        return math.hypot(gr - r, gc - c) * cell_size_m

    pq: list[tuple[float, float, int, int, int, int]] = [(_heuristic(sr, sc), 0.0, sr, sc, 0, 0)]
    visited = np.zeros((h, w), dtype=bool)
    nodes_expanded = 0

    found = False
    while pq:
        _, cur_g, r, c, prev_dr, prev_dc = heapq.heappop(pq)
        if visited[r, c]:
            continue
        visited[r, c] = True
        nodes_expanded += 1

        if r == gr and c == gc:
            found = True
            break

        for dr, dc, step_scale in _NEIGHBORS_8:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= h or nc < 0 or nc >= w or visited[nr, nc]:
                continue
            cell_cost = float(cost_map[nr, nc])
            if not math.isfinite(cell_cost):
                continue
            step_dist = step_scale * cell_size_m
            step_weight = 1.0 + risk_multiplier * cell_cost
            turn_cost = 0.0
            if (prev_dr != 0 or prev_dc != 0) and (dr != prev_dr or dc != prev_dc):
                turn_cost = turn_penalty_m if risk_multiplier > 0.0 else 0.0
            tentative_g = cur_g + step_dist * step_weight + turn_cost
            if tentative_g < g_score[nr, nc]:
                g_score[nr, nc] = tentative_g
                came_from[(nr, nc)] = (r, c)
                f_val = tentative_g + _heuristic(nr, nc)
                heapq.heappush(pq, (f_val, tentative_g, nr, nc, dr, dc))

    if not found:
        return {"found": False, "path": [], "nodes_expanded": nodes_expanded}

    path: list[tuple[int, int]] = []
    cur = (gr, gc)
    while cur != (sr, sc):
        path.append(cur)
        cur = came_from[cur]
    path.append((sr, sc))
    path.reverse()

    return {"found": True, "path": path, "nodes_expanded": nodes_expanded}


def smooth_path_collision_free(
    path: list[tuple[int, int]],
    impassable: np.ndarray,
    iterations: int = 8,
    alpha: float = 0.25,
) -> list[tuple[float, float]]:
    """Apply collision-checked elastic-band smoothing to remove 8-connected grid staircasing."""
    if len(path) < 3:
        return [(float(r), float(c)) for r, c in path]
    pts = np.array(path, dtype=np.float64)
    h, w = impassable.shape
    for _ in range(iterations):
        updated = pts.copy()
        for i in range(1, len(pts) - 1):
            cand = pts[i] + alpha * (0.5 * (pts[i - 1] + pts[i + 1]) - pts[i])
            ri, ci = int(round(cand[0])), int(round(cand[1]))
            if 0 <= ri < h and 0 <= ci < w and not impassable[ri, ci]:
                updated[i] = cand
        pts = updated
    return [(round(float(r), 3), round(float(c), 3)) for r, c in pts]


def summarize_route_metrics(
    path: list[tuple[int, int]],
    trav: dict[str, Any],
    rover_mass_kg: float = 26.0,
    rolling_resistance: float = 0.15,
    drivetrain_eff: float = 0.65,
) -> dict[str, Any]:
    """Compute geometric, slope, hazard exposure, and lunar terramechanics energy metrics."""
    if len(path) < 2:
        return {
            "num_waypoints": len(path),
            "path_length_m": 0.0,
            "mean_slope_deg": 0.0,
            "max_slope_deg": 0.0,
            "cumulative_hazard_exposure_m": 0.0,
            "mean_hazard_prob": 0.0,
            "deep_shadow_distance_m": 0.0,
            "high_hazard_distance_m": 0.0,
            "mechanical_energy_wh": 0.0,
            "heading_changes": 0,
        }

    cell_m = float(trav["cell_size_m"])
    slope_grid = trav["slope_grid"]
    hazard_grid = trav["hazard_grid"]
    shadow_grid = trav["shadow_grid"]
    g_moon = 1.625  # Lunar surface gravity (m/s^2)

    total_len = 0.0
    cum_hazard = 0.0
    shadow_dist = 0.0
    high_hazard_dist = 0.0
    energy_joules = 0.0
    heading_changes = 0
    prev_dir: tuple[int, int] | None = None
    slopes: list[float] = []
    hazards: list[float] = []

    for i in range(len(path) - 1):
        r0, c0 = path[i]
        r1, c1 = path[i + 1]
        cur_dir = (r1 - r0, c1 - c0)
        if prev_dir is not None and cur_dir != prev_dir:
            heading_changes += 1
        prev_dir = cur_dir

        seg_m = math.hypot(r1 - r0, c1 - c0) * cell_m
        s_val = float(slope_grid[r1, c1])
        h_val = float(hazard_grid[r1, c1])
        sh_val = float(shadow_grid[r1, c1])

        theta = math.radians(s_val)
        # Bekker-simplified lunar regolith traction energy (rolling resistance + grade resistance)
        force_n = rover_mass_kg * g_moon * (rolling_resistance * math.cos(theta) + math.sin(theta))
        energy_joules += (force_n * seg_m) / max(drivetrain_eff, 0.1)

        total_len += seg_m
        cum_hazard += h_val * seg_m
        if sh_val >= 0.5:
            shadow_dist += seg_m
        if h_val >= 0.5:
            high_hazard_dist += seg_m
        slopes.append(s_val)
        hazards.append(h_val)

    return {
        "num_waypoints": len(path),
        "path_length_m": round(total_len, 2),
        "mean_slope_deg": round(float(np.mean(slopes)), 2),
        "max_slope_deg": round(float(np.max(slopes)), 2),
        "cumulative_hazard_exposure_m": round(cum_hazard, 2),
        "mean_hazard_prob": round(float(np.mean(hazards)), 4),
        "deep_shadow_distance_m": round(shadow_dist, 2),
        "high_hazard_distance_m": round(high_hazard_dist, 2),
        "mechanical_energy_wh": round(energy_joules / 3600.0, 3),
        "heading_changes": heading_changes,
    }


def compare_shortest_vs_safe_routes(
    trav: dict[str, Any],
    cfg: dict[str, Any],
    start: tuple[int, int] | None = None,
    goal: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Compare Shortest-Path vs. Hazard-Aware Safe-Path A* between landing site and science target."""
    h, w = trav["cost_map"].shape
    if start is None:
        start = _pick_safe_waypoint_in_box(trav, (int(0.10 * h), int(0.90 * h)), (int(0.10 * w), int(0.90 * w)))
    if goal is None:
        goal = _pick_science_waypoint(trav, start, target_dist_m=1800.0)

    cell_m = float(trav["cell_size_m"])
    risk_mult = float(cfg["planning"]["hazard_risk_multiplier"])

    shortest_res = astar_plan(trav["cost_map"], start, goal, cell_m, risk_multiplier=0.0)
    safe_res = astar_plan(trav["cost_map"], start, goal, cell_m, risk_multiplier=risk_mult)

    shortest_metrics = summarize_route_metrics(shortest_res["path"], trav)
    safe_metrics = summarize_route_metrics(safe_res["path"], trav)

    detour_pct = (
        (safe_metrics["path_length_m"] - shortest_metrics["path_length_m"])
        / max(shortest_metrics["path_length_m"], 1e-6)
        * 100.0
    )
    hazard_reduction_pct = (
        (shortest_metrics["cumulative_hazard_exposure_m"] - safe_metrics["cumulative_hazard_exposure_m"])
        / max(shortest_metrics["cumulative_hazard_exposure_m"], 1e-6)
        * 100.0
    )

    comparison = {
        "start_cell": list(start),
        "goal_cell": list(goal),
        "cell_size_m": cell_m,
        "max_slope_limit_deg": float(cfg["planning"]["max_slope_deg"]),
        "hazard_risk_multiplier": risk_mult,
        "shortest_path": {
            "found": shortest_res["found"],
            "nodes_expanded": shortest_res["nodes_expanded"],
            "metrics": shortest_metrics,
        },
        "safe_path": {
            "found": safe_res["found"],
            "nodes_expanded": safe_res["nodes_expanded"],
            "metrics": safe_metrics,
        },
        "comparison": {
            "path_length_detour_pct": round(detour_pct, 2),
            "hazard_exposure_reduction_pct": round(hazard_reduction_pct, 2),
            "max_slope_delta_deg": round(
                safe_metrics["max_slope_deg"] - shortest_metrics["max_slope_deg"], 2
            ),
        },
        "paths_cells": {
            "shortest": [list(p) for p in shortest_res["path"]],
            "safe": [list(p) for p in safe_res["path"]],
        },
    }

    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "routing_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)
    return comparison
