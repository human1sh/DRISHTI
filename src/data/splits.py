"""Full-strip memory-mapped tiling and leak-free spatial splits across all OHRC strips."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from src.config import resolve_path
from src.data.ingest import (
    SensorCoRegisteredDEM,
    ingest_ohrc_catalog,
    normalize_ohrc_patch,
    open_ohrc_memmap,
)
from src.data.labeling import build_reference_hazard_masks


def build_spatial_tiles_and_splits(cfg: dict[str, Any]) -> dict[str, Any]:
    """Stream non-overlapping tiles across EVERY discovered Chandrayaan-2 OHRC strip.

    Partitions the full strip into `block_rows x block_cols` leak-free spatial macro-blocks
    (zero tile overlap). When `max_tiles_per_strip > 0` on massive 100k-line OHRC strips,
    deterministically samples evenly spaced active tiles per macro-block so all 16 spatial
    blocks across every orbit and solar azimuth are represented with balanced illumination.
    """
    raw_dir = resolve_path(cfg, cfg["paths"]["raw_dir"])
    cat_path = raw_dir / "ohrc_catalog.json"
    if not cat_path.exists():
        catalog = ingest_ohrc_catalog(cfg)
    else:
        with open(cat_path, "r", encoding="utf-8") as f:
            catalog = json.load(f)

    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    tiles_dir = processed_dir / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    tile_size = int(cfg["tiling"]["tile_size"])
    stride = int(cfg["tiling"]["stride"])
    if stride < tile_size:
        raise ValueError("Zero-overlap spatial splits require stride >= tile_size.")
    min_valid = float(cfg["tiling"]["min_valid_fraction"])
    max_tiles_per_strip = int(cfg["data"].get("max_tiles_per_strip", 0))
    shadow_dn_thr = float(cfg["labeling"]["deep_shadow_max_dn"])

    block_rows = int(cfg["splits"]["block_rows"])
    block_cols = int(cfg["splits"]["block_cols"])
    num_blocks = block_rows * block_cols

    all_tiles: list[dict[str, Any]] = []
    counts = {"train": 0, "val": 0, "test": 0}
    counts_by_target: dict[str, int] = {}
    strip_summaries: list[dict[str, Any]] = []
    global_class_px = np.zeros(3, dtype=np.int64)
    global_total_px = 0

    for strip in catalog["strips"]:
        mm, _ = open_ohrc_memmap(strip["xml_path"])
        h, w = mm.shape
        solar = strip["solar"]
        strip_id = strip["strip_id"]
        target_tag = strip["target_tag"]

        tmc2_paths = strip.get("tmc2_dem_paths") or ([strip["tmc2_dem_path"]] if strip.get("tmc2_dem_path") else [])
        coreg_dem = (
            SensorCoRegisteredDEM(strip["geometry_csv"], tmc2_paths)
            if (strip.get("geometry_csv") and tmc2_paths)
            else None
        )

        # First pass (fast metadata scan over memmap): collect valid candidate tile coordinates per macro-block
        candidates_by_block: dict[int, list[tuple[int, int, float, float]]] = {b: [] for b in range(num_blocks)}
        for r0 in range(0, h - tile_size + 1, stride):
            for c0 in range(0, w - tile_size + 1, stride):
                # Quick strided 4x subsampled check to scan 18,000 tiles in <1s
                sub = np.asarray(mm[r0 : r0 + tile_size : 4, c0 : c0 + tile_size : 4], dtype=np.float32) / 255.0
                valid_frac = float(np.mean(sub > 0.0))
                if valid_frac < min_valid:
                    continue
                sunlit_frac = float(np.mean(sub > shadow_dn_thr))
                contrast = float(np.std(sub))
                cy = r0 + tile_size * 0.5
                cx = c0 + tile_size * 0.5
                br = min(block_rows - 1, int(cy / max(h, 1) * block_rows))
                bc = min(block_cols - 1, int(cx / max(w, 1) * block_cols))
                block_id = br * block_cols + bc
                candidates_by_block[block_id].append((r0, c0, sunlit_frac, contrast))

        # Select balanced candidates per macro-block (prioritize sunlit & sunlit/shadow-boundary terrain)
        selected_coords: list[tuple[int, int, int]] = []
        per_block_cap = max(1, max_tiles_per_strip // num_blocks) if max_tiles_per_strip > 0 else 0
        for b in range(num_blocks):
            cands = candidates_by_block[b]
            if not cands:
                continue
            if per_block_cap > 0 and len(cands) > per_block_cap:
                # Keep ~85% active high-contrast sunlit/edge tiles and ~15% deep-shadow tiles
                mixed = [x for x in cands if 0.08 <= x[2] <= 0.96]
                dark_cands = [x for x in cands if x[2] < 0.08]
                mixed.sort(key=lambda x: x[3], reverse=True)
                n_dark = min(len(dark_cands), max(1, per_block_cap // 8))
                n_mixed = per_block_cap - n_dark
                chosen = mixed[:n_mixed]
                if len(chosen) < n_mixed:
                    rem_pool = [x for x in cands if x not in chosen and x not in dark_cands]
                    chosen.extend(rem_pool[: n_mixed - len(chosen)])
                if n_dark > 0:
                    dark_idx = np.linspace(0, len(dark_cands) - 1, n_dark, dtype=int).tolist()
                    chosen.extend([dark_cands[i] for i in dark_idx])
                cands = chosen[:per_block_cap]
            for r0, c0, _, _ in cands:
                selected_coords.append((b, r0, c0))

        strip_tiles: list[dict[str, Any]] = []
        block_hazard_mass: dict[int, float] = {b: 0.0 for b in range(num_blocks)}

        for local_idx, (block_id, r0, c0) in enumerate(selected_coords):
            raw_patch = np.asarray(mm[r0 : r0 + tile_size, c0 : c0 + tile_size])
            img_tile = normalize_ohrc_patch(raw_patch)
            valid_frac = float(np.mean(img_tile > 0.0))

            if coreg_dem is not None:
                dem_tile, dem_valid = coreg_dem.sample_window(r0, r0 + tile_size, c0, c0 + tile_size, step=1)
            else:
                dem_tile, dem_valid = None, None

            mask_tile = build_reference_hazard_masks(img_tile, dem_tile, solar, cfg, dtm_valid=dem_valid)
            br, bc = divmod(block_id, block_cols)

            tile_id = f"{strip_id}_t{local_idx:05d}_r{r0}_c{c0}"
            out_npz = tiles_dir / f"{tile_id}.npz"
            np.savez_compressed(
                out_npz,
                image=img_tile.astype(np.float32),
                mask=mask_tile.astype(np.uint8),
            )

            class_fracs = {
                "crater": round(float(mask_tile[0].mean()), 5),
                "boulder": round(float(mask_tile[1].mean()), 5),
                "deep_shadow": round(float(mask_tile[2].mean()), 5),
            }
            block_hazard_mass[block_id] += (
                class_fracs["crater"] + 5.0 * class_fracs["boulder"] + class_fracs["deep_shadow"]
            )
            global_class_px += mask_tile.sum(axis=(1, 2)).astype(np.int64)
            global_total_px += tile_size * tile_size

            strip_tiles.append(
                {
                    "tile_id": tile_id,
                    "strip_id": strip_id,
                    "target_tag": target_tag,
                    "path": str(out_npz),
                    "row": r0,
                    "col": c0,
                    "size": tile_size,
                    "block_id": block_id,
                    "block_rc": [br, bc],
                    "solar": solar,
                    "valid_fraction": round(valid_frac, 4),
                    "class_fractions": class_fracs,
                }
            )

        # Stratified deterministic assignment of macro-blocks for this strip
        sorted_blocks = sorted(range(num_blocks), key=lambda b: block_hazard_mass[b])
        n_test = max(1, round(num_blocks * float(cfg["splits"]["test_ratio"])))
        n_val = max(1, round(num_blocks * float(cfg["splits"]["val_ratio"])))
        test_idx = np.linspace(1, max(1, num_blocks - 2), n_test, dtype=int).tolist()
        test_blocks = {sorted_blocks[i] for i in test_idx}
        rem_blocks = [b for b in sorted_blocks if b not in test_blocks]
        val_idx = np.linspace(0, max(0, len(rem_blocks) - 1), n_val, dtype=int).tolist()
        val_blocks = {rem_blocks[i] for i in val_idx}

        for t in strip_tiles:
            b = t["block_id"]
            sp = "test" if b in test_blocks else ("val" if b in val_blocks else "train")
            t["split"] = sp
            counts[sp] += 1
            counts_by_target[target_tag] = counts_by_target.get(target_tag, 0) + 1
            all_tiles.append(t)

        strip_summaries.append(
            {
                "strip_id": strip_id,
                "target_tag": target_tag,
                "shape": [h, w],
                "num_tiles": len(strip_tiles),
                "tmc2_valid_fraction": round(coreg_dem.valid_fraction, 4) if coreg_dem else 0.0,
                "blocks_test": sorted(test_blocks),
                "blocks_val": sorted(val_blocks),
            }
        )

    manifest = {
        "mission_scope": cfg["project"]["mission_scope"],
        "tile_size": tile_size,
        "stride": stride,
        "block_grid": [block_rows, block_cols],
        "num_strips": len(strip_summaries),
        "strips": strip_summaries,
        "tiles_per_split": counts,
        "tiles_per_target": counts_by_target,
        "class_pixel_fractions_global": {
            "crater": round(float(global_class_px[0] / max(global_total_px, 1)), 5),
            "boulder": round(float(global_class_px[1] / max(global_total_px, 1)), 5),
            "deep_shadow": round(float(global_class_px[2] / max(global_total_px, 1)), 5),
        },
        "tiles": all_tiles,
    }
    with open(processed_dir / "tiles_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest
