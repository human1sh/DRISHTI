"""DRISHTI CLI — 100% Indian Lunar Data (ISRO Chandrayaan-2 OHRC + TMC-2 DEM) Pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.config import load_config, resolve_path
from src.data.audit import audit_ohrc_catalog
from src.data.georef import OHRCGeoreferencer, export_mission_geojson
from src.data.ingest import format_pradan_download_guide, ingest_ohrc_catalog, open_ohrc_memmap
from src.data.splits import build_spatial_tiles_and_splits
from src.deploy.onnx_bench import export_and_benchmark_onnx
from src.eval.metrics import calibrate_class_thresholds, evaluate_hazard_predictions
from src.models.hazard_unet import load_trained_unet, predict_tile_unet, train_hazard_unet
from src.models.solar_baseline import SolarGeometryBaseline
from src.physics.sfd import compute_manifest_sfd
from src.planning.astar import (
    compare_shortest_vs_safe_routes,
    select_connected_landing_pad,
    smooth_path_collision_free,
)
from src.planning.landing_site import evaluate_safe_landing_zones
from src.planning.traversability import build_streaming_strip_traversability
from src.viz.diagnostics import generate_all_figures


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _load_manifest(cfg: dict[str, Any]) -> dict[str, Any]:
    path = resolve_path(cfg, cfg["paths"]["processed_dir"]) / "tiles_manifest.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def cmd_pradan_guide(cfg: dict[str, Any]) -> None:
    print(format_pradan_download_guide(cfg))


def cmd_ingest(cfg: dict[str, Any]) -> dict[str, Any]:
    catalog = ingest_ohrc_catalog(cfg)
    print(f"Indexed {catalog['num_strips']} ISRO Chandrayaan-2 OHRC strip(s):")
    print("By mission target:", json.dumps(catalog["counts_by_target"], indent=2))
    return catalog


def cmd_audit(cfg: dict[str, Any]) -> dict[str, Any]:
    report = audit_ohrc_catalog(cfg)
    print(f"=== ISRO Chandrayaan-2 OHRC Solar-Geometry Audit ({report['num_strips_audited']} strip(s)) ===")
    for s in report["strips"]:
        print(
            f"  [{s['target_tag']}] {s['strip_id']} | shape={s['shape_px']} "
            f"({s['ground_footprint_km'][0]}x{s['ground_footprint_km'][1]} km) | "
            f"inc={s['solar_geometry']['incidence_deg']} deg, az={s['solar_geometry']['azimuth_cw_north_deg']} deg | "
            f"slope_src={s['slope_source']}"
        )
    return report


def cmd_prepare(cfg: dict[str, Any]) -> dict[str, Any]:
    manifest = build_spatial_tiles_and_splits(cfg)
    print("Prepared leak-free OHRC tiles:", manifest["tiles_per_split"])
    print("Tiles by ISRO mission target:", manifest["tiles_per_target"])
    print("Global reference hazard fractions:", manifest["class_pixel_fractions_global"])
    return manifest


def cmd_baseline(cfg: dict[str, Any]) -> dict[str, Any]:
    manifest = _load_manifest(cfg)
    test_tiles = [t for t in manifest["tiles"] if t["split"] == "test"]
    class_names = {int(k): v for k, v in cfg["classes"].items()}

    gt_masks, pred_probs = [], []
    for rec in test_tiles:
        d = np.load(rec["path"])
        baseline = SolarGeometryBaseline(cfg, rec["solar"])
        gt_masks.append(d["mask"])
        pred_probs.append(baseline.predict_tile(d["image"]))

    metrics = evaluate_hazard_predictions(
        gt_masks,
        pred_probs,
        class_names,
        prob_threshold=float(cfg["evaluation"]["prob_threshold"]),
        shadow_buffer_px=int(cfg["evaluation"]["low_sun_shadow_buffer_px"]),
    )
    _save_json(resolve_path(cfg, cfg["paths"]["reports_dir"]) / "baseline_test_metrics.json", metrics)
    print("=== Stage 1 Classical Solar-Geometry Baseline (Held-Out OHRC Test Blocks) ===")
    print("3-Class Macro:", json.dumps(metrics["macro"], indent=2))
    print("2-Class Physical Obstacle Macro:", json.dumps(metrics["obstacle_macro"], indent=2))
    print("Low-Sun Shadow FAR:", json.dumps(metrics["low_sun_shadow_false_alarm_rate"], indent=2))
    return metrics


def cmd_train(cfg: dict[str, Any]) -> dict[str, Any]:
    summary = train_hazard_unet(cfg)
    print(
        f"Trained CompactHazardUNet ({summary['num_params']:,} params) -> "
        f"best val loss={summary['best_val_loss']:.5f} at {summary['model_path']}"
    )
    return summary


def cmd_evaluate(cfg: dict[str, Any]) -> dict[str, Any]:
    manifest = _load_manifest(cfg)
    val_tiles = [t for t in manifest["tiles"] if t["split"] == "val"]
    test_tiles = [t for t in manifest["tiles"] if t["split"] == "test"]
    class_names = {int(k): v for k, v in cfg["classes"].items()}

    model_path = resolve_path(cfg, cfg["paths"]["models_dir"]) / "drishti_hazard_unet_best.pt"
    model = load_trained_unet(model_path, device="cpu")

    val_gts, val_probs = [], []
    for rec in val_tiles:
        d = np.load(rec["path"])
        val_gts.append(d["mask"])
        val_probs.append(predict_tile_unet(model, d["image"], rec["solar"]))
    cal_thrs = calibrate_class_thresholds(val_gts, val_probs, num_classes=len(class_names))

    gt_masks, pred_probs = [], []
    for rec in test_tiles:
        d = np.load(rec["path"])
        gt_masks.append(d["mask"])
        pred_probs.append(predict_tile_unet(model, d["image"], rec["solar"]))

    metrics = evaluate_hazard_predictions(
        gt_masks,
        pred_probs,
        class_names,
        prob_threshold=cal_thrs,
        shadow_buffer_px=int(cfg["evaluation"]["low_sun_shadow_buffer_px"]),
    )
    metrics["calibrated_val_thresholds"] = {class_names[i]: cal_thrs[i] for i in range(len(cal_thrs))}
    _save_json(resolve_path(cfg, cfg["paths"]["reports_dir"]) / "unet_test_metrics.json", metrics)
    print("=== Stage 1 Compact Hazard U-Net (Held-Out OHRC Test Blocks, Val-Calibrated) ===")
    print("Calibrated thresholds (val):", metrics["calibrated_val_thresholds"])
    print("3-Class Macro:", json.dumps(metrics["macro"], indent=2))
    print("2-Class Physical Obstacle Macro:", json.dumps(metrics["obstacle_macro"], indent=2))
    print("Low-Sun Shadow FAR:", json.dumps(metrics["low_sun_shadow_false_alarm_rate"], indent=2))
    return metrics


def cmd_sfd(cfg: dict[str, Any]) -> dict[str, Any]:
    report = compute_manifest_sfd(cfg)
    print("=== Planetary Geology Size-Frequency Distribution (CSFD & Boulder SFD) ===")
    print(f"Surveyed active OHRC area: {report['surveyed_area_km2']:.4f} km^2 ({report['num_tiles_analyzed']} tiles)")
    print("Crater CSFD:", json.dumps({k: v for k, v in report["crater_csfd"].items() if k != "bins"}, indent=2))
    print("Boulder SFD:", json.dumps({k: v for k, v in report["boulder_sfd"].items() if k != "bins"}, indent=2))
    return report


def cmd_plan(cfg: dict[str, Any], replan_only: bool = False) -> dict[str, Any]:
    """Run full-strip streaming traversability & safe A* routing across all OHRC strips."""
    raw_dir = resolve_path(cfg, cfg["paths"]["raw_dir"])
    with open(raw_dir / "ohrc_catalog.json", "r", encoding="utf-8") as f:
        catalog = json.load(f)

    models_dir = resolve_path(cfg, cfg["paths"]["models_dir"])
    model_path = models_dir / "drishti_hazard_unet_best.pt"
    model = None if replan_only else load_trained_unet(model_path, device="cpu")
    ort_session = None
    fp32_onnx_path = models_dir / "drishti_hazard_unet_fp32.onnx"
    if not replan_only and fp32_onnx_path.exists():
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        ort_session = ort.InferenceSession(str(fp32_onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    routes_dir = processed_dir / "routes"
    routes_dir.mkdir(parents=True, exist_ok=True)
    pcfg = cfg["planning"]
    ds = int(pcfg["grid_downsample"])

    all_routes: dict[str, Any] = {}
    for strip in catalog["strips"]:
        sid = strip["strip_id"]
        cost_npy = routes_dir / f"{sid}_traversability_cost.npy"
        slope_npy = routes_dir / f"{sid}_slope_grid.npy"
        haz_npy = routes_dir / f"{sid}_hazard_grid.npy"
        sh_npy = routes_dir / f"{sid}_shadow_grid.npy"

        if replan_only and cost_npy.exists() and slope_npy.exists() and haz_npy.exists():
            cost_map = np.load(cost_npy)
            slope_grid = np.load(slope_npy)
            hazard_grid = np.load(haz_npy)
            if sh_npy.exists():
                shadow_grid = np.load(sh_npy)
            else:
                slope_norm = np.clip(slope_grid / max(float(pcfg["max_slope_deg"]), 1e-6), 0.0, 1.0)
                shadow_grid = np.where(
                    np.isfinite(cost_map),
                    np.clip(
                        (cost_map - float(pcfg["w_slope"]) * slope_norm - float(pcfg["w_hazard"]) * hazard_grid)
                        / max(float(pcfg["w_shadow"]), 1e-6),
                        0.0,
                        1.0,
                    ),
                    1.0,
                ).astype(np.float32)
                np.save(sh_npy, shadow_grid)
            trav = {
                "cost_map": cost_map,
                "impassable": ~np.isfinite(cost_map),
                "slope_grid": slope_grid,
                "hazard_grid": hazard_grid,
                "shadow_grid": shadow_grid,
                "cell_size_m": float(strip["solar"]["pixel_scale_m"]) * ds,
                "downsample_factor": ds,
            }
        else:
            mm, _ = open_ohrc_memmap(strip["xml_path"])
            trav = build_streaming_strip_traversability(
                mm=mm,
                solar=strip["solar"],
                predict_patch_fn=lambda patch, sol: predict_tile_unet(model, patch, sol),
                cfg=cfg,
                tmc2_dem_path=strip.get("tmc2_dem_paths") or strip.get("tmc2_dem_path"),
                geometry_csv=strip.get("geometry_csv"),
                model=model,
                ort_session=ort_session,
            )
            np.save(cost_npy, trav["cost_map"])
            np.save(slope_npy, trav["slope_grid"])
            np.save(haz_npy, trav["hazard_grid"])
            np.save(sh_npy, trav["shadow_grid"])

        slz = evaluate_safe_landing_zones(trav, pad_size_m=24.0)
        start_cell = select_connected_landing_pad(trav["cost_map"], slz["top_landing_pads"])
        comp = compare_shortest_vs_safe_routes(trav, cfg, start=start_cell)
        comp["strip_id"] = sid
        comp["target_tag"] = strip["target_tag"]
        comp["target_name"] = strip["target_name"]
        comp["safe_landing_summary"] = {
            "safe_landing_grid_fraction": slz["safe_landing_grid_fraction"],
            "hazard_factor_pct": slz["hazard_factor_pct"],
            "top_landing_pads": slz["top_landing_pads"],
        }
        comp["smoothed_safe_path"] = smooth_path_collision_free(
            [tuple(p) for p in comp["paths_cells"]["safe"]],
            trav["impassable"],
        )

        # Export selenographic GeoJSON catalog for GIS / ISRO mission review
        georef = OHRCGeoreferencer(
            shape=tuple(strip["shape"]),
            bbox=strip.get("bbox"),
            geometry_csv=strip.get("geometry_csv"),
        )
        geojson_path = export_mission_geojson(
            out_path=reports_dir / "geojson" / f"{sid}_mission.geojson",
            georef=georef,
            strip_id=sid,
            target_tag=strip["target_tag"],
            downsample_factor=int(trav["downsample_factor"]),
            safe_path_cells=[tuple(p) for p in comp["paths_cells"]["safe"]],
            shortest_path_cells=[tuple(p) for p in comp["paths_cells"]["shortest"]],
            landing_sites=slz["top_landing_pads"],
        )
        comp["geojson_path"] = str(geojson_path)
        all_routes[sid] = comp
        print(
            f"[{strip['target_tag']}] {sid}: SLZ_Safe={slz['safe_landing_grid_fraction']*100:.1f}%, "
            f"Detour={comp['comparison']['path_length_detour_pct']:+.2f}%, "
            f"HazardExp={-comp['comparison']['hazard_exposure_reduction_pct']:.1f}%, "
            f"MaxSlope={comp['safe_path']['metrics']['max_slope_deg']:.1f} deg, "
            f"Energy={comp['safe_path']['metrics']['mechanical_energy_wh']:.2f} Wh"
        )

    summary = {"num_strips_planned": len(all_routes), "routes": all_routes}
    _save_json(reports_dir / "routing_comparison_all_strips.json", summary)
    return summary


def cmd_onnx(cfg: dict[str, Any]) -> dict[str, Any]:
    res = export_and_benchmark_onnx(cfg)
    print("=== Edge Deployment: ONNX Runtime FP32 & INT8 Benchmark ===")
    print(json.dumps(res, indent=2))
    return res


def cmd_figures(cfg: dict[str, Any]) -> list[str]:
    paths = generate_all_figures(cfg)
    print(f"Generated {len(paths)} diagnostic figures:")
    for p in paths:
        print(f"  - {p}")
    return paths


def cmd_all(cfg: dict[str, Any]) -> None:
    cmd_ingest(cfg)
    cmd_audit(cfg)
    cmd_prepare(cfg)
    cmd_sfd(cfg)
    cmd_baseline(cfg)
    cmd_train(cfg)
    cmd_evaluate(cfg)
    cmd_plan(cfg)
    cmd_onnx(cfg)
    cmd_figures(cfg)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DRISHTI CLI — 100% ISRO Chandrayaan-2 OHRC Lunar Hazard CV & Safe Rover Planning"
    )
    parser.add_argument(
        "command",
        choices=[
            "pradan-guide",
            "ingest",
            "audit",
            "prepare",
            "sfd",
            "baseline",
            "train",
            "evaluate",
            "plan",
            "onnx",
            "figures",
            "all",
        ],
        help="Pipeline stage to execute.",
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument(
        "--replan",
        action="store_true",
        help="Re-run SLZ + A* + GeoJSON using cached .npy traversability grids on disk.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    dispatch = {
        "pradan-guide": lambda: cmd_pradan_guide(cfg),
        "ingest": lambda: cmd_ingest(cfg),
        "audit": lambda: cmd_audit(cfg),
        "prepare": lambda: cmd_prepare(cfg),
        "sfd": lambda: cmd_sfd(cfg),
        "baseline": lambda: cmd_baseline(cfg),
        "train": lambda: cmd_train(cfg),
        "evaluate": lambda: cmd_evaluate(cfg),
        "plan": lambda: cmd_plan(cfg, replan_only=args.replan),
        "onnx": lambda: cmd_onnx(cfg),
        "figures": lambda: cmd_figures(cfg),
        "all": lambda: cmd_all(cfg),
    }
    dispatch[args.command]()


if __name__ == "__main__":
    main()
