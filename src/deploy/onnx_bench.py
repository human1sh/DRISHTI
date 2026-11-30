"""ONNX Runtime FP32 & INT8 export, CPU latency benchmark, and F1/IoU drift guardrail."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from src.config import resolve_path
from src.eval.metrics import evaluate_hazard_predictions
from src.models.hazard_unet import build_optical_solar_features, load_trained_unet


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))).astype(np.float32)


def _benchmark_callable(fn, warmup: int, runs: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = float(np.mean(times_ms))
    return {
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(float(np.percentile(times_ms, 50)), 2),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 2),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
    }


def export_and_benchmark_onnx(cfg: dict[str, Any]) -> dict[str, Any]:
    """Export trained CompactHazardUNet to ONNX FP32 & INT8 and verify latency + accuracy drift."""
    models_dir = resolve_path(cfg, cfg["paths"]["models_dir"])
    pt_path = models_dir / "drishti_hazard_unet_best.pt"
    fp32_path = models_dir / "drishti_hazard_unet_fp32.onnx"
    int8_path = models_dir / "drishti_hazard_unet_int8.onnx"

    model = load_trained_unet(pt_path, device="cpu")
    tile_size = int(cfg["tiling"]["tile_size"])
    dummy = torch.randn(1, 3, tile_size, tile_size, dtype=torch.float32)

    export_kwargs = dict(
        opset_version=int(cfg["onnx"]["opset"]),
        input_names=["optical_solar_input"],
        output_names=["hazard_logits"],
        dynamic_axes={"optical_solar_input": {0: "batch"}, "hazard_logits": {0: "batch"}},
    )
    try:
        torch.onnx.export(model, dummy, str(fp32_path), external_data=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(fp32_path), **export_kwargs)

    stale_ext = Path(f"{fp32_path}.data")
    if stale_ext.exists():
        stale_ext.unlink()

    # Dynamic INT8 quantization (weights quantized to INT8 for compact edge footprint)
    int8_available = False
    if bool(cfg["onnx"].get("enable_int8", True)):
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(int8_path),
                weight_type=QuantType.QUInt8,
            )
            int8_available = int8_path.exists()
        except Exception:
            int8_available = False

    # Load held-out test split for drift verification
    processed_dir = resolve_path(cfg, cfg["paths"]["processed_dir"])
    with open(processed_dir / "tiles_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    default_solar = manifest.get("solar")
    test_tiles = [t for t in manifest["tiles"] if t["split"] == "test"]
    class_names = {int(k): v for k, v in cfg["classes"].items()}
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    unet_metrics_path = reports_dir / "unet_test_metrics.json"
    if unet_metrics_path.exists():
        with open(unet_metrics_path, "r", encoding="utf-8") as f:
            um = json.load(f)
        prob_thr: float | list[float] = um.get("prob_threshold", float(cfg["evaluation"]["prob_threshold"]))
    else:
        prob_thr = float(cfg["evaluation"]["prob_threshold"])
    sh_buf = int(cfg["evaluation"]["low_sun_shadow_buffer_px"])

    test_inputs: list[np.ndarray] = []
    gt_masks: list[np.ndarray] = []
    for rec in test_tiles:
        d = np.load(rec["path"])
        solar_rec = rec.get("solar") or default_solar
        test_inputs.append(build_optical_solar_features(d["image"], solar_rec))
        gt_masks.append(d["mask"])

    # PyTorch FP32 predictions & latency
    sample_np = test_inputs[0][None, ...]
    sample_t = torch.from_numpy(sample_np)
    warmup = int(cfg["onnx"]["warmup_runs"])
    runs = int(cfg["onnx"]["benchmark_runs"])

    with torch.no_grad():
        pt_bench = _benchmark_callable(lambda: model(sample_t), warmup=warmup, runs=runs)
        pt_preds = [
            torch.sigmoid(model(torch.from_numpy(x[None, ...]))).squeeze(0).numpy()
            for x in test_inputs
        ]
    pt_metrics = evaluate_hazard_predictions(gt_masks, pt_preds, class_names, prob_thr, sh_buf)

    # ONNX Runtime FP32 predictions & latency
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess_fp32 = ort.InferenceSession(str(fp32_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    in_name = sess_fp32.get_inputs()[0].name
    fp32_bench = _benchmark_callable(
        lambda: sess_fp32.run(None, {in_name: sample_np}), warmup=warmup, runs=runs
    )
    fp32_preds = [_sigmoid(sess_fp32.run(None, {in_name: x[None, ...]})[0][0]) for x in test_inputs]
    fp32_metrics = evaluate_hazard_predictions(gt_masks, fp32_preds, class_names, prob_thr, sh_buf)
    max_abs_diff_fp32 = float(
        max(np.max(np.abs(a - b)) for a, b in zip(pt_preds, fp32_preds))
    )

    result: dict[str, Any] = {
        "input_shape": [1, 3, tile_size, tile_size],
        "pytorch_fp32": {
            "model_size_kb": round(pt_path.stat().st_size / 1024.0, 1),
            "latency": pt_bench,
            "macro_f1": pt_metrics["macro"]["f1"],
            "macro_iou": pt_metrics["macro"]["iou"],
        },
        "onnx_fp32": {
            "model_path": str(fp32_path),
            "model_size_kb": round(fp32_path.stat().st_size / 1024.0, 1),
            "latency": fp32_bench,
            "macro_f1": fp32_metrics["macro"]["f1"],
            "macro_iou": fp32_metrics["macro"]["iou"],
            "max_prob_abs_diff_vs_pytorch": round(max_abs_diff_fp32, 6),
        },
    }

    if int8_available:
        sess_int8 = ort.InferenceSession(
            str(int8_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        int8_bench = _benchmark_callable(
            lambda: sess_int8.run(None, {in_name: sample_np}), warmup=warmup, runs=runs
        )
        int8_preds = [_sigmoid(sess_int8.run(None, {in_name: x[None, ...]})[0][0]) for x in test_inputs]
        int8_metrics = evaluate_hazard_predictions(gt_masks, int8_preds, class_names, prob_thr, sh_buf)
        f1_drop = round(pt_metrics["macro"]["f1"] - int8_metrics["macro"]["f1"], 5)
        iou_drop = round(pt_metrics["macro"]["iou"] - int8_metrics["macro"]["iou"], 5)
        max_f1_drop = float(cfg["onnx"]["max_int8_f1_drop"])
        max_iou_drop = float(cfg["onnx"]["max_int8_iou_drop"])
        passed = (f1_drop <= max_f1_drop) and (iou_drop <= max_iou_drop)

        result["onnx_int8"] = {
            "model_path": str(int8_path),
            "model_size_kb": round(int8_path.stat().st_size / 1024.0, 1),
            "latency": int8_bench,
            "macro_f1": int8_metrics["macro"]["f1"],
            "macro_iou": int8_metrics["macro"]["iou"],
            "f1_drop_vs_fp32": f1_drop,
            "iou_drop_vs_fp32": iou_drop,
            "guardrail_max_f1_drop": max_f1_drop,
            "guardrail_max_iou_drop": max_iou_drop,
            "guardrail_passed": passed,
        }

    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "onnx_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result
