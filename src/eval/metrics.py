"""Precision, Recall, F1, IoU, and Low-Sun South Pole Shadow False-Alarm Rate metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation


def calibrate_class_thresholds(
    gt_masks: list[np.ndarray],
    pred_probs: list[np.ndarray],
    num_classes: int = 3,
    grid: np.ndarray | None = None,
) -> list[float]:
    """Select per-class probability thresholds maximizing F1 on the held-out val split."""
    if grid is None:
        grid = np.linspace(0.25, 0.90, 14)
    best_thrs: list[float] = []
    for c in range(num_classes):
        best_f1 = -1.0
        best_t = 0.50
        for t in grid:
            tp = fp = fn = 0
            for gt, prob in zip(gt_masks, pred_probs):
                g = gt[c] > 0
                p = prob[c] >= float(t)
                tp += int(np.sum(g & p))
                fp += int(np.sum((~g) & p))
                fn += int(np.sum(g & (~p)))
            f1 = float(2 * tp / max(2 * tp + fp + fn, 1))
            if f1 > best_f1:
                best_f1 = f1
                best_t = float(t)
        best_thrs.append(round(best_t, 3))
    return best_thrs


def evaluate_hazard_predictions(
    gt_masks: list[np.ndarray],
    pred_probs: list[np.ndarray],
    class_names: dict[int, str],
    prob_threshold: float | list[float] = 0.50,
    shadow_buffer_px: int = 5,
) -> dict[str, Any]:
    """Compute per-class & macro Precision, Recall, F1, IoU, plus South Pole shadow FAR.

    Args:
        gt_masks: List of `(3, H, W)` binary ground-truth arrays.
        pred_probs: List of `(3, H, W)` predicted probability arrays in `[0, 1]`.
        class_names: Mapping `{0: 'crater', 1: 'boulder', 2: 'deep_shadow'}`.
        prob_threshold: Scalar or per-class list of binary decision thresholds.
        shadow_buffer_px: Dilation radius around true deep shadows for low-sun FAR audit.
    """
    num_classes = len(class_names)
    thrs = (
        [float(prob_threshold)] * num_classes
        if isinstance(prob_threshold, (int, float))
        else [float(x) for x in prob_threshold]
    )
    tp = np.zeros(num_classes, dtype=np.int64)
    fp = np.zeros(num_classes, dtype=np.int64)
    fn = np.zeros(num_classes, dtype=np.int64)
    tn = np.zeros(num_classes, dtype=np.int64)

    # Low-sun South Pole shadow false-alarm tracking for physical obstacles (crater & boulder)
    shadow_zone_neg_px = np.zeros(2, dtype=np.int64)  # 0: crater, 1: boulder
    shadow_zone_fp_px = np.zeros(2, dtype=np.int64)

    for gt, prob in zip(gt_masks, pred_probs):
        gt_bin = gt > 0
        pred_bin = np.stack([prob[c] >= thrs[c] for c in range(num_classes)], axis=0)

        for c in range(num_classes):
            g = gt_bin[c]
            p = pred_bin[c]
            tp[c] += int(np.sum(g & p))
            fp[c] += int(np.sum((~g) & p))
            fn[c] += int(np.sum(g & (~p)))
            tn[c] += int(np.sum((~g) & (~p)))

        # Deep-shadow zone (true shadows + penumbra rim buffer)
        shadow_zone = binary_dilation(gt_bin[2], iterations=shadow_buffer_px)
        for c in (0, 1):
            neg_in_shadow = shadow_zone & (~gt_bin[c])
            shadow_zone_neg_px[c] += int(np.sum(neg_in_shadow))
            shadow_zone_fp_px[c] += int(np.sum(neg_in_shadow & pred_bin[c]))

    per_class: dict[str, dict[str, float]] = {}
    f1s, ious, precs, recs = [], [], [], []
    for c in range(num_classes):
        name = class_names[c]
        prec = float(tp[c] / max(tp[c] + fp[c], 1))
        rec = float(tp[c] / max(tp[c] + fn[c], 1))
        f1 = float(2.0 * prec * rec / max(prec + rec, 1e-9))
        iou = float(tp[c] / max(tp[c] + fp[c] + fn[c], 1))
        per_class[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "iou": round(iou, 4),
            "support_px": int(tp[c] + fn[c]),
        }
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)
        ious.append(iou)

    crater_shadow_far = float(shadow_zone_fp_px[0] / max(shadow_zone_neg_px[0], 1))
    boulder_shadow_far = float(shadow_zone_fp_px[1] / max(shadow_zone_neg_px[1], 1))
    calib = compute_calibration_metrics(gt_masks, pred_probs, class_names)

    # 2-class physical obstacle macro average (excludes deep_shadow where both
    # labeling and classical baseline apply radiometric noise-floor thresholding)
    obs_indices = [c for c in range(num_classes) if class_names[c] in ("crater", "boulder")]
    if not obs_indices:
        obs_indices = list(range(min(2, num_classes)))

    return {
        "prob_threshold": prob_threshold,
        "per_class": per_class,
        "macro": {
            "precision": round(float(np.mean(precs)), 4),
            "recall": round(float(np.mean(recs)), 4),
            "f1": round(float(np.mean(f1s)), 4),
            "iou": round(float(np.mean(ious)), 4),
        },
        "obstacle_macro": {
            "classes": [class_names[c] for c in obs_indices],
            "precision": round(float(np.mean([precs[c] for c in obs_indices])), 4),
            "recall": round(float(np.mean([recs[c] for c in obs_indices])), 4),
            "f1": round(float(np.mean([f1s[c] for c in obs_indices])), 4),
            "iou": round(float(np.mean([ious[c] for c in obs_indices])), 4),
        },
        "low_sun_shadow_false_alarm_rate": {
            "crater_far_in_shadow_zone": round(crater_shadow_far, 5),
            "boulder_far_in_shadow_zone": round(boulder_shadow_far, 5),
            "mean_obstacle_far_in_shadow_zone": round(0.5 * (crater_shadow_far + boulder_shadow_far), 5),
        },
        "calibration": calib,
    }


def compute_calibration_metrics(
    gt_masks: list[np.ndarray],
    pred_probs: list[np.ndarray],
    class_names: dict[int, str],
    num_bins: int = 10,
) -> dict[str, Any]:
    """Compute per-class & macro Expected Calibration Error (ECE) and Brier Score.

    Essential for safety-critical spacecraft autonomy: well-calibrated hazard probabilities
    ensure downstream A* risk weighting reflects true physical obstacle likelihood.
    """
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    per_class: dict[str, dict[str, float]] = {}
    eces, briers = [], []

    for c, name in class_names.items():
        y_true = np.concatenate([(g[c] > 0).astype(np.float32).ravel() for g in gt_masks])
        y_prob = np.concatenate([np.clip(p[c], 0.0, 1.0).astype(np.float32).ravel() for p in pred_probs])
        brier = float(np.mean((y_prob - y_true) ** 2))
        ece = 0.0
        n = max(len(y_true), 1)
        for b in range(num_bins):
            lo, hi = edges[b], edges[b + 1]
            in_bin = (y_prob >= lo) & (y_prob <= hi if b == num_bins - 1 else y_prob < hi)
            cnt = int(np.sum(in_bin))
            if cnt > 0:
                acc = float(np.mean(y_true[in_bin]))
                conf = float(np.mean(y_prob[in_bin]))
                ece += (cnt / n) * abs(acc - conf)
        per_class[name] = {"ece": round(ece, 5), "brier": round(brier, 5)}
        eces.append(ece)
        briers.append(brier)

    return {
        "per_class": per_class,
        "macro_ece": round(float(np.mean(eces)), 5),
        "macro_brier": round(float(np.mean(briers)), 5),
    }
