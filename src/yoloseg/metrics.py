"""Pixel-level and instance-level segmentation metrics aligned with U-Net + Watershed."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_foreground_metrics(
    pred_fg: np.ndarray, gt_fg: np.ndarray, epsilon: float = 1e-7
) -> tuple[float, float]:
    """Compute foreground pixel-level Dice and IoU."""
    pred_bool = pred_fg > 0
    gt_bool = gt_fg > 0
    inter = float(np.logical_and(pred_bool, gt_bool).sum())
    union = float(np.logical_or(pred_bool, gt_bool).sum())
    total = float(pred_bool.sum() + gt_bool.sum())

    fg_iou = (inter + epsilon) / (union + epsilon)
    fg_dice = (2.0 * inter + epsilon) / (total + epsilon)
    return float(fg_dice), float(fg_iou)


def compute_iou_matrix(
    pred_instances: np.ndarray, gt_instances: np.ndarray, epsilon: float = 1e-7
) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise IoU matrix (n_pred, n_gt) and overlap-over-GT matrix (n_pred, n_gt)."""
    n_pred, n_gt = len(pred_instances), len(gt_instances)
    if n_pred == 0 or n_gt == 0:
        return np.zeros((n_pred, n_gt), dtype=np.float32), np.zeros((n_pred, n_gt), dtype=np.float32)

    p_flat = pred_instances.reshape(n_pred, -1).astype(np.float32)
    g_flat = gt_instances.reshape(n_gt, -1).astype(np.float32)

    intersection = p_flat @ g_flat.T
    p_area = p_flat.sum(axis=1, keepdims=True)
    g_area = g_flat.sum(axis=1, keepdims=True).T
    union = p_area + g_area - intersection

    iou_matrix = intersection / (union + epsilon)
    overlap_over_gt = intersection / (g_area + epsilon)
    return iou_matrix, overlap_over_gt


def match_instances(iou: np.ndarray, threshold: float = 0.5) -> dict[str, float | int]:
    """Perform one-to-one Hungarian matching at `threshold` (identical to Silvia's watershed.py)."""
    prediction_count, target_count = iou.shape
    if prediction_count and target_count:
        rewards = (iou >= threshold).astype(np.float32) + iou / 1000.0
        prediction_indices, target_indices = linear_sum_assignment(rewards, maximize=True)
        true_positives = int(np.sum(iou[prediction_indices, target_indices] >= threshold))
    else:
        true_positives = 0

    false_positives = prediction_count - true_positives
    false_negatives = target_count - true_positives
    precision = true_positives / prediction_count if prediction_count else float(target_count == 0)
    recall = true_positives / target_count if target_count else float(prediction_count == 0)
    denominator = 2 * true_positives + false_positives + false_negatives
    f1 = 2 * true_positives / denominator if denominator else 1.0
    fnr = false_negatives / target_count if target_count else 0.0

    return {
        "tp": true_positives,
        "fp": false_positives,
        "fn": false_negatives,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fnr": float(fnr),
    }


def mean_average_precision(
    iou: np.ndarray, thresholds: Sequence[float] = tuple(np.arange(0.5, 1.0, 0.05))
) -> float:
    """Data Science Bowl-style mean average precision across IoU thresholds (0.50:0.95:0.05)."""
    scores = []
    for threshold in thresholds:
        match = match_instances(iou, float(threshold))
        denominator = int(match["tp"]) + int(match["fp"]) + int(match["fn"])
        scores.append(int(match["tp"]) / denominator if denominator else 1.0)
    return float(np.mean(scores))


def evaluate_single_image(
    pred_instances: np.ndarray,
    pred_fg: np.ndarray,
    gt_instances: np.ndarray,
    gt_fg: np.ndarray,
    primary_iou_thresh: float = 0.5,
) -> dict[str, float | int]:
    """Compute all pixel-level, instance-level, and crowding error metrics for one image."""
    fg_dice, fg_iou = compute_foreground_metrics(pred_fg, gt_fg)
    iou_matrix, overlap_over_gt = compute_iou_matrix(pred_instances, gt_instances)

    # Primary threshold (IoU >= 0.50 to match U-Net + Watershed)
    match_50 = match_instances(iou_matrix, threshold=primary_iou_thresh)
    # Relaxed threshold (IoU >= 0.30 from original YoloSeg.ipynb)
    match_30 = match_instances(iou_matrix, threshold=0.30)

    dsb_map = mean_average_precision(iou_matrix)

    # Merge error: a single predicted mask covering >= 50% of 2 or more GT nuclei
    merges = int(np.sum(np.sum(overlap_over_gt >= 0.5, axis=1) >= 2)) if len(iou_matrix) else 0
    # Split error: a single GT nucleus covered (>= 50% of predicted mask area) by 2+ predictions
    p_flat = pred_instances.reshape(len(pred_instances), -1).astype(np.float32) if len(pred_instances) else np.zeros((0, 1))
    g_flat = gt_instances.reshape(len(gt_instances), -1).astype(np.float32) if len(gt_instances) else np.zeros((0, 1))
    if len(pred_instances) and len(gt_instances):
        inter = p_flat @ g_flat.T
        p_area = p_flat.sum(axis=1, keepdims=True)
        overlap_over_pred = inter / (p_area + 1e-7)
        splits = int(np.sum(np.sum(overlap_over_pred >= 0.5, axis=0) >= 2))
    else:
        splits = 0

    return {
        "tp": int(match_50["tp"]),
        "fp": int(match_50["fp"]),
        "fn": int(match_50["fn"]),
        "precision": float(match_50["precision"]),
        "recall": float(match_50["recall"]),
        "f1": float(match_50["f1"]),
        "fnr": float(match_50["fnr"]),
        "f1_iou30": float(match_30["f1"]),
        "fnr_iou30": float(match_30["fnr"]),
        "precision_iou30": float(match_30["precision"]),
        "recall_iou30": float(match_30["recall"]),
        "map": float(dsb_map),
        "fg_dice": float(fg_dice),
        "fg_iou": float(fg_iou),
        "merge_errors": int(merges),
        "split_errors": int(splits),
        "predicted_instances": int(len(pred_instances)),
        "target_instances": int(len(gt_instances)),
    }


def aggregate_rows(rows: list[dict[str, float | int]]) -> dict[str, float | int]:
    """Compute micro-aggregated and macro-averaged metrics (matching Silvia's `aggregate()` + Christian's metrics)."""
    if not rows:
        return {}
    tp = sum(int(row["tp"]) for row in rows)
    fp = sum(int(row["fp"]) for row in rows)
    fn = sum(int(row["fn"]) for row in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    global_fnr = fn / (tp + fn) if tp + fn else 0.0

    times = [float(row.get("time_ms", 0.0)) for row in rows]
    pre_times = [float(row.get("preprocess_ms", 0.0)) for row in rows]
    inf_times = [float(row.get("inference_ms", 0.0)) for row in rows]
    post_times = [float(row.get("postprocess_ms", 0.0)) for row in rows]

    median_ms = float(np.median(times)) if times else 0.0
    mean_ms = float(np.mean(times)) if times else 0.0

    return {
        "images": len(rows),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "global_fnr": float(global_fnr),
        "mean_image_precision": float(np.mean([float(row["precision"]) for row in rows])),
        "mean_image_recall": float(np.mean([float(row["recall"]) for row in rows])),
        "mean_image_f1": float(np.mean([float(row["f1"]) for row in rows])),
        "mean_image_fnr": float(np.mean([float(row["fnr"]) for row in rows])),
        "mean_image_f1_iou30": float(np.mean([float(row["f1_iou30"]) for row in rows])),
        "mean_image_fnr_iou30": float(np.mean([float(row["fnr_iou30"]) for row in rows])),
        "mean_average_precision": float(np.mean([float(row["map"]) for row in rows])),
        "mean_fg_dice": float(np.mean([float(row["fg_dice"]) for row in rows])),
        "mean_fg_iou": float(np.mean([float(row["fg_iou"]) for row in rows])),
        "total_merge_errors": sum(int(row["merge_errors"]) for row in rows),
        "mean_merge_errors": float(np.mean([float(row["merge_errors"]) for row in rows])),
        "total_split_errors": sum(int(row["split_errors"]) for row in rows),
        "mean_split_errors": float(np.mean([float(row["split_errors"]) for row in rows])),
        "predicted_instances": sum(int(row["predicted_instances"]) for row in rows),
        "target_instances": sum(int(row["target_instances"]) for row in rows),
        "median_time_ms": median_ms,
        "mean_time_ms": mean_ms,
        "std_time_ms": float(np.std(times)) if times else 0.0,
        "median_preprocess_ms": float(np.median(pre_times)) if pre_times else 0.0,
        "median_inference_ms": float(np.median(inf_times)) if inf_times else 0.0,
        "median_postprocess_ms": float(np.median(post_times)) if post_times else 0.0,
        "fps_from_median": float(1000.0 / median_ms) if median_ms > 0 else 0.0,
    }
