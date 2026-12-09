"""Evaluate YOLOv8n-Seg and generate publication figures matching `kim-project-unet`."""

from __future__ import annotations

import copy
import csv
import json
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage as ndi
from tqdm.auto import tqdm
from ultralytics import YOLO

from .data import load_gt_instances
from .metrics import aggregate_rows, evaluate_single_image

# Reference metrics from Silvia's U-Net + Watershed (`watershed_metrics.json` & `PRESENTATION_NOTES.md`)
UNET_REFERENCE = {
    "parameters_count": 486553,
    "val_pixel_dice": 0.829,
    "val_pixel_iou": 0.741,
    "unet_inference_ms_per_image": 1000.0 * 4.913392321963329 / 134.0,  # 36.67 ms
    "watershed_ms_per_image": 15.998958940565615,                       # 16.00 ms
    "total_ms_per_image": (1000.0 * 4.913392321963329 / 134.0) + 15.998958940565615,  # 52.67 ms
    "connected_components": {
        "precision": 0.804929208180388,
        "recall": 0.4728897104128158,
        "f1": 0.5957694546865904,
        "fnr": 1.0 - 0.4728897104128158,
        "mean_image_f1": 0.6926818924361324,
        "mean_average_precision": 0.36724975926964043,
    },
    "watershed": {
        "precision": 0.6785513229498968,
        "recall": 0.5569932224276032,
        "f1": 0.6117925725403942,
        "fnr": 1.0 - 0.5569932224276032,
        "mean_image_f1": 0.6559747029256844,
        "mean_average_precision": 0.29633222238098345,
    },
    "density_groups": {
        "Low": {"images": 45, "f1": 0.6961506961506961, "precision": 0.628698224852071, "recall": 0.7798165137614679, "fnr": 1.0 - 0.7798165137614679},
        "Medium": {"images": 44, "f1": 0.7068775285031261, "precision": 0.6839857651245551, "recall": 0.7313546423135464, "fnr": 1.0 - 0.7313546423135464},
        "High": {"images": 45, "f1": 0.565918030706763, "precision": 0.6865763546798029, "recall": 0.4813295920569825, "fnr": 1.0 - 0.4813295920569825},
    },
}


def load_unet_reference(path: Path | None) -> dict:
    """Load measured U-Net metrics while retaining defaults for legacy result files."""
    reference = copy.deepcopy(UNET_REFERENCE)
    if path is None or not path.exists():
        return reference

    measured = json.loads(path.read_text(encoding="utf-8"))
    reference["parameters_count"] = int(
        measured.get("parameter_count", reference["parameters_count"])
    )
    reference["val_pixel_dice"] = float(
        measured.get("mean_fg_dice", reference["val_pixel_dice"])
    )
    reference["val_pixel_iou"] = float(
        measured.get("mean_fg_iou", reference["val_pixel_iou"])
    )
    reference["unet_inference_ms_per_image"] = float(
        measured.get(
            "unet_inference_ms_per_image",
            1000.0
            * float(measured.get("unet_inference_seconds", 0.0))
            / max(int(measured.get("validation_images", 1)), 1),
        )
    )
    reference["watershed_ms_per_image"] = float(
        measured.get(
            "median_postprocess_ms",
            measured.get("watershed_ms_per_image", reference["watershed_ms_per_image"]),
        )
    )
    reference["total_ms_per_image"] = (
        reference["unet_inference_ms_per_image"] + reference["watershed_ms_per_image"]
    )

    for destination, source in (
        ("connected_components", measured.get("connected_component_baseline", {})),
        ("watershed", measured),
    ):
        for key in ("precision", "recall", "f1", "mean_image_f1", "mean_average_precision"):
            if key in source:
                reference[destination][key] = float(source[key])
        reference[destination]["fnr"] = float(
            source.get("global_fnr", 1.0 - reference[destination]["recall"])
        )

    for name, group in measured.get("density_groups", {}).items():
        if name not in reference["density_groups"]:
            continue
        for key in ("images", "precision", "recall", "f1"):
            if key in group:
                reference["density_groups"][name][key] = group[key]
        reference["density_groups"][name]["fnr"] = float(
            group.get("fnr", 1.0 - float(reference["density_groups"][name]["recall"]))
        )
    return reference


def instances_to_label_map(instances: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Convert (N, H, W) binary instance stack into a 2D integer label map (H, W)."""
    labels = np.zeros(shape, dtype=np.int32)
    for idx, inst in enumerate(instances, start=1):
        labels[inst > 0] = idx
    return labels


def colorize_instances(labels: np.ndarray) -> np.ndarray:
    """Colorize integer instance label map using the `turbo` colormap (identical to Silvia's)."""
    colors = plt.get_cmap("turbo")(np.linspace(0, 1, max(int(labels.max()), 1) + 1))[:, :3]
    colors[0] = 0
    return colors[labels]


def overlay_boundaries(image_rgb: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Overlay red instance boundaries on a normalized [0, 1] RGB image (identical to Silvia's)."""
    result = image_rgb.astype(np.float32).copy()
    if result.max() > 1.0:
        result /= 255.0
    boundary = labels != ndi.minimum_filter(labels, size=3)
    boundary &= labels > 0
    result[boundary] = (1.0, 0.15, 0.05)
    return result


def load_prediction_image(path: Path, square_size: int | None = None):
    """Return BGR model input and native RGB display image, without loading labels."""
    if square_size is None:
        bgr = cv2.imread(str(path))
        return bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if square_size < 1:
        raise ValueError("Square size must be positive")
    with Image.open(path) as source:
        rgb = source.convert("RGB")
        native = np.asarray(rgb)
        square = np.asarray(rgb.resize((square_size, square_size), Image.Resampling.BILINEAR))
    return square[..., ::-1].copy(), native


def infer_and_evaluate_split(
    model: YOLO,
    image_ids: list[str],
    id_to_path: dict[str, Path],
    imgsz: int = 640,
    conf: float = 0.25,
    nms_iou: float = 0.5,
    max_det: int = 1000,
    eval_iou_thresh: float = 0.5,
    device: str | None = None,
    square_size: int | None = None,
) -> tuple[list[dict[str, float | int | str]], list[dict]]:
    """Run timed end-to-end YOLOv8n-Seg inference + evaluation across `image_ids`."""
    # GPU warm-up pass on first image
    if image_ids:
        first_dir = id_to_path[image_ids[0]]
        first_path = first_dir / "images" / f"{image_ids[0]}.png"
        first_img = (load_prediction_image(first_path, square_size)[0] if square_size
                     else str(first_path))
        _ = model.predict(first_img, imgsz=imgsz, device=device, verbose=False,
                          conf=conf, iou=nms_iou, max_det=max_det, retina_masks=True)

    rows: list[dict[str, float | int | str]] = []
    visual_cache: list[dict] = []

    for img_id in tqdm(image_ids, desc="Evaluating YOLOv8n-Seg"):
        s_dir = id_to_path[img_id]
        img_path = s_dir / "images" / f"{img_id}.png"
        gt_inst, gt_fg = load_gt_instances(s_dir)
        h, w = gt_fg.shape

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_start = time.perf_counter()

        # 1. Preprocessing (image load)
        t_pre0 = time.perf_counter()
        img_bgr, img_rgb = load_prediction_image(img_path, square_size)
        t_pre1 = time.perf_counter()

        # 2. Model Inference + NMS
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_inf0 = time.perf_counter()
        res = model.predict(
            img_bgr,
            imgsz=imgsz,
            conf=conf,
            iou=nms_iou,
            max_det=max_det,
            device=device,
            retina_masks=True,
            verbose=False,
        )[0]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_inf1 = time.perf_counter()

        # 3. Postprocessing (mask extraction, resizing to native HxW, foreground union)
        t_post0 = time.perf_counter()
        if res.masks is not None and len(res.masks.data) > 0:
            raw_masks = res.masks.data.cpu().numpy()
            pred_inst = (raw_masks > 0.5).astype(np.uint8)
            if pred_inst.shape[1:] != (h, w):
                pred_inst = np.stack(
                    [cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) for m in pred_inst]
                )
            pred_fg = (pred_inst.sum(axis=0) > 0).astype(np.uint8)
            # Confidence-weighted heatmap for pipeline visualization
            confs = res.boxes.conf.cpu().numpy()[:, None, None] if res.boxes is not None else np.ones((len(pred_inst), 1, 1))
            prob_map = np.clip(np.max(pred_inst * confs, axis=0), 0.0, 1.0)
            boxes_xyxy = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
            if square_size is not None:
                boxes_xyxy = boxes_xyxy * np.array([w, h, w, h]) / square_size
        else:
            pred_inst = np.zeros((0, h, w), dtype=np.uint8)
            pred_fg = np.zeros((h, w), dtype=np.uint8)
            prob_map = np.zeros((h, w), dtype=np.float32)
            boxes_xyxy = np.zeros((0, 4))

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_end = time.perf_counter()

        preprocess_ms = (t_pre1 - t_pre0) * 1000.0
        inference_ms = (t_inf1 - t_inf0) * 1000.0
        postprocess_ms = (t_end - t_post0) * 1000.0
        total_ms = (t_end - t_start) * 1000.0

        metrics = evaluate_single_image(
            pred_inst, pred_fg, gt_inst, gt_fg, primary_iou_thresh=eval_iou_thresh
        )
        metrics.update(
            {
                "image_id": img_id,
                "gt_nuclei_count": int(len(gt_inst)),
                "instance_f1": float(metrics["f1"]),
                "preprocess_ms": float(preprocess_ms),
                "inference_ms": float(inference_ms),
                "postprocess_ms": float(postprocess_ms),
                "time_ms": float(total_ms),
            }
        )
        rows.append(metrics)

        visual_cache.append(
            {
                "image_id": img_id,
                "image_rgb": img_rgb,
                "gt_inst": gt_inst,
                "gt_fg": gt_fg,
                "pred_inst": pred_inst,
                "pred_fg": pred_fg,
                "prob_map": prob_map,
                "boxes_xyxy": boxes_xyxy,
                "metrics": metrics,
            }
        )

    # Assign both 2-way (median) and 3-way (tertile) density groups
    counts = np.array([int(r["target_instances"]) for r in rows])
    median_count = float(np.median(counts)) if len(counts) else 0.0
    q33, q67 = np.quantile(counts, (1 / 3, 2 / 3)) if len(counts) else (0.0, 0.0)

    for r in rows:
        c = int(r["target_instances"])
        r["density_group_2way"] = "Low-Density" if c <= median_count else "High-Density"
        if c <= q33:
            r["density_group_3way"] = "Low"
        elif c <= q67:
            r["density_group_3way"] = "Medium"
        else:
            r["density_group_3way"] = "High"

    return rows, visual_cache


def save_yolo_pipeline_figure(path: Path, visual_cache: list[dict]) -> None:
    """Create 6-panel YOLOv8n-Seg pipeline figure matching Silvia's `watershed_pipeline.png`."""
    counts = np.array([len(v["gt_inst"]) for v in visual_cache])
    candidates = np.where((counts >= 40) & (counts <= 100))[0]
    if not len(candidates):
        candidates = np.arange(len(counts))
    idx = int(max(candidates, key=lambda i: float(visual_cache[i]["metrics"]["f1"])))
    item = visual_cache[idx]

    img_rgb = item["image_rgb"].astype(np.float32) / 255.0
    h, w = img_rgb.shape[:2]
    gt_labels = instances_to_label_map(item["gt_inst"], (h, w))
    pred_labels = instances_to_label_map(item["pred_inst"], (h, w))

    # Panel 4: Detections + centroids
    boxes_canvas = img_rgb.copy()
    fig, axes = plt.subplots(1, 6, figsize=(18, 3.4))
    panels = [
        (img_rgb, "Microscopy image", None),
        (colorize_instances(gt_labels), f"Ground truth\n{len(item['gt_inst'])} nuclei", None),
        (item["prob_map"], "YOLOv8n-Seg confidence", "viridis"),
        (boxes_canvas, f"Detected boxes + centers\n{len(item['pred_inst'])} detections", None),
        (colorize_instances(pred_labels), f"Predicted instances\n{len(item['pred_inst'])} masks", None),
        (
            overlay_boundaries(img_rgb, pred_labels),
            f"Result overlay\nF1={float(item['metrics']['f1']):.3f} | Dice={float(item['metrics']['fg_dice']):.3f}",
            None,
        ),
    ]
    for axis, (panel, title, cmap) in zip(axes, panels):
        axis.imshow(panel, cmap=cmap)
        if title.startswith("Detected boxes"):
            for box in item["boxes_xyxy"]:
                x1, y1, x2, y2 = box
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                axis.scatter([cx], [cy], s=6, c="cyan", marker="x")
        axis.set_title(title, fontsize=10)
        axis.axis("off")

    fig.suptitle("End-to-end YOLOv8n-Seg nucleus instance segmentation pipeline", fontsize=15, fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_yolo_examples_figure(path: Path, visual_cache: list[dict]) -> None:
    """Create 3x4 grid across Low, Medium, and High density matching Silvia's `watershed_examples.png`."""
    counts = np.array([len(v["gt_inst"]) for v in visual_cache])
    selected = []
    labels = ("Low density", "Medium density", "High density")
    for quantile in (0.2, 0.5, 0.8):
        desired = int(np.quantile(counts, quantile))
        candidates = np.argsort(np.abs(counts - desired))[:12]
        selected.append(int(max(candidates, key=lambda i: float(visual_cache[i]["metrics"]["f1"]))))

    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for row_idx, (idx, density_label) in enumerate(zip(selected, labels)):
        item = visual_cache[idx]
        img_rgb = item["image_rgb"].astype(np.float32) / 255.0
        h, w = img_rgb.shape[:2]
        gt_labels = instances_to_label_map(item["gt_inst"], (h, w))
        pred_labels = instances_to_label_map(item["pred_inst"], (h, w))
        m = item["metrics"]

        panels = (
            (img_rgb, f"{density_label}: image"),
            (colorize_instances(gt_labels), f"Ground truth ({len(item['gt_inst'])})"),
            (colorize_instances(pred_labels), f"Predicted instances ({len(item['pred_inst'])})"),
            (overlay_boundaries(img_rgb, pred_labels), f"Overlay — F1 {float(m['f1']):.3f} ({float(m['time_ms']):.1f} ms)"),
        )
        for axis, (panel, title) in zip(axes[row_idx], panels):
            axis.imshow(panel)
            axis.set_title(title, fontsize=10)
            axis.axis("off")

    fig.suptitle("YOLOv8n-Seg across nucleus densities", fontsize=15, fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def compute_and_save_density_figures(
    path: Path, rows: list[dict[str, float | int | str]]
) -> dict[str, dict]:
    """Compute both 3-way (Low/Med/High) and 2-way (Low/High) density summaries and plot."""
    counts = np.array([int(r["target_instances"]) for r in rows])
    q33, q67 = np.quantile(counts, (1 / 3, 2 / 3))
    median_c = float(np.median(counts))

    groups_3way = {
        "Low": counts <= q33,
        "Medium": (counts > q33) & (counts <= q67),
        "High": counts > q67,
    }
    groups_2way = {
        "Low-Density": counts <= median_c,
        "High-Density": counts > median_c,
    }

    summaries_3way = {}
    for name, mask in groups_3way.items():
        g_rows = [r for r, keep in zip(rows, mask) if keep]
        agg = aggregate_rows(g_rows)
        summaries_3way[name] = {
            "images": len(g_rows),
            "f1": float(agg["f1"]),
            "precision": float(agg["precision"]),
            "recall": float(agg["recall"]),
            "fnr": float(agg["global_fnr"]),
            "mean_fg_dice": float(agg["mean_fg_dice"]),
            "mean_merge_errors": float(agg["mean_merge_errors"]),
            "median_time_ms": float(agg["median_time_ms"]),
        }

    summaries_2way = {}
    for name, mask in groups_2way.items():
        g_rows = [r for r, keep in zip(rows, mask) if keep]
        agg = aggregate_rows(g_rows)
        summaries_2way[name] = {
            "images": len(g_rows),
            "f1": float(agg["f1"]),
            "mean_image_f1": float(agg["mean_image_f1"]),
            "mean_image_f1_iou30": float(agg["mean_image_f1_iou30"]),
            "precision": float(agg["precision"]),
            "recall": float(agg["recall"]),
            "fnr": float(agg["global_fnr"]),
            "mean_image_fnr": float(agg["mean_image_fnr"]),
            "mean_fg_dice": float(agg["mean_fg_dice"]),
            "mean_fg_iou": float(agg["mean_fg_iou"]),
            "mean_merge_errors": float(agg["mean_merge_errors"]),
            "median_time_ms": float(agg["median_time_ms"]),
        }

    # Plot 2-panel density chart: (Left) 3-way matching Silvia's watershed_density_metrics.png, (Right) Crowding FNR & Merge errors
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

    names3 = list(summaries_3way.keys())
    x3 = np.arange(len(names3))
    w = 0.22
    for offset, metric in zip((-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w), ("precision", "recall", "f1", "fnr")):
        vals = [summaries_3way[n][metric] for n in names3]
        lbl = "FNR (Missed)" if metric == "fnr" else metric.capitalize()
        bars = axes[0].bar(x3 + offset, vals, w, label=lbl)
        axes[0].bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    axes[0].set_xticks(x3, [f"{n}\n(n={summaries_3way[n]['images']})" for n in names3])
    axes[0].set_ylim(0, 1.1)
    axes[0].set_ylabel("Instance metric at IoU ≥ 0.50")
    axes[0].set_title("YOLOv8n-Seg performance by nucleus density (Tertiles)")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    names2 = list(summaries_2way.keys())
    x2 = np.arange(len(names2))
    w2 = 0.22
    for offset, (metric, lbl) in zip(
        (-1.5 * w2, -0.5 * w2, 0.5 * w2, 1.5 * w2),
        (("mean_fg_dice", "FG Dice"), ("f1", "Inst F1"), ("fnr", "FNR (Missed)"), ("mean_image_fnr", "Mean Img FNR")),
    ):
        vals = [summaries_2way[n][metric] for n in names2]
        bars = axes[1].bar(x2 + offset, vals, w2, label=lbl)
        axes[1].bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    axes[1].set_xticks(
        x2,
        [
            f"{n}\n(n={summaries_2way[n]['images']}, merges={summaries_2way[n]['mean_merge_errors']:.2f}/img)"
            for n in names2
        ],
    )
    axes[1].set_ylim(0, 1.1)
    axes[1].set_ylabel("Score / Error Rate")
    axes[1].set_title(f"Low vs High Density Split (Median = {median_c:.0f} nuclei/img)")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {"tertiles_3way": summaries_3way, "median_2way": summaries_2way, "median_nuclei_threshold": median_c}


def save_yolo_vs_unet_comparison(
    path: Path,
    yolo_summary: dict[str, float | int],
    yolo_density_3way: dict[str, dict],
    unet_ref: dict = UNET_REFERENCE,
) -> None:
    """Create 3-panel head-to-head comparison figure: YOLOv8n-Seg vs U-Net + Watershed."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: Overall Segmentation & Instance Metrics (RQ1)
    metrics_keys = ("fg_dice", "fg_iou", "precision", "recall", "f1")
    labels_p1 = ("FG Dice", "FG IoU", "Inst Precision", "Inst Recall", "Inst F1")
    unet_cc_vals = [
        unet_ref["val_pixel_dice"],
        unet_ref["val_pixel_iou"],
        unet_ref["connected_components"]["precision"],
        unet_ref["connected_components"]["recall"],
        unet_ref["connected_components"]["f1"],
    ]
    unet_ws_vals = [
        unet_ref["val_pixel_dice"],
        unet_ref["val_pixel_iou"],
        unet_ref["watershed"]["precision"],
        unet_ref["watershed"]["recall"],
        unet_ref["watershed"]["f1"],
    ]
    yolo_vals = [
        float(yolo_summary["mean_fg_dice"]),
        float(yolo_summary["mean_fg_iou"]),
        float(yolo_summary["precision"]),
        float(yolo_summary["recall"]),
        float(yolo_summary["f1"]),
    ]

    x1 = np.arange(len(labels_p1))
    w1 = 0.26
    b1 = axes[0].bar(x1 - w1, unet_cc_vals, w1, label="U-Net (Connected Comp.)")
    b2 = axes[0].bar(x1, unet_ws_vals, w1, label="U-Net + Watershed")
    b3 = axes[0].bar(x1 + w1, yolo_vals, w1, label="YOLOv8n-Seg (Ours)")
    axes[0].bar_label(b1, fmt="%.2f", padding=2, fontsize=7.5)
    axes[0].bar_label(b2, fmt="%.2f", padding=2, fontsize=7.5)
    axes[0].bar_label(b3, fmt="%.2f", padding=2, fontsize=7.5)
    axes[0].set_xticks(x1, labels_p1, rotation=12)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("Score")
    axes[0].set_title("RQ1: Accuracy Comparison (Pixel & Instance IoU ≥ 0.50)")
    axes[0].legend(loc="lower left", fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: End-to-End Speed vs Accuracy Breakdown (RQ2)
    pipelines = ["U-Net + Watershed\n(Silvia Baseline)", "YOLOv8n-Seg\n(Christian Pipeline)"]
    inf_times = [
        unet_ref["unet_inference_ms_per_image"],
        float(yolo_summary["median_preprocess_ms"]) + float(yolo_summary["median_inference_ms"]),
    ]
    post_times = [
        unet_ref["watershed_ms_per_image"],
        float(yolo_summary["median_postprocess_ms"]),
    ]
    x2 = np.arange(len(pipelines))
    w2 = 0.42
    p_inf = axes[1].bar(x2, inf_times, w2, label="Preprocess + Inference (ms)", color="#2b7bba")
    p_post = axes[1].bar(x2, post_times, w2, bottom=inf_times, label="Postprocess / Watershed (ms)", color="#f28e2b")
    totals = [i + p for i, p in zip(inf_times, post_times)]
    for i, total in enumerate(totals):
        axes[1].text(i, total + 1.2, f"Total: {total:.2f} ms\n({1000.0/total:.1f} FPS)", ha="center", fontweight="bold", fontsize=9)
    axes[1].set_xticks(x2, pipelines)
    axes[1].set_ylim(0, max(totals) * 1.28)
    axes[1].set_ylabel("End-to-End Time per Image (ms)")
    axes[1].set_title("RQ2: Computational Efficiency (ms / image)")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Crowding Effect — FNR (Missed Nuclei) & Instance F1 across Density Groups (RQ3)
    d_names = ["Low", "Medium", "High"]
    x3 = np.arange(len(d_names))
    w3 = 0.20
    unet_f1_d = [unet_ref["density_groups"][d]["f1"] for d in d_names]
    yolo_f1_d = [yolo_density_3way[d]["f1"] for d in d_names]
    unet_fnr_d = [unet_ref["density_groups"][d]["fnr"] for d in d_names]
    yolo_fnr_d = [yolo_density_3way[d]["fnr"] for d in d_names]

    c1 = axes[2].bar(x3 - 1.5 * w3, unet_f1_d, w3, label="U-Net+WS F1", color="#4e79a7")
    c2 = axes[2].bar(x3 - 0.5 * w3, yolo_f1_d, w3, label="YOLOv8n-Seg F1", color="#59a14f")
    c3 = axes[2].bar(x3 + 0.5 * w3, unet_fnr_d, w3, label="U-Net+WS FNR (Missed)", color="#e15759")
    c4 = axes[2].bar(x3 + 1.5 * w3, yolo_fnr_d, w3, label="YOLOv8n-Seg FNR (Missed)", color="#f28e2b")
    for b in (c1, c2, c3, c4):
        axes[2].bar_label(b, fmt="%.2f", padding=2, fontsize=7.5)
    axes[2].set_xticks(x3, [f"{d} Density" for d in d_names])
    axes[2].set_ylim(0, 1.12)
    axes[2].set_ylabel("Instance F1 / False Negative Rate")
    axes[2].set_title("RQ3: Crowding Impact on F1 & Missed Nuclei (FNR)")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("Team 10 Comparison: Lightweight YOLOv8n-Seg vs Compact U-Net + Watershed", fontsize=15, fontweight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_training_curves_from_yolo_csv(results_csv_path: Path, out_png_path: Path) -> None:
    """Plot YOLOv8n-Seg training curves in the same 3-panel style as Silvia's `training_curves.png`."""
    if not Path(results_csv_path).exists():
        return
    df = pd.read_csv(results_csv_path)
    df.columns = [c.strip() for c in df.columns]
    epochs = df["epoch"] + 1 if "epoch" in df.columns else np.arange(1, len(df) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    # Panel 1: Segmentation & Box Loss
    if "train/seg_loss" in df.columns and "val/seg_loss" in df.columns:
        axes[0].plot(epochs, df["train/seg_loss"], label="train seg_loss", linewidth=2)
        axes[0].plot(epochs, df["val/seg_loss"], label="val seg_loss", linewidth=2)
    axes[0].set_title("Segmentation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Panel 2: Mask Precision & Recall
    if "metrics/precision(M)" in df.columns and "metrics/recall(M)" in df.columns:
        axes[1].plot(epochs, df["metrics/precision(M)"], label="val mask precision", linewidth=2)
        axes[1].plot(epochs, df["metrics/recall(M)"], label="val mask recall", linewidth=2)
    axes[1].set_title("Validation Mask Precision & Recall")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # Panel 3: Mask mAP50 & mAP50-95
    if "metrics/mAP50(M)" in df.columns and "metrics/mAP50-95(M)" in df.columns:
        axes[2].plot(epochs, df["metrics/mAP50(M)"], label="val mAP@0.50 (Mask)", linewidth=2)
        axes[2].plot(epochs, df["metrics/mAP50-95(M)"], label="val mAP@0.50:0.95 (Mask)", linewidth=2)
    axes[2].set_title("Validation Mask mAP")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
