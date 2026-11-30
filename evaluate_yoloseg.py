"""Top-level CLI evaluator for YOLOv8n-Seg (mirrors Silvia's `evaluate_watershed.py`)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ultralytics import YOLO

from src.yoloseg.data import create_shared_splits, find_image_dirs
from src.yoloseg.evaluate import (
    compute_and_save_density_figures,
    infer_and_evaluate_split,
    load_unet_reference,
    save_training_curves_from_yolo_csv,
    save_yolo_examples_figure,
    save_yolo_pipeline_figure,
    save_yolo_vs_unet_comparison,
)
from src.yoloseg.metrics import aggregate_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8n-Seg and compare with U-Net + Watershed")
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("outputs/yolov8n_seg/train_run/weights/best.pt"),
        help="Path to trained YOLOv8n-Seg best.pt weights",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/stage1_train"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/yolov8n_seg"))
    parser.add_argument(
        "--eval-split",
        choices=("test", "val", "unet_val_134"),
        default="test",
        help="Subset to evaluate: 'test' (67 images, 80/10/10) or 'unet_val_134' (all 134 images from Silvia's validation split).",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.50)
    parser.add_argument("--eval-iou", type=float, default=0.50)
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Ultralytics device, for example '0', '1', or 'cpu'",
    )
    parser.add_argument(
        "--unet-metrics",
        type=Path,
        default=Path("outputs/unet_baseline_128/watershed_metrics.json"),
        help="Measured U-Net metrics JSON used for comparison (built-in baseline if absent)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_dir = args.output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    id_to_path = find_image_dirs(args.data_dir)
    split_path = args.output_dir / "split.json"
    if split_path.exists():
        splits = json.loads(split_path.read_text(encoding="utf-8"))
    else:
        splits = create_shared_splits(list(id_to_path.keys()), seed=42, mode="shared_unet")
        split_path.write_text(json.dumps(splits, indent=2), encoding="utf-8")

    eval_ids = list(splits[args.eval_split])
    model = YOLO(str(args.weights))
    unet_reference = load_unet_reference(args.unet_metrics)

    rows, visual_cache = infer_and_evaluate_split(
        model=model,
        image_ids=eval_ids,
        id_to_path=id_to_path,
        imgsz=args.imgsz,
        conf=args.conf,
        nms_iou=args.nms_iou,
        eval_iou_thresh=args.eval_iou,
        device=args.device,
    )

    summary = aggregate_rows(rows)
    density_info = compute_and_save_density_figures(results_dir / "yoloseg_density_metrics.png", rows)
    summary["density_groups"] = density_info["tertiles_3way"]
    summary["density_groups_2way"] = density_info["median_2way"]
    summary["median_nuclei_threshold"] = density_info["median_nuclei_threshold"]
    summary["unet_reference_comparison"] = unet_reference

    # Write per-image CSV (matching Silvia's watershed_per_image.csv + Christian's extra columns)
    per_image_csv = args.output_dir / "yoloseg_per_image.csv"
    with per_image_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Write JSON summary (matching Silvia's watershed_metrics.json)
    metrics_json = args.output_dir / "yoloseg_metrics.json"
    metrics_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save visual figures
    save_yolo_pipeline_figure(results_dir / "yoloseg_pipeline.png", visual_cache)
    save_yolo_examples_figure(results_dir / "yoloseg_examples.png", visual_cache)
    save_yolo_vs_unet_comparison(
        results_dir / "yoloseg_vs_unet_comparison.png",
        summary,
        density_info["tertiles_3way"],
        unet_reference,
    )
    yolo_train_csv = args.weights.parent.parent / "results.csv"
    save_training_curves_from_yolo_csv(yolo_train_csv, results_dir / "training_curves.png")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
