"""Top-level CLI evaluator for YOLOv8n-Seg (mirrors Silvia's `evaluate_watershed.py`)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from ultralytics import YOLO
import torch

from src.yoloseg.data import find_image_dirs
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
from src.experiments import file_digest, split_digest, validate_split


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
        choices=("test", "external_test", "val", "unet_val_134"),
        default="test",
        help="Subset to evaluate: 'test' (67 images, 80/10/10) or 'unet_val_134' (all 134 images from Silvia's validation split).",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--square-resize", action="store_true",
                        help="Match the optional square-resize training control")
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
        help="Required measured U-Net metrics JSON from the same evaluation subset",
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
        raise ValueError("Evaluation requires the training split.json in --output-dir; no split is inferred")
    validate_split(splits, require_test=True)
    if set(splits[args.eval_split]) - set(id_to_path):
        raise ValueError("Selected evaluation IDs are missing from --data-dir")
    if not args.unet_metrics.is_file():
        raise FileNotFoundError("Supply measured --unet-metrics for this seed; reference fallback is not allowed")
    training_metadata_path = args.weights.parent.parent.parent / "run_metadata.json"
    training_metadata = json.loads(training_metadata_path.read_text()) if training_metadata_path.exists() else {}
    if training_metadata and training_metadata["split_sha256"] != split_digest(splits):
        raise ValueError("Evaluation split differs from the recorded training split")
    trained_square = training_metadata.get("config", {}).get("square_resize", False)
    if bool(trained_square) != args.square_resize:
        raise ValueError("Evaluation resize policy differs from training")
    if trained_square and training_metadata["config"]["imgsz"] != args.imgsz:
        raise ValueError("Square evaluation size differs from training")

    eval_ids = list(splits[args.eval_split])
    unet_metrics = json.loads(args.unet_metrics.read_text())
    if unet_metrics.get("images", unet_metrics.get("validation_images")) != len(eval_ids):
        raise ValueError("U-Net comparison metrics use a different evaluation subset size")
    if unet_metrics.get("split_sha256", split_digest(splits)) != split_digest(splits):
        raise ValueError("U-Net comparison metrics use a different data split")
    if unet_metrics.get("evaluation_split", args.eval_split) != args.eval_split:
        raise ValueError("U-Net comparison metrics use a different partition")
    if training_metadata and unet_metrics.get("training_seed") != training_metadata["training_seed"]:
        raise ValueError("U-Net comparison metrics must use the same training seed")
    model = YOLO(str(args.weights))
    parameter_count = sum(parameter.numel() for parameter in model.model.parameters())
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
        square_size=args.imgsz if args.square_resize else None,
    )

    summary = aggregate_rows(rows)
    inference_device = model.predictor.device
    summary.update(
        input_resize_policy="PIL_bilinear_square" if args.square_resize else "Ultralytics_native",
        input_image_size=args.imgsz,
        training_seed=training_metadata.get("training_seed"),
        split_sha256=split_digest(splits), checkpoint_sha256=file_digest(args.weights),
        evaluation_split=args.eval_split,
        parameter_count=parameter_count,
        timing_protocol="batch1_image_io_preprocess_inference_postprocess_v1",
        timing_gpu=torch.cuda.get_device_name(inference_device) if inference_device.type == "cuda" else None,
    )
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
