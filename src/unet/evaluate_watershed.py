"""Evaluate and visualize watershed instance separation for a saved U-Net."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..yoloseg.metrics import aggregate_rows, evaluate_single_image

from .data import NucleiDataset
from .predict import load_model
from .watershed import (
    connected_component_instances,
    watershed_instances,
)


@dataclass(frozen=True)
class WatershedParameters:
    threshold: float = 0.55
    min_distance: int = 4
    min_size: int = 6
    peak_threshold: float = 1.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate U-Net plus marker-controlled watershed")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/unet_baseline_128"))
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Result destination; checkpoint and split are still read from --output-dir",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/stage1_train"))
    parser.add_argument(
        "--eval-split",
        type=str,
        default="val",
        help="Key from split.json to evaluate, such as val, test, or unet_val_134",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--tune", action="store_true", help="Tune watershed parameters on validation")
    parser.add_argument(
        "--parameters-file",
        type=Path,
        default=None,
        help="Read frozen watershed parameters from JSON (defaults to OUTPUT_DIR/watershed_parameters.json)",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Re-run U-Net inference even when cached validation probabilities exist",
    )
    return parser.parse_args()


def load_target_instances(sample_dir: Path, image_size: int | None = None) -> list[np.ndarray]:
    size = (image_size, image_size) if image_size is not None else None
    targets = []
    for path in sorted((sample_dir / "masks").glob("*.png")):
        mask = Image.open(path).convert("L")
        if size is not None:
            mask = mask.resize(size, resample=Image.Resampling.NEAREST)
        target = np.asarray(mask) > 0
        if target.any():
            targets.append(target)
    return targets


@torch.no_grad()
def infer_probabilities(
    model: torch.nn.Module, dataset: NucleiDataset, batch_size: int, device: torch.device
) -> tuple[np.ndarray, float]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    probabilities = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    for images, _ in tqdm(loader, desc="U-Net inference"):
        logits = model(images.to(device))
        probabilities.append(torch.sigmoid(logits).cpu().numpy()[:, 0])
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return np.concatenate(probabilities), elapsed


def _instance_stack(labels: np.ndarray) -> np.ndarray:
    """Convert a labeled instance image to the stack format used by shared metrics."""
    count = int(labels.max())
    if count == 0:
        return np.zeros((0, *labels.shape), dtype=np.uint8)
    return np.stack([(labels == index).astype(np.uint8) for index in range(1, count + 1)])


def _target_stack(targets: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    if not targets:
        return np.zeros((0, *shape), dtype=np.uint8)
    return np.stack(targets).astype(np.uint8)


def _resize_labels(labels: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Resize instance labels without creating or blending label IDs."""
    if labels.shape == shape:
        return labels
    height, width = shape
    resized = Image.fromarray(labels.astype(np.int32)).resize(
        (width, height), resample=Image.Resampling.NEAREST
    )
    return np.asarray(resized, dtype=np.int32)


def evaluate_parameters(
    probabilities: np.ndarray,
    targets: list[list[np.ndarray]],
    parameters: WatershedParameters,
) -> tuple[list[dict[str, float | int]], float]:
    rows = []
    started = time.perf_counter()
    for probability, target_instances in zip(probabilities, targets):
        image_started = time.perf_counter()
        instances, _, _ = watershed_instances(
            probability,
            threshold=parameters.threshold,
            min_distance=parameters.min_distance,
            min_size=parameters.min_size,
            peak_threshold=parameters.peak_threshold,
        )
        target_shape = target_instances[0].shape if target_instances else probability.shape
        instances = _resize_labels(instances, target_shape)
        postprocess_ms = 1000.0 * (time.perf_counter() - image_started)
        predicted = _instance_stack(instances)
        target = _target_stack(target_instances, target_shape)
        metrics = evaluate_single_image(
            predicted,
            instances > 0,
            target,
            target.any(axis=0) if len(target) else np.zeros(target_shape, dtype=bool),
        )
        metrics["postprocess_ms"] = postprocess_ms
        rows.append(metrics)
    return rows, time.perf_counter() - started


def aggregate(rows: list[dict[str, float | int]]) -> dict[str, float | int]:
    return aggregate_rows(rows)


def tune_parameters(
    probabilities: np.ndarray, targets: list[list[np.ndarray]]
) -> tuple[WatershedParameters, list[dict[str, float | int]]]:
    candidates = [
        WatershedParameters(
            threshold=threshold, min_distance=distance, min_size=size, peak_threshold=1.5
        )
        for threshold in (0.35, 0.45, 0.5, 0.55, 0.65)
        for distance in (3, 4, 5)
        for size in (4, 6, 10)
    ]
    summaries = []
    best_parameters = candidates[0]
    best_f1 = -1.0
    for parameters in tqdm(candidates, desc="Watershed tuning"):
        rows, _ = evaluate_parameters(probabilities, targets, parameters)
        summary = aggregate(rows)
        result = {**parameters.__dict__, **summary}
        summaries.append(result)
        if float(summary["f1"]) > best_f1:
            best_f1 = float(summary["f1"])
            best_parameters = parameters
    return best_parameters, summaries


def colorize_instances(labels: np.ndarray) -> np.ndarray:
    colors = plt.get_cmap("turbo")(np.linspace(0, 1, max(int(labels.max()), 1) + 1))[:, :3]
    colors[0] = 0
    return colors[labels]


def overlay_boundaries(image: np.ndarray, labels: np.ndarray) -> np.ndarray:
    result = image.copy()
    boundary = labels != ndi.minimum_filter(labels, size=3)
    boundary &= labels > 0
    result[boundary] = (1.0, 0.15, 0.05)
    return result


def target_label_map(targets: list[np.ndarray]) -> np.ndarray:
    labels = np.zeros_like(targets[0], dtype=np.int32) if targets else np.zeros((1, 1), dtype=np.int32)
    for index, target in enumerate(targets, start=1):
        labels[target] = index
    return labels


def save_pipeline_figure(
    path: Path,
    dataset: NucleiDataset,
    probabilities: np.ndarray,
    targets: list[list[np.ndarray]],
    rows: list[dict[str, float | int]],
    parameters: WatershedParameters,
) -> None:
    counts = np.array([len(item) for item in targets])
    candidates = np.where((counts >= 40) & (counts <= 100))[0]
    if not len(candidates):
        candidates = np.arange(len(counts))
    index = int(max(candidates, key=lambda item: float(rows[item]["f1"])))
    image = dataset[index][0].permute(1, 2, 0).numpy()
    instances, distance, markers = watershed_instances(probabilities[index], **parameters.__dict__)
    target_labels = target_label_map(targets[index])

    figure, axes = plt.subplots(1, 6, figsize=(18, 3.4))
    panels = [
        (image, "Microscopy image", None),
        (colorize_instances(target_labels), f"Ground truth\n{len(targets[index])} nuclei", None),
        (probabilities[index], "U-Net probability", "viridis"),
        (distance, f"Distance + markers\n{int(markers.max())} seeds", "magma"),
        (colorize_instances(instances), f"Watershed instances\n{int(instances.max())} predicted", None),
        (overlay_boundaries(image, instances), f"Result overlay\nF1={float(rows[index]['f1']):.3f}", None),
    ]
    for axis, (panel, title, color_map) in zip(axes, panels):
        axis.imshow(panel, cmap=color_map)
        if title.startswith("Distance"):
            marker_rows, marker_columns = np.nonzero(markers)
            axis.scatter(marker_columns, marker_rows, s=5, c="cyan", marker="x")
        axis.set_title(title, fontsize=10)
        axis.axis("off")
    figure.suptitle("From semantic U-Net output to nucleus instances", fontsize=15, fontweight="bold")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_examples_figure(
    path: Path,
    dataset: NucleiDataset,
    probabilities: np.ndarray,
    targets: list[list[np.ndarray]],
    rows: list[dict[str, float | int]],
    parameters: WatershedParameters,
) -> None:
    counts = np.array([len(item) for item in targets])
    selected = []
    labels = ("Low density", "Medium density", "High density")
    for quantile in (0.2, 0.5, 0.8):
        desired = int(np.quantile(counts, quantile))
        candidates = np.argsort(np.abs(counts - desired))[:12]
        selected.append(int(max(candidates, key=lambda item: float(rows[item]["f1"]))))

    figure, axes = plt.subplots(3, 4, figsize=(12, 9))
    for row_index, (index, density_label) in enumerate(zip(selected, labels)):
        image = dataset[index][0].permute(1, 2, 0).numpy()
        instances, _, _ = watershed_instances(probabilities[index], **parameters.__dict__)
        target_labels = target_label_map(targets[index])
        panels = (
            (image, f"{density_label}: image"),
            (colorize_instances(target_labels), f"Ground truth ({len(targets[index])})"),
            (colorize_instances(instances), f"Predicted instances ({int(instances.max())})"),
            (overlay_boundaries(image, instances), f"Overlay — F1 {float(rows[index]['f1']):.3f}"),
        )
        for axis, (panel, title) in zip(axes[row_index], panels):
            axis.imshow(panel)
            axis.set_title(title, fontsize=10)
            axis.axis("off")
    figure.suptitle("U-Net + watershed across nucleus densities", fontsize=15, fontweight="bold")
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def save_density_figure(path: Path, rows: list[dict[str, float | int]]) -> dict[str, object]:
    counts = np.array([int(row["target_instances"]) for row in rows])
    boundaries = np.quantile(counts, (1 / 3, 2 / 3))
    median_count = float(np.median(counts))
    groups_3way = {
        "Low": counts <= boundaries[0],
        "Medium": (counts > boundaries[0]) & (counts <= boundaries[1]),
        "High": counts > boundaries[1],
    }
    groups_2way = {
        "Low-Density": counts <= median_count,
        "High-Density": counts > median_count,
    }

    def summarize(groups: dict[str, np.ndarray]) -> dict[str, dict[str, float | int]]:
        summaries = {}
        for name, selection in groups.items():
            group_rows = [row for row, keep in zip(rows, selection) if keep]
            summary = aggregate(group_rows)
            summaries[name] = {
                "images": len(group_rows),
                "f1": float(summary["f1"]),
                "precision": float(summary["precision"]),
                "recall": float(summary["recall"]),
                "fnr": float(summary["global_fnr"]),
                "mean_fg_dice": float(summary["mean_fg_dice"]),
                "mean_fg_iou": float(summary["mean_fg_iou"]),
                "mean_merge_errors": float(summary["mean_merge_errors"]),
                "mean_split_errors": float(summary["mean_split_errors"]),
                "median_time_ms": float(summary["median_time_ms"]),
            }
        return summaries

    summaries_3way = summarize(groups_3way)
    summaries_2way = summarize(groups_2way)

    figure, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    names = list(summaries_3way)
    x = np.arange(len(names))
    width = 0.2
    for offset, metric, label in zip(
        (-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width),
        ("precision", "recall", "f1", "fnr"),
        ("Precision", "Recall", "F1", "FNR (missed)"),
    ):
        values = [float(summaries_3way[name][metric]) for name in names]
        bars = axes[0].bar(x + offset, values, width, label=label)
        axes[0].bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    axes[0].set_xticks(x, [f"{name}\n(n={summaries_3way[name]['images']})" for name in names])
    axes[0].set_ylim(0, 1.1)
    axes[0].set_ylabel("Instance metric at IoU ≥ 0.50")
    axes[0].set_title("U-Net + watershed by density tertile")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    names = list(summaries_2way)
    x = np.arange(len(names))
    metrics = ("mean_fg_dice", "f1", "fnr")
    labels = ("FG Dice", "Instance F1", "FNR (missed)")
    width = 0.25
    for offset, metric, label in zip((-width, 0, width), metrics, labels):
        values = [float(summaries_2way[name][metric]) for name in names]
        bars = axes[1].bar(x + offset, values, width, label=label)
        axes[1].bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    axes[1].set_xticks(
        x,
        [
            f"{name}\n(n={summaries_2way[name]['images']}, "
            f"merges={float(summaries_2way[name]['mean_merge_errors']):.2f}/img)"
            for name in names
        ],
    )
    axes[1].set_ylim(0, 1.1)
    axes[1].set_ylabel("Score / error rate")
    axes[1].set_title(f"Median density split ({median_count:.0f} nuclei/image)")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return {
        "tertiles_3way": summaries_3way,
        "median_2way": summaries_2way,
        "median_nuclei_threshold": median_count,
    }


def evaluate_connected_components(
    probabilities: np.ndarray, targets: list[list[np.ndarray]], threshold: float, min_size: int
) -> list[dict[str, float | int]]:
    rows = []
    for probability, target_instances in zip(probabilities, targets):
        instances = connected_component_instances(probability, threshold=threshold, min_size=min_size)
        target_shape = target_instances[0].shape if target_instances else probability.shape
        instances = _resize_labels(instances, target_shape)
        predicted = _instance_stack(instances)
        target = _target_stack(target_instances, target_shape)
        rows.append(
            evaluate_single_image(
                predicted,
                instances > 0,
                target,
                target.any(axis=0) if len(target) else np.zeros(target_shape, dtype=bool),
            )
        )
    return rows


def save_comparison_figure(
    path: Path,
    baseline: dict[str, float | int],
    watershed: dict[str, float | int],
) -> None:
    metrics = ("precision", "recall", "f1")
    labels = ("Precision", "Recall", "F1")
    x = np.arange(len(metrics))
    width = 0.34
    figure, axis = plt.subplots(figsize=(7.5, 4.5))
    baseline_bars = axis.bar(
        x - width / 2, [float(baseline[key]) for key in metrics], width, label="Connected components"
    )
    watershed_bars = axis.bar(
        x + width / 2, [float(watershed[key]) for key in metrics], width, label="Marker-controlled watershed"
    )
    axis.bar_label(baseline_bars, fmt="%.3f", padding=3, fontsize=9)
    axis.bar_label(watershed_bars, fmt="%.3f", padding=3, fontsize=9)
    axis.set_xticks(x, labels)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Instance metric at IoU ≥ 0.50")
    axis.set_title("Effect of watershed instance separation")
    axis.legend(loc="lower left")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    results_dir = args.results_dir or args.output_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    checkpoint_path = args.output_dir / "best.pt"
    model, checkpoint = load_model(checkpoint_path, device)
    split = json.loads((args.output_dir / "split.json").read_text(encoding="utf-8"))
    if args.eval_split not in split:
        raise ValueError(f"Split {args.eval_split!r} is not present in {args.output_dir / 'split.json'}")
    image_size = int(checkpoint["image_size"])
    dataset = NucleiDataset(
        args.data_dir, split[args.eval_split], image_size=image_size, augment=False
    )

    cache_path = results_dir / "validation_probabilities.npz"
    if cache_path.exists() and not args.refresh_cache:
        probabilities = np.load(cache_path)["probabilities"]
        metrics_path = results_dir / "watershed_metrics.json"
        previous = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        inference_seconds = float(previous.get("unet_inference_seconds", 0.0))
        if inference_seconds <= 0.0:
            probabilities, inference_seconds = infer_probabilities(
                model, dataset, args.batch_size, device
            )
            np.savez_compressed(cache_path, probabilities=probabilities.astype(np.float16))
    else:
        probabilities, inference_seconds = infer_probabilities(model, dataset, args.batch_size, device)
        np.savez_compressed(cache_path, probabilities=probabilities.astype(np.float16))
    if len(probabilities) != len(dataset):
        raise ValueError(
            f"Cached probabilities contain {len(probabilities)} images, expected {len(dataset)}; "
            "run again with --refresh-cache"
        )

    targets = [
        load_target_instances(args.data_dir / image_id)
        for image_id in tqdm(dataset.image_ids, desc="Ground truth instances")
    ]
    visual_targets = [
        load_target_instances(args.data_dir / image_id, image_size) for image_id in dataset.image_ids
    ]
    if args.tune:
        parameters, tuning = tune_parameters(probabilities, targets)
        with (results_dir / "watershed_tuning.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(tuning[0]))
            writer.writeheader()
            writer.writerows(tuning)
        parameter_path = args.parameters_file or args.output_dir / "watershed_parameters.json"
        parameter_path.write_text(json.dumps(parameters.__dict__, indent=2), encoding="utf-8")
    else:
        parameter_path = args.parameters_file or args.output_dir / "watershed_parameters.json"
        if parameter_path.exists():
            parameters = WatershedParameters(
                **json.loads(parameter_path.read_text(encoding="utf-8"))
            )
        else:
            parameters = WatershedParameters()

    rows, watershed_seconds = evaluate_parameters(probabilities, targets, parameters)
    inference_ms_per_image = 1000.0 * inference_seconds / len(dataset)
    counts = np.array([len(item) for item in targets])
    q33, q67 = np.quantile(counts, (1 / 3, 2 / 3))
    median_count = float(np.median(counts))
    for image_id, row in zip(dataset.image_ids, rows):
        row["image_id"] = image_id
        count = int(row["target_instances"])
        row["density_group_2way"] = "Low-Density" if count <= median_count else "High-Density"
        row["density_group_3way"] = "Low" if count <= q33 else "Medium" if count <= q67 else "High"
        row["preprocess_ms"] = 0.0
        row["inference_ms"] = inference_ms_per_image
        row["time_ms"] = inference_ms_per_image + float(row["postprocess_ms"])
    summary = aggregate(rows)
    baseline_rows = evaluate_connected_components(
        probabilities, targets, threshold=parameters.threshold, min_size=parameters.min_size
    )
    baseline_summary = aggregate(baseline_rows)
    summary["connected_component_baseline"] = baseline_summary
    summary["watershed_f1_change"] = float(summary["f1"]) - float(baseline_summary["f1"])
    summary.update(
        {
            "validation_images": len(dataset),
            "evaluation_split": args.eval_split,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "parameters": parameters.__dict__,
            "unet_inference_seconds": inference_seconds,
            "unet_inference_ms_per_image": inference_ms_per_image,
            "watershed_seconds": watershed_seconds,
            "watershed_ms_per_image": 1000 * watershed_seconds / len(dataset),
        }
    )

    with (results_dir / "watershed_per_image.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    density = save_density_figure(results_dir / "watershed_density_metrics.png", rows)
    save_comparison_figure(
        results_dir / "watershed_comparison.png", baseline_summary, summary
    )
    summary["density_groups"] = density["tertiles_3way"]
    summary["density_groups_2way"] = density["median_2way"]
    summary["median_nuclei_threshold"] = density["median_nuclei_threshold"]
    (results_dir / "watershed_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    save_pipeline_figure(
        results_dir / "watershed_pipeline.png",
        dataset,
        probabilities,
        visual_targets,
        rows,
        parameters,
    )
    save_examples_figure(
        results_dir / "watershed_examples.png",
        dataset,
        probabilities,
        visual_targets,
        rows,
        parameters,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
