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

from .data import NucleiDataset
from .predict import load_model
from .watershed import (
    connected_component_instances,
    instance_iou_matrix,
    match_instances,
    mean_average_precision,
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
    parser.add_argument("--data-dir", type=Path, default=Path("data/stage1_train"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--tune", action="store_true", help="Tune watershed parameters on validation")
    return parser.parse_args()


def load_target_instances(sample_dir: Path, image_size: int) -> list[np.ndarray]:
    size = (image_size, image_size)
    targets = []
    for path in sorted((sample_dir / "masks").glob("*.png")):
        mask = Image.open(path).convert("L").resize(size, resample=Image.Resampling.NEAREST)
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
    started = time.perf_counter()
    for images, _ in tqdm(loader, desc="U-Net inference"):
        logits = model(images.to(device))
        probabilities.append(torch.sigmoid(logits).cpu().numpy()[:, 0])
    elapsed = time.perf_counter() - started
    return np.concatenate(probabilities), elapsed


def evaluate_parameters(
    probabilities: np.ndarray,
    targets: list[list[np.ndarray]],
    parameters: WatershedParameters,
) -> tuple[list[dict[str, float | int]], float]:
    rows = []
    started = time.perf_counter()
    for probability, target_instances in zip(probabilities, targets):
        instances, _, _ = watershed_instances(
            probability,
            threshold=parameters.threshold,
            min_distance=parameters.min_distance,
            min_size=parameters.min_size,
            peak_threshold=parameters.peak_threshold,
        )
        iou = instance_iou_matrix(instances, target_instances)
        match = match_instances(iou, threshold=0.5)
        match["map"] = mean_average_precision(iou)
        match["predicted_instances"] = int(instances.max())
        match["target_instances"] = len(target_instances)
        rows.append(match)
    return rows, time.perf_counter() - started


def aggregate(rows: list[dict[str, float | int]]) -> dict[str, float | int]:
    tp = sum(int(row["tp"]) for row in rows)
    fp = sum(int(row["fp"]) for row in rows)
    fn = sum(int(row["fn"]) for row in rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_image_f1": float(np.mean([float(row["f1"]) for row in rows])),
        "mean_average_precision": float(np.mean([float(row["map"]) for row in rows])),
        "predicted_instances": sum(int(row["predicted_instances"]) for row in rows),
        "target_instances": sum(int(row["target_instances"]) for row in rows),
    }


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


def save_density_figure(path: Path, rows: list[dict[str, float | int]]) -> dict[str, dict[str, float]]:
    counts = np.array([int(row["target_instances"]) for row in rows])
    boundaries = np.quantile(counts, (1 / 3, 2 / 3))
    groups = {
        "Low": counts <= boundaries[0],
        "Medium": (counts > boundaries[0]) & (counts <= boundaries[1]),
        "High": counts > boundaries[1],
    }
    summaries = {}
    for name, selection in groups.items():
        group_rows = [row for row, keep in zip(rows, selection) if keep]
        summary = aggregate(group_rows)
        summaries[name] = {
            "images": len(group_rows),
            "f1": float(summary["f1"]),
            "precision": float(summary["precision"]),
            "recall": float(summary["recall"]),
        }

    names = list(summaries)
    x = np.arange(len(names))
    width = 0.25
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for offset, metric in zip((-width, 0, width), ("precision", "recall", "f1")):
        values = [summaries[name][metric] for name in names]
        bars = axis.bar(x + offset, values, width, label=metric.capitalize())
        axis.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    axis.set_xticks(x, [f"{name}\n(n={summaries[name]['images']})" for name in names])
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Instance metric at IoU ≥ 0.50")
    axis.set_title("Watershed instance performance by nucleus density")
    axis.legend(loc="lower left")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return summaries


def evaluate_connected_components(
    probabilities: np.ndarray, targets: list[list[np.ndarray]], threshold: float, min_size: int
) -> list[dict[str, float | int]]:
    rows = []
    for probability, target_instances in zip(probabilities, targets):
        instances = connected_component_instances(probability, threshold=threshold, min_size=min_size)
        iou = instance_iou_matrix(instances, target_instances)
        match = match_instances(iou, threshold=0.5)
        match["map"] = mean_average_precision(iou)
        match["predicted_instances"] = int(instances.max())
        match["target_instances"] = len(target_instances)
        rows.append(match)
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
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    checkpoint_path = args.output_dir / "best.pt"
    model, checkpoint = load_model(checkpoint_path, device)
    split = json.loads((args.output_dir / "split.json").read_text(encoding="utf-8"))
    image_size = int(checkpoint["image_size"])
    dataset = NucleiDataset(args.data_dir, split["val"], image_size=image_size, augment=False)

    cache_path = args.output_dir / "validation_probabilities.npz"
    if cache_path.exists():
        probabilities = np.load(cache_path)["probabilities"]
        metrics_path = args.output_dir / "watershed_metrics.json"
        previous = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        inference_seconds = float(previous.get("unet_inference_seconds", 0.0))
    else:
        probabilities, inference_seconds = infer_probabilities(model, dataset, args.batch_size, device)
        np.savez_compressed(cache_path, probabilities=probabilities.astype(np.float16))

    targets = [
        load_target_instances(args.data_dir / image_id, image_size)
        for image_id in tqdm(dataset.image_ids, desc="Ground truth instances")
    ]
    if args.tune:
        parameters, tuning = tune_parameters(probabilities, targets)
        with (args.output_dir / "watershed_tuning.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(tuning[0]))
            writer.writeheader()
            writer.writerows(tuning)
    else:
        parameters = WatershedParameters()

    rows, watershed_seconds = evaluate_parameters(probabilities, targets, parameters)
    for image_id, row in zip(dataset.image_ids, rows):
        row["image_id"] = image_id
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
            "parameters": parameters.__dict__,
            "unet_inference_seconds": inference_seconds,
            "watershed_seconds": watershed_seconds,
            "watershed_ms_per_image": 1000 * watershed_seconds / len(dataset),
        }
    )

    with (args.output_dir / "watershed_per_image.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    density = save_density_figure(args.output_dir / "watershed_density_metrics.png", rows)
    save_comparison_figure(
        args.output_dir / "watershed_comparison.png", baseline_summary, summary
    )
    summary["density_groups"] = density
    (args.output_dir / "watershed_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    save_pipeline_figure(
        args.output_dir / "watershed_pipeline.png", dataset, probabilities, targets, rows, parameters
    )
    save_examples_figure(
        args.output_dir / "watershed_examples.png", dataset, probabilities, targets, rows, parameters
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
