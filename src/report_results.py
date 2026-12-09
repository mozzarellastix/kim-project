"""Validate per-seed evidence and aggregate test metrics across training runs."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import statistics

from .experiments import file_digest, split_digest


METRICS = {
    "mean_fg_dice": "Foreground Dice", "mean_fg_iou": "Foreground IoU",
    "precision": "Instance precision", "recall": "Instance recall", "f1": "Instance F1",
    "global_fnr": "False negative rate", "mean_average_precision": "DSB mAP",
    "mean_merge_errors": "Merge errors/image", "mean_split_errors": "Split errors/image",
    "median_time_ms": "Median ms/image", "fps_from_median": "FPS from median",
}
METHODS = {"connected_components": "U-Net + connected components",
           "watershed": "U-Net + watershed", "yolo": "YOLOv8n-Seg"}


def seed_statistics(values):
    values = list(values)
    if len(values) < 3 or not all(math.isfinite(v) for v in values):
        raise ValueError("Need at least three finite independent-seed values")
    return {"mean": statistics.mean(values), "std": statistics.stdev(values), "values": values}


def summarize_experiment(output_dir: Path, results_dir: Path, seeds: list[int], split: dict, evaluation_split="test", method_labels=None, test_context=None):
    labels = dict(METHODS)
    if method_labels:
        labels.update(method_labels)
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError("Need at least three distinct seeds")
    evidence = {method: [] for method in METHODS}
    provenance = []
    checkpoint_hashes = {"unet": set(), "yolo": set()}
    for seed in seeds:
        for model, relative, csv_name in (
            ("unet", f"{evaluation_split}/watershed_metrics.json", "watershed_per_image.csv"),
            ("yolo", f"{evaluation_split}/yoloseg_metrics.json", "yoloseg_per_image.csv"),
        ):
            directory = output_dir / model / f"seed_{seed}"
            metadata = json.loads((directory / "run_metadata.json").read_text())
            metrics_path = directory / relative
            metrics = json.loads(metrics_path.read_text())
            for record in (metadata, metrics):
                if record.get("training_seed") != seed or record.get("split_sha256") != split_digest(split):
                    raise ValueError(f"Seed/split provenance mismatch: {metrics_path}")
            if not metadata.get("training_complete") or metrics.get("evaluation_split") != evaluation_split:
                raise ValueError(f"Incomplete training or non-test metrics: {metrics_path}")
            if metrics.get("timing_protocol") != "batch1_image_io_preprocess_inference_postprocess_v1":
                raise ValueError(f"Incompatible timing protocol: {metrics_path}")
            checkpoint = directory / ("best.pt" if model == "unet" else "train_run/weights/best.pt")
            checkpoint_hash = file_digest(checkpoint)
            if checkpoint_hash != metrics.get("checkpoint_sha256") or checkpoint_hash in checkpoint_hashes[model]:
                raise ValueError(f"Checkpoint reused or changed after evaluation: {checkpoint}")
            checkpoint_hashes[model].add(checkpoint_hash)
            rows = list(csv.DictReader((metrics_path.parent / csv_name).open()))
            if [row["image_id"] for row in rows] != split[evaluation_split] or metrics["images"] != len(split[evaluation_split]):
                raise ValueError(f"Test image IDs differ: {metrics_path}")
            provenance.append({"method": model, "seed": seed, "checkpoint_sha256": checkpoint_hash,
                               "metrics_sha256": file_digest(metrics_path), "run_metadata": metadata})
            if model == "unet":
                evidence["watershed"].append(metrics)
                evidence["connected_components"].append(metrics["connected_component_baseline"])
            else:
                evidence["yolo"].append(metrics)
    gpus = {record["timing_gpu"] for method in ("watershed", "yolo") for record in evidence[method]}
    if len(gpus) != 1:
        raise ValueError("Timing runs must use the same hardware")
    results = {}
    for method, records in evidence.items():
        stats = {key: seed_statistics(float(record[key]) for record in records) for key in METRICS}
        for grouping in ("density_groups", "density_groups_2way"):
            for group in records[0][grouping]:
                for metric in ("f1", "precision", "recall", "fnr", "mean_fg_dice", "mean_merge_errors"):
                    stats[f"{grouping}.{group}.{metric}"] = seed_statistics(
                        float(record[grouping][group][metric]) for record in records)
        if method != "connected_components":
            train_model = "unet" if method == "watershed" else "yolo"
            stats["training_seconds"] = seed_statistics(
                row["run_metadata"]["training_seconds"] for row in provenance if row["method"] == train_model)
        results[method] = stats
    paired = {}
    for key in ("f1", "global_fnr", "mean_fg_dice", "median_time_ms"):
        paired[f"yolo_minus_watershed.{key}"] = seed_statistics(
            float(y[key]) - float(u[key]) for y, u in zip(evidence["yolo"], evidence["watershed"]))
    for key in ("f1", "mean_average_precision", "mean_merge_errors", "mean_split_errors"):
        paired[f"watershed_minus_components.{key}"] = seed_statistics(
            float(w[key]) - float(c[key]) for w, c in zip(evidence["watershed"], evidence["connected_components"]))
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = {"seeds": seeds, "n_seeds": len(seeds), "std_ddof": 1, "split_sha256": split_digest(split),
               "test_images": len(split[evaluation_split]), "timing_gpu": next(iter(gpus)),
               "evaluation_split": evaluation_split,
               "test_exposure": ("Official stage-one test images; excluded from recorded project training and selection."
                                 if evaluation_split == "external_test" else
                                 "All internal test images appeared in earlier U-Net validation; not an untouched holdout."),
               "methods": results, "paired_differences": paired}
    summary["method_labels"] = labels
    if test_context:
        summary["dataset_context"] = test_context
        summary["test_exposure"] = test_context["history"]
    summary["parameter_counts"] = {
        method: [record.get("parameter_count", evidence["watershed"][i].get("parameter_count"))
                 for i, record in enumerate(records)] for method, records in evidence.items()
    }
    (results_dir / "seed_summary.json").write_text(json.dumps(summary, indent=2))
    (results_dir / "run_provenance.json").write_text(json.dumps(provenance, indent=2))
    (results_dir / "split.json").write_text(json.dumps(split, indent=2))
    with (results_dir / "seed_summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "metric", "n_seeds", "mean", "sample_std", *[f"seed_{s}" for s in seeds]])
        for method, metrics in results.items():
            for metric, stat in metrics.items():
                writer.writerow([method, metric, len(seeds), stat["mean"], stat["std"], *stat["values"]])
    column_width = max(29, max(len(name) for name in labels.values()) + 2)
    lines = [f"TEST RESULTS: mean +/- sample standard deviation over {len(seeds)} seeds {seeds}",
             f"Fixed split: {len(split['train'])} train / {len(split['val'])} val / {len(split[evaluation_split])} {evaluation_split} images",
             summary["test_exposure"],
             f"Timing: batch=1, image loading through postprocessing; hardware: {next(iter(gpus))}", "",
             f"{'Metric':<25}" + "".join(f"{name:>{column_width}}" for name in labels.values())]
    for key, label in METRICS.items():
        lines.append(f"{label:<25}" + "".join(
            f"{results[method][key]['mean']:.4f} +/- {results[method][key]['std']:.4f}".rjust(column_width) for method in METHODS))
    lines += ["", "Std uses n-1 denominator across independent training seeds, not across images.",
              "Full density, training-time, and paired-difference results: seed_summary.csv and seed_summary.json."]
    (results_dir / "main_results.txt").write_text("\n".join(lines) + "\n")
    with (results_dir / "main_table.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Method", *METRICS.values()])
        for method, name in labels.items():
            writer.writerow([name, *[f"{results[method][key]['mean']:.4f} ± {results[method][key]['std']:.4f}"
                                     for key in METRICS]])
    save_seed_figures(results_dir, results, len(seeds), method_labels=method_labels)
    print("\n".join(lines), flush=True)


def save_seed_figures(directory, results, count, method_labels=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    labels = ["U-Net + CC", "U-Net + watershed", "YOLOv8n-Seg"]
    if method_labels:
        labels = [method_labels.get(method, METHODS[method]).replace(" + ", "\n+ ") for method in METHODS]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for axis, metric, label in zip(axes, ("mean_fg_dice", "f1", "median_time_ms"),
                                   ("Foreground Dice", "Instance F1 at IoU 0.50", "Median end-to-end ms/image")):
        values = [results[m][metric] for m in METHODS]
        axis.bar(labels, [v["mean"] for v in values], yerr=[v["std"] for v in values], capsize=5)
        axis.tick_params(axis="x", labelrotation=20)
        axis.set_ylabel(label)
        axis.set_ylim(bottom=0)
        if metric != "median_time_ms":
            axis.set_ylim(0, 1)
    fig.suptitle(f"Fixed-test results: mean +/- sample std across {count} training seeds")
    fig.tight_layout()
    fig.savefig(directory / "main_results.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for axis, metric, label in zip(axes, ("f1", "fnr", "mean_merge_errors"),
                                   ("Instance F1", "False negative rate", "Merge errors/image")):
        for offset, method in zip((-0.25, 0, 0.25), METHODS):
            values = [results[method][f"density_groups.{g}.{metric}"] for g in ("Low", "Medium", "High")]
            axis.bar(np.arange(3) + offset, [v["mean"] for v in values], width=0.25,
                     yerr=[v["std"] for v in values], capsize=3, label=(method_labels or METHODS)[method])
        axis.set_xticks(range(3), ["Low", "Medium", "High"])
        axis.set_xlabel("Nuclei-count tertile (nuclei/image)")
        axis.set_ylabel(label)
        axis.set_ylim(bottom=0)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=3, fontsize=10)
    fig.suptitle(f"Crowding analysis: mean +/- sample std across {count} training seeds")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(directory / "density_results.png", dpi=180)
    plt.close(fig)


def summarize_dataset(data_dir: Path, split: dict, destination: Path, partitions=("train", "val", "test")):
    """Record native-resolution counts and foreground pixel balance per partition."""
    import numpy as np
    from PIL import Image

    destination.mkdir(parents=True, exist_ok=True)
    summaries = []
    for partition in partitions:
        masks_count = foreground_pixels = pixels = nonempty_masks = 0
        for image_id in split[partition]:
            directory = data_dir / image_id
            with Image.open(directory / "images" / f"{image_id}.png") as image:
                width, height = image.size
            foreground = np.zeros((height, width), dtype=bool)
            for mask_path in (directory / "masks").glob("*.png"):
                with Image.open(mask_path) as mask:
                    binary = np.asarray(mask.convert("L")) > 0
                foreground |= binary
                nonempty_masks += bool(binary.any())
                masks_count += 1
            foreground_pixels += int(foreground.sum())
            pixels += height * width
        summaries.append({"split": partition, "images": len(split[partition]),
                          "mask_files": masks_count, "nonempty_instances": nonempty_masks,
                          "foreground_pixels": foreground_pixels, "total_pixels": pixels,
                          "foreground_pixel_fraction": foreground_pixels / pixels})
    with (destination / "data_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    (destination / "data_summary.json").write_text(json.dumps(summaries, indent=2))
    return summaries
