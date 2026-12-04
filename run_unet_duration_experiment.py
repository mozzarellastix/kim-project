"""Step 1: isolate longer U-Net training using validation only and three seeds."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from src.experiments import file_digest, split_digest, validate_split
from src.report_results import seed_statistics

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
METRICS = {"mean_fg_dice": "Foreground Dice", "mean_fg_iou": "Foreground IoU",
           "f1": "Instance F1", "precision": "Instance precision", "recall": "Instance recall",
           "global_fnr": "False negative rate", "mean_average_precision": "DSB mAP",
           "mean_merge_errors": "Merge errors/image", "mean_split_errors": "Split errors/image"}


def check_comparable(baseline, candidate):
    if baseline["split_sha256"] != candidate["split_sha256"]:
        raise ValueError("Training partitions differ")
    if baseline["training_seed"] != candidate["training_seed"]:
        raise ValueError("Training seeds differ")
    for key in ("image_size", "base_channels", "batch_size", "learning_rate", "threshold", "workers"):
        if baseline["config"][key] != candidate["config"][key]:
            raise ValueError(f"Only duration may change; {key} differs")
    if baseline["versions"] != candidate["versions"] or baseline["gpu"] != candidate["gpu"]:
        raise ValueError("Software versions or training hardware differ")
    if not baseline["training_complete"] or not candidate["training_complete"]:
        raise ValueError("Training is incomplete")


def summarize(baseline_dir, output_dir, results_dir, split, epochs):
    evidence = {"baseline": [], "longer_training": []}
    provenance = []
    validation_ids = split["val"]
    for seed in SEEDS:
        old_directory = baseline_dir / f"seed_{seed}"
        new_directory = output_dir / f"seed_{seed}"
        old_metadata = json.loads((old_directory / "run_metadata.json").read_text())
        new_metadata = json.loads((new_directory / "run_metadata.json").read_text())
        check_comparable(old_metadata, new_metadata)
        if old_metadata["config"]["epochs"] != 5 or new_metadata["config"]["epochs"] != epochs:
            raise ValueError("Unexpected training duration")
        if json.loads((old_directory / "watershed_parameters.json").read_text()) != json.loads(
                (new_directory / "watershed_parameters.json").read_text()):
            raise ValueError("Watershed parameters changed during the duration experiment")
        for name, directory in (("baseline", old_directory), ("longer_training", new_directory)):
            metrics_path = directory / "val/watershed_metrics.json"
            metrics = json.loads(metrics_path.read_text())
            if (metrics["evaluation_split"] != "val" or metrics["training_seed"] != seed
                    or metrics["split_sha256"] != split_digest(split)):
                raise ValueError("Only matching validation evaluations may enter this comparison")
            if file_digest(directory / "best.pt") != metrics["checkpoint_sha256"]:
                raise ValueError("Checkpoint changed after validation")
            with (directory / "val/watershed_per_image.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            if [row["image_id"] for row in rows] != validation_ids:
                raise ValueError("Validation image IDs differ")
            evidence[name].append(metrics)
        provenance.append({"seed": seed, "baseline_metadata": old_metadata, "candidate_metadata": new_metadata,
                           "baseline_checkpoint_sha256": file_digest(old_directory / "best.pt"),
                           "candidate_checkpoint_sha256": file_digest(new_directory / "best.pt"),
                           "fixed_watershed_parameters": json.loads((new_directory / "watershed_parameters.json").read_text())})
    stats = {name: {metric: seed_statistics(float(row[metric]) for row in rows) for metric in METRICS}
             for name, rows in evidence.items()}
    differences = {metric: seed_statistics(float(new[metric]) - float(old[metric])
                                         for old, new in zip(evidence["baseline"], evidence["longer_training"]))
                   for metric in METRICS}
    results_dir.mkdir(parents=True, exist_ok=True)
    summary = {"experiment": "U-Net step 1: training duration only", "seeds": list(SEEDS),
               "baseline_epochs": 5, "candidate_epochs": epochs, "evaluation_split": "val",
               "validation_images": len(validation_ids), "std_ddof": 1,
               "fixed_watershed": True, "metrics": stats, "paired_changes": differences,
               "test_evaluated": False}
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (results_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    with (results_dir / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "configuration", "mean", "sample_std", "seed_42", "seed_43", "seed_44"])
        for metric in METRICS:
            for name in stats:
                result = stats[name][metric]
                writer.writerow([metric, name, result["mean"], result["std"], *result["values"]])
            change = differences[metric]
            writer.writerow([metric, "paired_change", change["mean"], change["std"], *change["values"]])
    lines = ["U-NET STEP 1 -- LONGER TRAINING ONLY", f"Validation: {len(validation_ids)} images; seeds {list(SEEDS)}",
             "Mean +/- sample std across seeds. Watershed parameters held fixed per seed.",
             "Neither test subset was evaluated for this experiment.", "",
             f"{'Metric':<25}{'5 epochs':>24}{str(epochs) + ' epochs':>24}{'Paired change':>24}"]
    for metric, label in METRICS.items():
        entries = [stats["baseline"][metric], stats["longer_training"][metric], differences[metric]]
        lines.append(f"{label:<25}" + "".join(f"{e['mean']:.4f} +/- {e['std']:.4f}".rjust(24) for e in entries))
    lines += ["", "Dice/IoU here are native-resolution foreground metrics with the frozen watershed thresholds.",
              "Training curves use resized validation masks at threshold 0.5; these are different statistics.",
              "Checkpoint selection remains highest validation Dice at threshold 0.5 for both configurations.",
              "Validation guides development; these results are not an independent final-test estimate."]
    (results_dir / "comparison.txt").write_text("\n".join(lines) + "\n")
    plot_results(baseline_dir, output_dir, results_dir, stats, epochs)
    print("\n".join(lines), flush=True)


def plot_results(baseline_dir, output_dir, results_dir, stats, epochs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for axis, seed in zip(axes, SEEDS):
        for directory, label in ((baseline_dir / f"seed_{seed}", "5-epoch baseline"),
                                 (output_dir / f"seed_{seed}", f"{epochs}-epoch run")):
            with (directory / "history.csv").open() as stream:
                history = list(csv.DictReader(stream))
            axis.plot([int(row["epoch"]) for row in history], [float(row["val_dice"]) for row in history], label=label)
        axis.set_title(f"Seed {seed}")
        axis.set_xlabel("Epoch")
        axis.set_ylabel("Validation Dice at 128 x 128, threshold 0.5")
        axis.set_ylim(0, 1)
        axis.legend(fontsize=9)
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(results_dir / "training_curves.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    for axis, metric in zip(axes, ("mean_fg_dice", "f1")):
        values = [stats[name][metric] for name in ("baseline", "longer_training")]
        axis.bar(["5 epochs", f"{epochs} epochs"], [v["mean"] for v in values],
                 yerr=[v["std"] for v in values], capsize=5)
        axis.set_ylabel(METRICS[metric])
        axis.set_ylim(0, 1)
    fig.suptitle("Validation only: mean +/- sample std over 3 seeds")
    fig.tight_layout()
    fig.savefig(results_dir / "validation_comparison.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/stage1_train"))
    parser.add_argument("--split-file", type=Path, default=Path("experiments/shared_split.json"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/three_seed/unet"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/unet_step1_epochs20"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/unet_step1_epochs20"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", default="1", help="Physical CUDA index")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.epochs <= 5:
        parser.error("Step 1 increases the original 5-epoch budget")
    split = json.loads(args.split_file.read_text())
    validate_split(split, require_test=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device, PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", MPLBACKEND="Agg")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol = {"step": 1, "changed_factor": "training epochs", "baseline_epochs": 5,
                "candidate_epochs": args.epochs, "seeds": list(SEEDS), "split_sha256": split_digest(split),
                "validation_only": True, "postprocessing": "baseline parameters frozen per seed"}
    path = args.output_dir / "protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Existing output directory belongs to a different experiment")
    path.write_text(json.dumps(protocol, indent=2))
    for seed in SEEDS:
        baseline = args.baseline_dir / f"seed_{seed}"
        directory = args.output_dir / f"seed_{seed}"
        if args.summarize_only:
            continue
        directory.mkdir(parents=True, exist_ok=True)
        metadata_path = directory / "run_metadata.json"
        if not metadata_path.exists():
            print(f"Training seed {seed}: {args.epochs} epochs", flush=True)
            command = [sys.executable, "-m", "src.unet.train", "--data-dir", str(args.data_dir.resolve()),
                       "--split-file", str(args.split_file.resolve()), "--output-dir", str(directory.resolve()),
                       "--epochs", str(args.epochs), "--image-size", "128", "--base-channels", "8",
                       "--batch-size", "8", "--learning-rate", "0.001", "--seed", str(seed), "--device", "cuda"]
            with (directory / "training.log").open("w") as log:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
        check_comparable(json.loads((baseline / "run_metadata.json").read_text()), json.loads(metadata_path.read_text()))
        shutil.copyfile(baseline / "watershed_parameters.json", directory / "watershed_parameters.json")
        command = [sys.executable, "evaluate_unet.py", "--data-dir", str(args.data_dir.resolve()),
                   "--output-dir", str(directory.resolve()), "--results-dir", str((directory / "val").resolve()),
                   "--eval-split", "val", "--device", "cuda", "--refresh-cache"]
        with (directory / "validation.log").open("w") as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
        print(f"Seed {seed} completed training and validation", flush=True)
    summarize(args.baseline_dir, args.output_dir, args.results_dir, split, args.epochs)


if __name__ == "__main__":
    main()
