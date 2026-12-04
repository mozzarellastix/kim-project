"""Run a bounded, sequential, three-seed U-Net improvement study on validation."""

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
from src.unet.evaluate_watershed import WatershedParameters, scale_parameters

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
METRICS = ("mean_fg_dice", "mean_fg_iou", "f1", "precision", "recall", "global_fnr",
           "mean_average_precision", "mean_merge_errors", "mean_split_errors")
TRIALS = (("resolution256", "image_size", 256), ("capacity20", "base_channels", 20),
          ("rotations", "augmentation", "dihedral"), ("decay001", "weight_decay", 0.001),
          ("resolution512", "image_size", 512), ("epochs40", "epochs", 40))


def configuration(directory):
    metadata = json.loads((directory / "seed_42/run_metadata.json").read_text())
    args = metadata["config"]
    defaults = {"weight_decay": 0.01, "augmentation": "flips"}
    return {k: args.get(k, defaults.get(k)) for k in
            ("epochs", "image_size", "base_channels", "batch_size", "learning_rate", "weight_decay", "augmentation")}


def evidence(directory, split):
    rows = []
    for seed in SEEDS:
        folder = directory / f"seed_{seed}"
        metadata = json.loads((folder / "run_metadata.json").read_text())
        result = json.loads((folder / "val/watershed_metrics.json").read_text())
        if (not metadata["training_complete"] or result["training_seed"] != seed
                or metadata["split_sha256"] != split_digest(split)
                or result["split_sha256"] != split_digest(split) or result["evaluation_split"] != "val"
                or result["checkpoint_sha256"] != file_digest(folder / "best.pt")):
            raise ValueError(f"Invalid validation provenance: {folder}")
        with (folder / "val/watershed_per_image.csv").open() as stream:
            image_rows = list(csv.DictReader(stream))
        if [row["image_id"] for row in image_rows] != split["val"]:
            raise ValueError(f"Validation IDs differ: {folder}")
        if WatershedParameters(**result["parameters"]) != WatershedParameters(
                **json.loads((folder / "watershed_parameters.json").read_text())):
            raise ValueError(f"Saved postprocessing parameters differ from evaluation: {folder}")
        rows.append(result)
    return rows


def summarize_rows(rows):
    return {metric: seed_statistics(float(row[metric]) for row in rows) for metric in METRICS}


def accept_candidate(old_rows, new_rows):
    if len(old_rows) != 3 or len(new_rows) != 3:
        raise ValueError("Candidate selection requires three complete paired seeds")
    changes = [float(new["f1"]) - float(old["f1"]) for old, new in zip(old_rows, new_rows)]
    dice_change = sum(float(new["mean_fg_dice"]) - float(old["mean_fg_dice"])
                      for old, new in zip(old_rows, new_rows)) / len(changes)
    return (sum(changes) / len(changes) >= 0.005
            and sum(change > 0 for change in changes) >= 2 and dice_change >= -0.01)


def write_report(results_dir, records, selected, config):
    results_dir.mkdir(parents=True, exist_ok=True)
    document = {"evaluation_split": "val", "test_evaluated": False, "seeds": list(SEEDS),
                "selection_rule": "Mean F1 gain >=0.005; >=2/3 seeds improve; mean Dice drop <=0.01",
                "selected_directory": str(selected), "selected_config": config, "trials": records}
    (results_dir / "study.json").write_text(json.dumps(document, indent=2))
    with (results_dir / "leaderboard.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["trial", "changed_factor", "accepted", "metric", "mean", "sample_std", "seed_42", "seed_43", "seed_44"])
        for record in records:
            for metric, statistic in record.get("metrics", {}).items():
                writer.writerow([record["trial"], record["factor"], record["accepted"], metric,
                                 statistic["mean"], statistic["std"], *statistic["values"]])
    lines = ["U-NET SEQUENTIAL IMPROVEMENT STUDY -- VALIDATION ONLY",
             "Same 536 train / 67 validation images; seeds 42, 43, 44; sample standard deviation.",
             "No test subset is evaluated. Failed or rejected trials are retained.", "",
             f"{'Trial':<25}{'Accepted':<12}{'Foreground Dice':>24}{'Instance F1':>24}"]
    for record in records:
        if "metrics" in record:
            fields = [record["metrics"][key] for key in ("mean_fg_dice", "f1")]
            lines.append(f"{record['trial']:<25}{str(record['accepted']):<12}" + "".join(
                f"{field['mean']:.4f} +/- {field['std']:.4f}".rjust(24) for field in fields))
        else:
            lines.append(f"{record['trial']:<25}failed: {record.get('error')}")
    lines += ["", f"Selected model directory: {selected}", f"Selected training configuration: {json.dumps(config, sort_keys=True)}",
              "Selection uses the validation set; these development results are not an independent final-test estimate.",
              "Pixel-length watershed settings are rescaled with input size; minimum areas scale quadratically."]
    (results_dir / "comparison.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/stage1_train"))
    parser.add_argument("--split-file", type=Path, default=Path("experiments/shared_split.json"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/unet_step1_epochs20"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/unet_improvements"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/unet_improvements"))
    parser.add_argument("--device", default="1")
    parser.add_argument("--through", choices=[trial[0] for trial in TRIALS] + ["postprocessing"], default="postprocessing")
    args = parser.parse_args()
    split = json.loads(args.split_file.read_text())
    validate_split(split, require_test=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device, PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", MPLBACKEND="Agg")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected = args.baseline_dir
    config = configuration(selected)
    current = evidence(selected, split)
    records = [{"trial": "20epoch_baseline", "factor": "baseline", "accepted": True,
                "directory": str(selected), "config": config, "metrics": summarize_rows(current)}]

    def run(command, log):
        with log.open("w") as stream:
            subprocess.run([sys.executable, *map(str, command)], check=True,
                           stdout=stream, stderr=subprocess.STDOUT, env=env, cwd=ROOT)

    for name, factor, value in (*TRIALS, ("postprocessing", "watershed_parameters", None)):
        proposed = dict(config)
        if factor != "watershed_parameters":
            proposed[factor] = value
        directory = args.output_dir / name
        directory.mkdir(parents=True, exist_ok=True)
        protocol = {"changed_factor": factor, "baseline": str(selected), "configuration": proposed,
                    "seeds": list(SEEDS), "validation_only": True,
                    "baseline_checkpoint_sha256": [file_digest(selected / f"seed_{s}/best.pt") for s in SEEDS],
                    "postprocessing": "tune on validation" if factor == "watershed_parameters" else "fixed normalized geometry"}
        protocol_path = directory / "protocol.json"
        if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
            raise ValueError(f"Trial inputs changed: {directory}")
        protocol_path.write_text(json.dumps(protocol, indent=2))
        print(f"Starting {name}: only {factor} changes", flush=True)
        try:
            for seed in SEEDS:
                folder = directory / f"seed_{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                source = selected / f"seed_{seed}"
                metadata_path = folder / "run_metadata.json"
                if factor == "watershed_parameters":
                    for filename in ("best.pt", "split.json", "run_metadata.json", "history.csv"):
                        shutil.copyfile(source / filename, folder / filename)
                    for filename in ("validation_probabilities.npz", "inference_cache_metadata.json"):
                        destination = folder / "val" / filename
                        destination.parent.mkdir(exist_ok=True)
                        shutil.copyfile(source / "val" / filename, destination)
                elif not metadata_path.exists():
                    command = ["-m", "src.unet.train", "--data-dir", args.data_dir.resolve(),
                               "--split-file", args.split_file.resolve(), "--output-dir", folder.resolve(),
                               "--epochs", proposed["epochs"], "--image-size", proposed["image_size"],
                               "--base-channels", proposed["base_channels"], "--batch-size", proposed["batch_size"],
                               "--learning-rate", proposed["learning_rate"], "--weight-decay", proposed["weight_decay"],
                               "--augmentation", proposed["augmentation"], "--cache-data", "--seed", seed, "--device", "cuda"]
                    run(command, folder / "training.log")
                metadata = json.loads(metadata_path.read_text())
                if not metadata["training_complete"] or metadata["training_seed"] != seed:
                    raise ValueError(f"Incomplete or incorrect run: {folder}")
                if factor != "watershed_parameters":
                    for key, expected in proposed.items():
                        if metadata["config"][key] != expected:
                            raise ValueError(f"Training configuration mismatch: {folder}: {key}")
                    previous = WatershedParameters(**json.loads((source / "watershed_parameters.json").read_text()))
                    parameters = scale_parameters(previous, proposed["image_size"] / config["image_size"])
                    (folder / "watershed_parameters.json").write_text(json.dumps(parameters.__dict__, indent=2))
                evaluation = folder / "val/watershed_metrics.json"
                if not evaluation.exists():
                    command = ["evaluate_unet.py", "--data-dir", args.data_dir.resolve(), "--output-dir", folder.resolve(),
                               "--results-dir", (folder / "val").resolve(), "--eval-split", "val", "--device", "cuda"]
                    if factor == "watershed_parameters":
                        command.append("--tune")
                    else:
                        command.append("--refresh-cache")
                    run(command, folder / "validation.log")
            candidate = evidence(directory, split)
            accepted = accept_candidate(current, candidate)
            changes = {metric: seed_statistics(float(new[metric]) - float(old[metric])
                                              for old, new in zip(current, candidate)) for metric in METRICS}
            records.append({"trial": name, "factor": factor, "accepted": accepted, "directory": str(directory),
                            "parent": str(selected), "config": proposed, "metrics": summarize_rows(candidate), "paired_changes": changes})
            if accepted:
                selected, config, current = directory, proposed, candidate
        except subprocess.CalledProcessError as error:
            records.append({"trial": name, "factor": factor, "accepted": False, "error": str(error), "directory": str(directory)})
        write_report(args.results_dir, records, selected, config)
        if name == args.through:
            break
    selected_manifest = {"configuration": config, "directory": str(selected), "seeds": list(SEEDS),
                         "validation_metrics": summarize_rows(current), "test_evaluated": False,
                         "checkpoints": {str(seed): {"path": str(selected / f"seed_{seed}/best.pt"),
                                                   "sha256": file_digest(selected / f"seed_{seed}/best.pt"),
                                                   "watershed_parameters": json.loads((selected / f"seed_{seed}/watershed_parameters.json").read_text())}
                                         for seed in SEEDS}}
    (args.results_dir / "selected_model.json").write_text(json.dumps(selected_manifest, indent=2))


if __name__ == "__main__":
    main()
