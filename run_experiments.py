"""Train/evaluate independent seeds on a fixed split and reproduce report tables."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from src.experiments import file_digest, split_digest, validate_split

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/stage1_train"))
    parser.add_argument("--split-file", type=Path, default=Path("experiments/shared_split.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/three_seed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/three_seed"))
    parser.add_argument("--evaluation-set", choices=("external", "internal"), default="external")
    parser.add_argument("--external-data-dir", type=Path, default=Path("data/stage1_test"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--device", default="1", help="Physical CUDA index or cpu")
    parser.add_argument("--phase", choices=["all", "train", "tune", "evaluate", "summarize"], default="all")
    args = parser.parse_args()
    if len(args.seeds) < 3 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use at least three distinct training seeds")
    split = json.loads(args.split_file.read_text())
    validate_split(split, require_test=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "seeds": args.seeds, "split_sha256": split_digest(split),
        "unet": {"epochs": 5, "image_size": 128, "base_channels": 8, "batch_size": 8},
        "yolo": {"epochs": 100, "imgsz": 640, "batch": 32, "weights": "yolov8n-seg.pt"},
        "test_exposure": "Test IDs were used in earlier U-Net validation; not an untouched holdout.",
        "timing_protocol": "batch1_image_io_preprocess_inference_postprocess_v1",
    }
    config_path = args.output_dir / "experiment_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Output directory belongs to a different configuration; use a new directory")
    config_path.write_text(json.dumps(config, indent=2))
    (args.output_dir / "split.json").write_text(json.dumps(split, indent=2))
    env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    if args.device != "cpu":
        env["CUDA_VISIBLE_DEVICES"] = args.device
    unet_device = "cpu" if args.device == "cpu" else "cuda"
    yolo_device = "cpu" if args.device == "cpu" else "0"

    def run(arguments, log):
        print("Running:", " ".join(map(str, arguments)), flush=True)
        with log.open("w") as stream:
            subprocess.run([sys.executable, *map(str, arguments)], check=True,
                           stdout=stream, stderr=subprocess.STDOUT, env=env, cwd=ROOT)

    evaluation_split = "external_test" if args.evaluation_set == "external" else "test"
    evaluation_data = args.external_data_dir if args.evaluation_set == "external" else args.data_dir
    evaluation_manifest_path = ROOT / "experiments/external_test_split.json" if args.evaluation_set == "external" else args.split_file
    if args.phase in ("all", "evaluate") and args.evaluation_set == "external":
        if not evaluation_data.is_dir() or not evaluation_manifest_path.exists():
            run(["prepare_external_test.py", "--data-dir", evaluation_data.resolve(),
                 "--training-data-dir", args.data_dir.resolve(), "--training-split", args.split_file.resolve()],
                args.output_dir / "prepare_external_test.log")
    evaluation_manifest = json.loads(evaluation_manifest_path.read_text()) if evaluation_manifest_path.exists() else split
    if split_digest(evaluation_manifest) != split_digest(split):
        raise ValueError("External evaluation manifest has different training partitions")
    if args.phase in ("all", "evaluate", "summarize"):
        validate_split(evaluation_manifest, require_test=True)
        evaluation_config = {"partition": evaluation_split,
                             "image_ids": evaluation_manifest[evaluation_split],
                             "training_split_sha256": split_digest(split),
                             "timing_protocol": config["timing_protocol"]}
        evaluation_config_path = args.output_dir / f"{evaluation_split}_protocol.json"
        if evaluation_config_path.exists() and json.loads(evaluation_config_path.read_text()) != evaluation_config:
            raise ValueError("The frozen evaluation protocol changed; use a separate results directory")
        evaluation_config_path.write_text(json.dumps(evaluation_config, indent=2))

    for method in ("unet", "yolo"):
        if method == "yolo" and args.phase == "tune":
            continue
        for seed in args.seeds:
            directory = args.output_dir / method / f"seed_{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            metadata_path = directory / "run_metadata.json"
            if args.phase in ("all", "train"):
                if metadata_path.exists():
                    metadata = json.loads(metadata_path.read_text())
                    if not metadata.get("training_complete"):
                        raise ValueError(f"Incomplete run at {directory}; inspect its training.log before retrying")
                    if metadata["training_seed"] != seed or metadata["split_sha256"] != split_digest(split):
                        raise ValueError(f"Run provenance mismatch: {directory}")
                    print(f"Reusing completed {method} training seed {seed}", flush=True)
                else:
                    common = ["--data-dir", args.data_dir.resolve(), "--split-file", args.split_file.resolve(),
                              "--output-dir", directory.resolve(), "--seed", seed]
                    if method == "unet":
                        command = ["-m", "src.unet.train", *common, "--epochs", 5, "--image-size", 128,
                                   "--base-channels", 8, "--batch-size", 8, "--device", unet_device]
                    else:
                        command = ["-m", "src.yoloseg.train", *common, "--epochs", 100, "--imgsz", 640,
                                   "--batch", 32, "--device", yolo_device, "--weights", ROOT / "yolov8n-seg.pt",
                                   "--yolo-dir", (directory / "dataset").resolve()]
                    run(command, directory / "training.log")
            if args.phase in ("all", "tune", "evaluate"):
                metadata = json.loads(metadata_path.read_text())
                if not metadata.get("training_complete") or metadata["training_seed"] != seed or metadata["split_sha256"] != split_digest(split):
                    raise ValueError(f"Invalid training provenance: {directory}")
                if method == "unet":
                    selection_path = directory / "val/watershed_metrics.json"
                    parameters_path = directory / "watershed_parameters.json"
                    selection = json.loads(selection_path.read_text()) if selection_path.exists() else {}
                    if (not parameters_path.exists() or selection.get("checkpoint_sha256") != file_digest(directory / "best.pt")
                            or selection.get("evaluation_split") != "val"
                            or selection.get("parameters") != json.loads(parameters_path.read_text())):
                        run(["evaluate_unet.py", "--data-dir", args.data_dir.resolve(), "--output-dir", directory,
                             "--results-dir", directory / "val", "--eval-split", "val", "--tune",
                             "--device", unet_device, "--refresh-cache"], directory / "validation.log")
                    if args.phase == "tune":
                        continue
                    run(["evaluate_unet.py", "--data-dir", evaluation_data.resolve(), "--output-dir", directory,
                         "--results-dir", directory / evaluation_split, "--eval-split", evaluation_split,
                         "--split-file", evaluation_manifest_path,
                         "--device", unet_device, "--refresh-cache"], directory / f"{evaluation_split}.log")
                else:
                    destination = directory / evaluation_split
                    destination.mkdir(exist_ok=True)
                    (destination / "split.json").write_text(json.dumps(evaluation_manifest, indent=2))
                    run(["evaluate_yoloseg.py", "--data-dir", evaluation_data.resolve(), "--weights",
                         directory / "train_run/weights/best.pt", "--output-dir", destination,
                         "--eval-split", evaluation_split, "--device", yolo_device, "--unet-metrics",
                         args.output_dir / "unet" / f"seed_{seed}" / evaluation_split / "watershed_metrics.json"],
                        directory / f"{evaluation_split}.log")
    if args.phase in ("all", "summarize"):
        from src.report_results import summarize_dataset, summarize_experiment
        summarize_experiment(args.output_dir, args.results_dir, args.seeds, evaluation_manifest, evaluation_split)
        if args.data_dir.is_dir():
            summarize_dataset(args.data_dir, split, args.results_dir)
        if args.evaluation_set == "external" and evaluation_data.is_dir():
            summarize_dataset(evaluation_data, evaluation_manifest, args.results_dir / "external_data", (evaluation_split,))
            counts_path = args.results_dir / "data_summary.json"
            internal_counts = json.loads(counts_path.read_text()) if counts_path.exists() else []
            external_counts = json.loads((args.results_dir / "external_data/data_summary.json").read_text())
            table = [row for row in internal_counts if row["split"] in ("train", "val")] + external_counts
            with (args.results_dir / "report_data_table.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)


if __name__ == "__main__":
    main()
