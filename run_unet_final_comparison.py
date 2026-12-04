"""Evaluate the frozen selected U-Net and existing YOLO checkpoints after development."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from src.experiments import file_digest, split_digest, validate_split
from src.report_results import summarize_experiment

SEEDS = (42, 43, 44)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected-manifest", type=Path, default=Path("results/unet_postprocessing/selected_model.json"))
    parser.add_argument("--yolo-dir", type=Path, default=Path("outputs/three_seed/yolo"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/stage1_test"))
    parser.add_argument("--split-file", type=Path, default=Path("experiments/external_test_split.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/unet_final_comparison"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/unet_final_comparison"))
    parser.add_argument("--device", default="1")
    parser.add_argument("--evaluate-official-test", action="store_true", help="Evaluate only after inspecting the frozen validation selection")
    args = parser.parse_args()
    selected = json.loads(args.selected_manifest.read_text())
    source = Path(selected["directory"])
    split = json.loads(args.split_file.read_text())
    validate_split(split, require_test=True)
    freeze = {"selection_manifest_sha256": file_digest(args.selected_manifest),
              "evaluation_manifest_sha256": file_digest(args.split_file), "split_sha256": split_digest(split),
              "configuration": selected["configuration"], "seeds": list(SEEDS),
              "test_history": "Official test previously evaluated for the baseline; improvements selected on validation only.",
              "unet": {}, "yolo": {}}
    for seed in SEEDS:
        checkpoint = source / f"seed_{seed}/best.pt"
        digest = file_digest(checkpoint)
        if digest != selected["checkpoints"][str(seed)]["sha256"]:
            raise ValueError("Selected checkpoint changed after model selection")
        parameters = json.loads((source / f"seed_{seed}/watershed_parameters.json").read_text())
        if parameters != selected["checkpoints"][str(seed)]["watershed_parameters"]:
            raise ValueError("Selected parameters changed after model selection")
        freeze["unet"][str(seed)] = {"checkpoint_sha256": digest, "parameters": parameters}
        freeze["yolo"][str(seed)] = file_digest(args.yolo_dir / f"seed_{seed}/train_run/weights/best.pt")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    freeze_path = args.output_dir / "frozen_selection.json"
    if freeze_path.exists() and json.loads(freeze_path.read_text()) != freeze:
        raise ValueError("Final comparison directory belongs to a different frozen selection")
    freeze_path.write_text(json.dumps(freeze, indent=2))
    if not args.evaluate_official_test:
        print(f"Selection frozen at {freeze_path}. Official test was not evaluated.", flush=True)
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")

    def run(command, log):
        with log.open("w") as stream:
            subprocess.run([sys.executable, *map(str, command)], check=True,
                           stdout=stream, stderr=subprocess.STDOUT, env=env)

    for seed in SEEDS:
        unet = args.output_dir / "unet" / f"seed_{seed}"
        unet.mkdir(parents=True, exist_ok=True)
        for filename in ("best.pt", "split.json", "run_metadata.json", "watershed_parameters.json", "history.csv"):
            shutil.copyfile(source / f"seed_{seed}" / filename, unet / filename)
        run(["evaluate_unet.py", "--output-dir", unet.resolve(), "--results-dir", (unet / "external_test").resolve(),
             "--data-dir", args.data_dir.resolve(), "--split-file", args.split_file.resolve(),
             "--eval-split", "external_test", "--device", "cuda", "--refresh-cache"], unet / "evaluation.log")
        yolo = args.output_dir / "yolo" / f"seed_{seed}"
        (yolo / "train_run/weights").mkdir(parents=True, exist_ok=True)
        for filename in ("run_metadata.json", "split.json", "train_run/weights/best.pt", "train_run/results.csv"):
            shutil.copyfile(args.yolo_dir / f"seed_{seed}" / filename, yolo / filename)
        destination = yolo / "external_test"
        destination.mkdir(exist_ok=True)
        (destination / "split.json").write_text(json.dumps(split, indent=2))
        run(["evaluate_yoloseg.py", "--weights", (yolo / "train_run/weights/best.pt").resolve(),
             "--output-dir", destination.resolve(), "--data-dir", args.data_dir.resolve(),
             "--eval-split", "external_test", "--device", "0", "--unet-metrics",
             (unet / "external_test/watershed_metrics.json").resolve()], yolo / "evaluation.log")
        print(f"Final frozen U-Net/YOLO evaluation complete for seed {seed}", flush=True)
    labels = None
    if selected["configuration"].get("architecture") == "mobilenet_unet":
        labels = {"connected_components": "MobileNetV3-U-Net + CC",
                  "watershed": "MobileNetV3-U-Net + watershed", "yolo": "YOLOv8n-Seg"}
    summarize_experiment(args.output_dir, args.results_dir, list(SEEDS), split, "external_test", method_labels=labels)
    summary_path = args.results_dir / "seed_summary.json"
    summary = json.loads(summary_path.read_text())
    summary["test_exposure_history"] = freeze["test_history"]
    summary_path.write_text(json.dumps(summary, indent=2))
    table_path = args.results_dir / "main_results.txt"
    table_path.write_text("TEST HISTORY: " + freeze["test_history"] + "\n\n" + table_path.read_text())
    shutil.copyfile(freeze_path, args.results_dir / "frozen_selection.json")
    shutil.copyfile(args.selected_manifest, args.results_dir / "selected_model.json")
    shutil.copyfile("experiments/external_test_source.json", args.results_dir / "external_test_source.json")
    shutil.copyfile("results/three_seed/report_data_table.csv", args.results_dir / "report_data_table.csv")


if __name__ == "__main__":
    main()
