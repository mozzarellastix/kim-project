"""Refine instance separation one factor at a time with all model weights frozen."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from run_unet_improvements import SEEDS, METRICS, accept_candidate, evidence, summarize_rows, write_report
from src.experiments import file_digest, validate_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, default=Path("results/unet_improvements/selected_model.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/stage1_train"))
    parser.add_argument("--split-file", type=Path, default=Path("experiments/shared_split.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/unet_postprocessing"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/unet_postprocessing"))
    parser.add_argument("--device", default="1")
    parser.add_argument("--backend-only", action="store_true")
    args = parser.parse_args()
    source_manifest = json.loads(args.source_manifest.read_text())
    selected = Path(source_manifest["directory"])
    config = source_manifest["configuration"]
    split = json.loads(args.split_file.read_text())
    validate_split(split, require_test=True)
    current = evidence(selected, split)
    initial_hashes = [file_digest(selected / f"seed_{seed}/best.pt") for seed in SEEDS]
    records = [{"trial": "frozen_weights_baseline", "factor": "baseline", "accepted": True,
                "directory": str(selected), "metrics": summarize_rows(current)}]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    already_standard = all(json.loads((selected / f"seed_{seed}/watershed_parameters.json").read_text()).get("backend") == "skimage"
                           for seed in SEEDS)
    trials = [] if already_standard else [("standard_watershed", "backend")]
    if args.backend_only and already_standard:
        trials = []
    for iteration in (() if args.backend_only else (1, 2)):
        trials.extend((f"round{iteration}_{coordinate}", coordinate) for coordinate in
                      ("peak_threshold", "min_distance", "threshold", "min_size"))
    round1_accepted = False
    for name, factor in trials:
        if name.startswith("round2") and not round1_accepted:
            break
        directory = args.output_dir / name
        directory.mkdir(parents=True, exist_ok=True)
        protocol = {"changed_factor": factor, "baseline": str(selected), "weights_frozen": initial_hashes,
                    "validation_only": True, "seeds": list(SEEDS)}
        protocol_path = directory / "protocol.json"
        if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("Postprocessing trial inputs changed")
        protocol_path.write_text(json.dumps(protocol, indent=2))
        print(f"Starting frozen-weight postprocessing trial: {name}", flush=True)
        for seed in SEEDS:
            source = selected / f"seed_{seed}"
            folder = directory / f"seed_{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "val/watershed_metrics.json").exists():
                continue
            for filename in ("best.pt", "split.json", "run_metadata.json", "history.csv", "watershed_parameters.json"):
                shutil.copyfile(source / filename, folder / filename)
            if factor == "backend":
                parameter_path = folder / "watershed_parameters.json"
                parameters = json.loads(parameter_path.read_text())
                parameters["backend"] = "skimage"
                parameter_path.write_text(json.dumps(parameters, indent=2))
            for filename in ("validation_probabilities.npz", "inference_cache_metadata.json"):
                destination = folder / "val" / filename
                destination.parent.mkdir(exist_ok=True)
                shutil.copyfile(source / "val" / filename, destination)
            command = [sys.executable, "evaluate_unet.py", "--data-dir", str(args.data_dir.resolve()),
                       "--output-dir", str(folder.resolve()), "--results-dir", str((folder / "val").resolve()),
                       "--eval-split", "val", "--device", "cpu", "--postprocess-only"]
            if factor != "backend":
                command.extend(["--tune", "--tuning-profile", factor])
            with (folder / "validation.log").open("w") as stream:
                subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT, env=env)
        candidate = evidence(directory, split)
        if [file_digest(directory / f"seed_{seed}/best.pt") for seed in SEEDS] != initial_hashes:
            raise ValueError("Model weights changed during postprocessing refinement")
        accepted = accept_candidate(current, candidate)
        if factor == "backend":
            mean_delta = sum(new["f1"] - old["f1"] for old, new in zip(current, candidate)) / 3
            same_dice = all(abs(old["mean_fg_dice"] - new["mean_fg_dice"]) < 1e-6 for old, new in zip(current, candidate))
            old_time = sum(row["median_postprocess_ms"] for row in current)
            new_time = sum(row["median_postprocess_ms"] for row in candidate)
            accepted = accepted or (mean_delta >= -0.002 and same_dice and new_time <= 0.8 * old_time)
        records.append({"trial": name, "factor": factor, "accepted": accepted, "directory": str(directory),
                        "parent": str(selected), "metrics": summarize_rows(candidate)})
        if accepted:
            selected, current = directory, candidate
            if name.startswith("round1"):
                round1_accepted = True
        write_report(args.results_dir, records, selected, config)
        if args.backend_only:
            break
    manifest = {"configuration": config, "directory": str(selected), "seeds": list(SEEDS),
                "validation_metrics": summarize_rows(current), "test_evaluated": False,
                "checkpoints": {str(seed): {"path": str(selected / f"seed_{seed}/best.pt"),
                                          "sha256": file_digest(selected / f"seed_{seed}/best.pt"),
                                          "watershed_parameters": json.loads((selected / f"seed_{seed}/watershed_parameters.json").read_text())}
                                for seed in SEEDS}}
    if not args.results_dir.exists():
        write_report(args.results_dir, records, selected, config)
    (args.results_dir / "selected_model.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
