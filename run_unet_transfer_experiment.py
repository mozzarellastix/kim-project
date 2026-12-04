"""Compare a common-resolution classic U-Net and paired random/pretrained encoders."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from run_unet_improvements import SEEDS, accept_candidate, evidence, summarize_rows, write_report
from src.experiments import file_digest, validate_split
from src.unet.evaluate_watershed import WatershedParameters, scale_parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, default=Path("results/unet_backend_standard/selected_model.json"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/stage1_train"))
    parser.add_argument("--split-file", type=Path, default=Path("experiments/shared_split.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/unet_encoder_study"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/unet_encoder_study"))
    parser.add_argument("--device", default="1")
    args = parser.parse_args()
    initial = json.loads(args.source_manifest.read_text())
    initial_source = Path(initial["directory"])
    selected = initial_source
    config = dict(initial["configuration"], architecture="classic", pretrained_encoder=False)
    split = json.loads(args.split_file.read_text())
    validate_split(split, require_test=True)
    current = evidence(selected, split)
    records = [{"trial": "selected_classic", "factor": "baseline", "accepted": True,
                "directory": str(selected), "metrics": summarize_rows(current), "config": config}]
    common = dict(config, image_size=256)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def run(command, log):
        with log.open("w") as stream:
            subprocess.run([sys.executable, *map(str, command)], check=True,
                           stdout=stream, stderr=subprocess.STDOUT, env=env)

    for name, architecture, pretrained in (("classic256", "classic", False),
                                          ("mobile_random", "mobilenet_unet", False),
                                          ("mobile_pretrained", "mobilenet_unet", True)):
        proposed = dict(common, architecture=architecture, pretrained_encoder=pretrained)
        directory = args.output_dir / name
        directory.mkdir(parents=True, exist_ok=True)
        protocol = {"configuration": proposed, "baseline_manifest_sha256": file_digest(args.source_manifest),
                    "seeds": list(SEEDS), "validation_only": True,
                    "threshold_calibration": "same nine-threshold grid per seed, reported separately"}
        protocol_path = directory / "protocol.json"
        if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("Encoder trial configuration changed")
        protocol_path.write_text(json.dumps(protocol, indent=2))
        print(f"Starting encoder trial: {name}", flush=True)
        for seed in SEEDS:
            folder = directory / f"seed_{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            if not (folder / "run_metadata.json").exists():
                command = ["-m", "src.unet.train", "--data-dir", args.data_dir.resolve(), "--split-file", args.split_file.resolve(),
                           "--output-dir", folder.resolve(), "--epochs", proposed["epochs"], "--image-size", 256,
                           "--base-channels", proposed["base_channels"], "--batch-size", proposed["batch_size"],
                           "--learning-rate", proposed["learning_rate"], "--weight-decay", proposed["weight_decay"],
                           "--augmentation", proposed["augmentation"], "--architecture", architecture,
                           "--cache-data", "--seed", seed, "--device", "cuda"]
                if pretrained:
                    command.append("--pretrained-encoder")
                run(command, folder / "training.log")
            metadata = json.loads((folder / "run_metadata.json").read_text())
            if not metadata["training_complete"] or metadata["training_seed"] != seed:
                raise ValueError("Incomplete encoder training")
            for key, expected in proposed.items():
                if metadata["config"][key] != expected:
                    raise ValueError(f"Encoder training configuration mismatch: {key}")
            if not (folder / "val_fixed/watershed_metrics.json").exists():
                source_parameters = WatershedParameters(**json.loads(
                    (initial_source / f"seed_{seed}/watershed_parameters.json").read_text()))
                parameters = scale_parameters(source_parameters, 256 / initial["configuration"]["image_size"])
                (folder / "watershed_parameters.json").write_text(json.dumps(parameters.__dict__, indent=2))
                run(["evaluate_unet.py", "--data-dir", args.data_dir.resolve(), "--output-dir", folder.resolve(),
                     "--results-dir", (folder / "val_fixed").resolve(), "--eval-split", "val", "--device", "cuda", "--refresh-cache"],
                    folder / "validation_fixed.log")
            if not (folder / "val/watershed_metrics.json").exists():
                (folder / "val").mkdir(exist_ok=True)
                for filename in ("validation_probabilities.npz", "inference_cache_metadata.json"):
                    shutil.copyfile(folder / "val_fixed" / filename, folder / "val" / filename)
                run(["evaluate_unet.py", "--data-dir", args.data_dir.resolve(), "--output-dir", folder.resolve(),
                     "--results-dir", (folder / "val").resolve(), "--eval-split", "val", "--device", "cpu",
                     "--postprocess-only", "--tune", "--tuning-profile", "threshold"], folder / "validation_calibrated.log")
        candidate = evidence(directory, split)
        fixed = [json.loads((directory / f"seed_{seed}/val_fixed/watershed_metrics.json").read_text()) for seed in SEEDS]
        accepted = accept_candidate(current, candidate)
        records.append({"trial": name, "factor": "common-resolution encoder/init recipe", "accepted": accepted,
                        "directory": str(directory), "config": proposed, "metrics": summarize_rows(candidate),
                        "fixed_parameter_metrics": summarize_rows(fixed),
                        "parameter_count": json.loads((directory / "seed_42/run_metadata.json").read_text())["parameter_count"]})
        if accepted:
            selected, config, current = directory, proposed, candidate
        write_report(args.results_dir, records, selected, config)
    manifest = {"configuration": config, "directory": str(selected), "seeds": list(SEEDS),
                "validation_metrics": summarize_rows(current), "test_evaluated": False,
                "checkpoints": {str(seed): {"path": str(selected / f"seed_{seed}/best.pt"),
                                          "sha256": file_digest(selected / f"seed_{seed}/best.pt"),
                                          "watershed_parameters": json.loads((selected / f"seed_{seed}/watershed_parameters.json").read_text())}
                                for seed in SEEDS}}
    (args.results_dir / "selected_model.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
