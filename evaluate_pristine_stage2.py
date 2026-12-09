"""Evaluate the already trained primary pipelines once on unused stage-two images."""

import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from prepare_pristine_stage2 import verify_seal
from src.experiments import file_digest, split_digest, validate_split
from src.report_results import summarize_dataset, summarize_experiment

SEEDS = (42, 43, 44)
AUDIT = Path("experiments/pristine_stage2_source.json")
SPLIT = Path("experiments/pristine_stage2_split.json")
ACCESS = Path("experiments/pristine_stage2_test_access.json")


def arm_test_access(path, payload):
    """Exclusive creation prevents silently repeating an already-used final test."""
    try:
        with path.open("x") as stream:
            json.dump(payload, stream, indent=2)
    except FileExistsError as error:
        raise ValueError("Stage-two final evaluation was already started; use --summarize-only for saved results") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pristine_stage2"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/pristine_stage2"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/pristine_stage2"))
    parser.add_argument("--selected-manifest", type=Path, default=Path("results/unet_postprocessing/selected_model.json"))
    parser.add_argument("--yolo-dir", type=Path, default=Path("outputs/three_seed/yolo"))
    parser.add_argument("--device", default="1")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    split = json.loads(SPLIT.read_text())
    validate_split(split, require_test=True)
    audit = json.loads(AUDIT.read_text())
    if split["external_test"] != audit["ids"]:
        raise ValueError("Final split differs from the unused-image audit")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seal_path = args.output_dir / "selection_seal.json"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")

    def run(command, log):
        with log.open("w") as stream:
            subprocess.run([sys.executable, *map(str, command)], check=True,
                           stdout=stream, stderr=subprocess.STDOUT, env=env)

    if not args.summarize_only:
        if ACCESS.exists():
            raise ValueError("The final test has already been accessed; no repeat inference is allowed")
        selected = json.loads(args.selected_manifest.read_text())
        unet_source = Path(selected["directory"])
        code_paths = sorted(Path("src").rglob("*.py")) + [Path("evaluate_unet.py"), Path("evaluate_yoloseg.py"),
            Path("prepare_pristine_stage2.py"), Path(__file__), Path("experiments/PRISTINE_STAGE2_PROTOCOL.txt")]
        seal = {"sealed_at_utc": datetime.now(timezone.utc).isoformat(), "models_complete": True,
                "retraining": False, "seeds": list(SEEDS), "configuration": selected["configuration"],
                "selected_manifest_sha256": file_digest(args.selected_manifest), "source_audit_sha256": file_digest(AUDIT),
                "evaluation_split_sha256": file_digest(SPLIT),
                "code_sha256": {str(path): file_digest(path) for path in code_paths},
                "evaluation_versions": {name: importlib.metadata.version(name) for name in
                    ("torch", "torchvision", "ultralytics", "numpy", "scipy", "scikit-image", "Pillow")},
                "unet": {}, "yolo": {}}
        for seed in SEEDS:
            for model, source in (("unet", unet_source / f"seed_{seed}"), ("yolo", args.yolo_dir / f"seed_{seed}")):
                metadata = json.loads((source / "run_metadata.json").read_text())
                if (not metadata["training_complete"] or metadata["training_seed"] != seed
                        or metadata["split_sha256"] != split_digest(split)):
                    raise ValueError("Original training provenance differs from the frozen recipe")
                checkpoint = source / ("best.pt" if model == "unet" else "train_run/weights/best.pt")
                entry = {"checkpoint": str(checkpoint), "checkpoint_sha256": file_digest(checkpoint)}
                if model == "unet":
                    expected = selected["checkpoints"][str(seed)]
                    parameters_file = source / "watershed_parameters.json"
                    parameters = json.loads(parameters_file.read_text())
                    if entry["checkpoint_sha256"] != expected["sha256"] or parameters != expected["watershed_parameters"]:
                        raise ValueError("Previously selected U-Net checkpoint or parameters changed")
                    entry.update(parameters_file=str(parameters_file), parameters=parameters)
                seal[model][str(seed)] = entry
        if seal_path.exists():
            existing = json.loads(seal_path.read_text())
            if any(existing[key] != seal[key] for key in seal if key != "sealed_at_utc"):
                raise ValueError("Existing selection seal differs from the current inputs")
            seal = existing
        else:
            seal_path.write_text(json.dumps(seal, indent=2))
        verify_seal(seal, AUDIT)
        print("All six existing checkpoints and U-Net parameters sealed; no retraining or tuning.", flush=True)
        run(["prepare_pristine_stage2.py", "--phase", "materialize", "--selection-seal", seal_path.resolve(),
             "--data-dir", args.data_dir.resolve()], args.output_dir / "materialization.log")
        materialization = json.loads((args.data_dir / "materialization.json").read_text())
        for image_id, digest in audit["image_file_sha256"].items():
            if file_digest(args.data_dir / image_id / "images" / f"{image_id}.png") != digest:
                raise ValueError("An audited final-test image changed")
        for path, digest in materialization["mask_file_sha256"].items():
            if file_digest(Path(path)) != digest:
                raise ValueError("An official final-test mask changed")
        ledger = {"started_at_utc": datetime.now(timezone.utc).isoformat(), "status": "started",
                  "selection_seal_sha256": file_digest(seal_path), "source_audit_sha256": file_digest(AUDIT),
                  "output_dir": str(args.output_dir), "completed_evaluations": []}
        arm_test_access(ACCESS, ledger)
        try:
            for seed in SEEDS:
                verify_seal(seal, AUDIT)
                unet = args.output_dir / "unet" / f"seed_{seed}"
                unet.mkdir(parents=True, exist_ok=True)
                for name in ("best.pt", "split.json", "run_metadata.json", "watershed_parameters.json", "history.csv"):
                    shutil.copyfile(unet_source / f"seed_{seed}" / name, unet / name)
                run(["evaluate_unet.py", "--output-dir", unet.resolve(), "--results-dir", (unet / "external_test").resolve(),
                     "--data-dir", args.data_dir.resolve(), "--split-file", SPLIT.resolve(), "--eval-split", "external_test",
                     "--device", "cuda", "--refresh-cache"], unet / "evaluation.log")
                ledger["completed_evaluations"].append(f"unet/{seed}")
                ACCESS.write_text(json.dumps(ledger, indent=2))
                yolo = args.output_dir / "yolo" / f"seed_{seed}"
                (yolo / "train_run/weights").mkdir(parents=True, exist_ok=True)
                for name in ("run_metadata.json", "split.json", "train_run/weights/best.pt", "train_run/results.csv"):
                    shutil.copyfile(args.yolo_dir / f"seed_{seed}" / name, yolo / name)
                destination = yolo / "external_test"
                destination.mkdir(exist_ok=True)
                (destination / "split.json").write_text(json.dumps(split, indent=2))
                run(["evaluate_yoloseg.py", "--weights", (yolo / "train_run/weights/best.pt").resolve(),
                     "--output-dir", destination.resolve(), "--data-dir", args.data_dir.resolve(), "--eval-split", "external_test",
                     "--device", "0", "--unet-metrics", (unet / "external_test/watershed_metrics.json").resolve()], yolo / "evaluation.log")
                ledger["completed_evaluations"].append(f"yolo/{seed}")
                ACCESS.write_text(json.dumps(ledger, indent=2))
                print(f"One-pass stage-two evaluation complete for seed {seed}.", flush=True)
            ledger.update(status="completed", completed_at_utc=datetime.now(timezone.utc).isoformat())
            ACCESS.write_text(json.dumps(ledger, indent=2))
        except Exception as error:
            ledger.update(status="failed", error=str(error))
            ACCESS.write_text(json.dumps(ledger, indent=2))
            raise
    ledger = json.loads(ACCESS.read_text())
    if ledger["status"] != "completed" or ledger["output_dir"] != str(args.output_dir):
        raise ValueError("A complete single-round evaluation is required before summarizing")
    context = {"name": "DSB2018 official stage-two scored test", "source": audit["source"],
               "history": "First recorded stage-two evaluation; existing checkpoints/settings frozen before decoding labels and scoring.",
               "distribution": audit["distribution"], "selection": "All 106 Private scored images; exclude 2913 Ignored images.",
               "retraining": False, "prior_stage_one_results": "Previously explored development history; not this final test."}
    summarize_experiment(args.output_dir, args.results_dir, list(SEEDS), split, "external_test", test_context=context)
    development = summarize_dataset(Path("data/stage1_train"), split, args.results_dir / "development_data", ("train", "val"))
    final_counts = summarize_dataset(args.data_dir, split, args.results_dir / "final_test_data", ("external_test",))
    with (args.results_dir / "report_data_table.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(development[0]))
        writer.writeheader()
        writer.writerows(development + final_counts)
    for source, name in ((AUDIT, "source_audit.json"), (ACCESS, "final_test_access.json"),
                         (seal_path, "selection_seal.json"), (Path("experiments/PRISTINE_STAGE2_PROTOCOL.txt"), "protocol.txt")):
        shutil.copyfile(source, args.results_dir / name)


if __name__ == "__main__":
    main()
