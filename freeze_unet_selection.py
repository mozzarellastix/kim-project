"""Save reproducible validation-only candidate selections before final testing."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from src.experiments import file_digest


def save_manifest(path, directory, config, metrics, **extra):
    directory = Path(directory)
    manifest = {"directory": str(directory), "configuration": config, "seeds": [42, 43, 44],
                "validation_metrics": metrics, "test_evaluated": False, **extra,
                "checkpoints": {str(seed): {"path": str(directory / f"seed_{seed}/best.pt"),
                                           "sha256": file_digest(directory / f"seed_{seed}/best.pt"),
                                           "watershed_parameters": json.loads((directory / f"seed_{seed}/watershed_parameters.json").read_text())}
                                for seed in (42, 43, 44)}}
    path = Path(path)
    if path.exists():
        existing = json.loads(path.read_text())
        if any(existing[key] != manifest[key] for key in ("directory", "configuration", "checkpoints")):
            raise ValueError(f"Existing frozen selection differs: {path}; preserve it and use a separate experiment")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("pretrained_candidate", "final_selection"), required=True)
    args = parser.parse_args()
    if args.phase == "pretrained_candidate":
        study = json.loads(Path("results/unet_encoder_study/study.json").read_text())
        trial = next(row for row in study["trials"] if row["trial"] == "mobile_pretrained")
        save_manifest("results/unet_pretrained_candidate.json", trial["directory"], trial["config"], trial["metrics"])
    else:
        primary_path = Path("results/unet_postprocessing/selected_model.json")
        primary = json.loads(primary_path.read_text())
        study = json.loads(Path("results/unet_pretrained_postprocessing/study.json").read_text())
        config = json.loads(Path("results/unet_pretrained_postprocessing/selected_model.json").read_text())["configuration"]
        floor = primary["validation_metrics"]["f1"]["mean"] - 0.005
        eligible = [row for row in study["trials"] if row.get("metrics", {}).get("f1", {}).get("mean", -1) >= floor]
        if not eligible:
            raise ValueError("No pretrained alternative meets the validation F1 tolerance")
        chosen = max(eligible, key=lambda row: row["metrics"]["mean_fg_dice"]["mean"])
        secondary_path = Path("results/unet_dice_selected/selected_model.json")
        save_manifest(secondary_path, chosen["directory"], config, chosen["metrics"],
                      selection_role="Foreground-Dice alternative, selected on validation before final test",
                      selection_rule="Highest validation Dice among pretrained trials with mean F1 within 0.005 of the primary instance model")
        freeze_path = Path("results/unet_final_selection.json")
        freeze = {"primary_instance_model": str(primary_path), "primary_manifest_sha256": file_digest(primary_path),
                  "dice_alternative": str(secondary_path), "alternative_manifest_sha256": file_digest(secondary_path),
                  "selection_basis": "67-image validation only; no choice will be revised using the final test scores",
                  "test_history": "Official set was evaluated for the original baseline; final analysis is a disclosed repeat."}
        if freeze_path.exists():
            previous = json.loads(freeze_path.read_text())
            if any(previous[key] != value for key, value in freeze.items()):
                raise ValueError("Final selection was already frozen with different inputs")
        else:
            freeze["frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
            freeze_path.write_text(json.dumps(freeze, indent=2))
    print("Verified and preserved the frozen validation selection.")


if __name__ == "__main__":
    main()
