import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from src.experiments import file_digest, split_digest, validate_split
from src.report_results import METRICS, seed_statistics, summarize_experiment
from src.yoloseg.data import create_shared_splits
from src.unet.evaluate_watershed import WatershedParameters, evaluate_parameters, infer_probabilities, tune_parameters
from src.unet import evaluate_watershed
from prepare_external_test import decode_rle


def test_yolo_preserves_three_way_split_for_different_training_seed(tmp_path):
    split = {"seed": 42, "train": ["a", "b"], "val": ["c", "d"], "test": ["e", "f"]}
    path = tmp_path / "split.json"
    path.write_text(json.dumps(split))
    actual = create_shared_splits(list("abcdef"), seed=44, unet_split_path=path)
    assert actual == split
    assert actual["test"] == ["e", "f"]  # Previously val was halved and test silently replaced.


@pytest.mark.parametrize("split", [
    {"train": ["a"], "val": ["a"], "test": ["c"]},
    {"train": ["a", "a"], "val": ["b"], "test": ["c"]},
    {"train": ["a"], "val": ["b"]},
])
def test_invalid_or_leaking_test_split_is_rejected(split):
    with pytest.raises(ValueError):
        validate_split(split, require_test=True)


def test_split_fingerprint_tracks_membership_not_training_seed():
    split = {"seed": 42, "train": ["a", "b"], "val": ["c"], "test": ["d"]}
    assert split_digest(split) == split_digest({**split, "seed": 44, "train": ["b", "a"]})
    assert split_digest(split) != split_digest({**split, "val": ["d"], "test": ["c"]})


def test_seed_summary_uses_sample_std_and_requires_three_finite_runs():
    stats = seed_statistics([0.6, 0.7, 0.8])
    assert stats["mean"] == pytest.approx(0.7)
    assert stats["std"] == pytest.approx(0.1)
    for values in ([0.6, 0.7], [0.6, 0.7, float("nan")]):
        with pytest.raises(ValueError):
            seed_statistics(values)


def test_per_image_inference_never_loads_ground_truth(tmp_path):
    ids = ["one", "two"]
    for image_id in ids:
        path = tmp_path / image_id / "images"
        path.mkdir(parents=True)
        Image.new("RGB", (24, 24), (128, 128, 128)).save(path / f"{image_id}.png")
    # No masks exist: timing must work without target-mask loading.
    dataset = SimpleNamespace(train_dir=tmp_path, image_ids=ids, image_size=16)
    probabilities, seconds, timings = infer_probabilities(torch.nn.Identity(), dataset, 1, torch.device("cpu"))
    assert probabilities.shape == (2, 16, 16)
    assert np.isfinite(probabilities).all()
    assert len(timings) == 2
    assert seconds > 0
    assert all(t["preprocess_ms"] > 0 and t["inference_ms"] > 0 for t in timings)
    with pytest.raises(ValueError, match="batch-size 1"):
        infer_probabilities(torch.nn.Identity(), dataset, 16, torch.device("cpu"))


def test_validation_search_matches_full_instance_scoring():
    probability = np.zeros((20, 20), dtype=np.float32)
    probability[3:10, 3:10] = 0.9
    probability[12:18, 12:18] = 0.5
    target = np.zeros((40, 40), dtype=bool)
    target[6:20, 6:20] = True
    probabilities = np.stack([probability, probability])
    targets = [[target], []]
    best, scores = tune_parameters(probabilities, targets)
    for candidate in scores:
        parameters = WatershedParameters(**{k: candidate[k] for k in best.__dict__})
        rows, _ = evaluate_parameters(probabilities, targets, parameters)
        tp = sum(r["tp"] for r in rows)
        fp = sum(r["fp"] for r in rows)
        fn = sum(r["fn"] for r in rows)
        assert candidate["f1"] == pytest.approx(2 * tp / (2 * tp + fp + fn))
    assert max(score["f1"] for score in scores) > 0


@pytest.mark.parametrize("evaluation_split", ["test", "external_test"])
def test_test_set_cannot_be_used_for_tuning(monkeypatch, evaluation_split):
    monkeypatch.setattr(sys, "argv", ["evaluate_unet", "--eval-split", evaluation_split, "--tune"])
    with pytest.raises(ValueError, match="validation split"):
        evaluate_watershed.main()


def test_test_evaluation_requires_frozen_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["evaluate_unet", "--output-dir", str(tmp_path), "--eval-split", "test"])
    with pytest.raises(ValueError, match="frozen validation-selected"):
        evaluate_watershed.main()


@pytest.mark.parametrize("evaluation_split", ["test", "external_test"])
def test_report_aggregates_complete_runs_and_rejects_reused_checkpoint(tmp_path, evaluation_split):
    import csv

    split = {"seed": 42, "train": ["train"], "val": ["val"], "test": ["test"]}
    if evaluation_split == "external_test":
        split["external_test"] = ["official_test"]
    outputs = tmp_path / "outputs"
    seeds = [42, 43, 44]
    for model in ("unet", "yolo"):
        for index, seed in enumerate(seeds):
            directory = outputs / model / f"seed_{seed}"
            checkpoint = directory / ("best.pt" if model == "unet" else "train_run/weights/best.pt")
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(f"synthetic-test-checkpoint-{model}-{seed}".encode())
            metadata = {"training_seed": seed, "split_sha256": split_digest(split),
                        "training_complete": True, "training_seconds": index + 1}
            (directory / "run_metadata.json").write_text(json.dumps(metadata))
            metrics = {key: 0.1 * (index + 1) for key in METRICS}
            grouping = {metric: 0.1 * (index + 1) for metric in
                        ("f1", "precision", "recall", "fnr", "mean_fg_dice", "mean_merge_errors")}
            metrics.update(density_groups={"Low": grouping, "Medium": grouping, "High": grouping},
                           density_groups_2way={"Low-Density": grouping, "High-Density": grouping})
            if model == "unet":
                metrics["connected_component_baseline"] = dict(metrics)
            metrics.update(metadata, images=1, evaluation_split=evaluation_split, timing_gpu="test GPU",
                           checkpoint_sha256=file_digest(checkpoint),
                           timing_protocol="batch1_image_io_preprocess_inference_postprocess_v1")
            test_dir = directory / evaluation_split
            test_dir.mkdir()
            metrics_name = "watershed_metrics.json" if model == "unet" else "yoloseg_metrics.json"
            (test_dir / metrics_name).write_text(json.dumps(metrics))
            csv_name = "watershed_per_image.csv" if model == "unet" else "yoloseg_per_image.csv"
            with (test_dir / csv_name).open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["image_id"])
                writer.writerow(split[evaluation_split])
    destination = tmp_path / "report"
    summarize_experiment(outputs, destination, seeds, split, evaluation_split)
    summary = json.loads((destination / "seed_summary.json").read_text())
    assert summary["methods"]["yolo"]["f1"]["mean"] == pytest.approx(0.2)
    assert summary["methods"]["yolo"]["f1"]["std"] == pytest.approx(0.1)
    assert summary["evaluation_split"] == evaluation_split
    assert (destination / "main_results.png").is_file()
    assert (destination / "density_results.png").is_file()
    # Changing the file after evaluation must invalidate that run's evidence.
    (outputs / "unet/seed_44/best.pt").write_bytes(b"a different checkpoint")
    with pytest.raises(ValueError, match="Checkpoint reused or changed"):
        summarize_experiment(outputs, destination, seeds, split, evaluation_split)


def test_official_rle_uses_one_based_column_major_coordinates():
    mask = decode_rle("2 2 6 1", height=2, width=3)
    np.testing.assert_array_equal(mask, [[0, 255, 0], [255, 0, 255]])
    for encoded in ("0 1", "6 2", "1", ""):
        with pytest.raises(ValueError):
            decode_rle(encoded, height=2, width=3)


def test_external_test_must_be_disjoint_from_every_original_partition():
    with pytest.raises(ValueError, match="overlapping"):
        validate_split({"train": ["a"], "val": ["b"], "test": ["c"], "external_test": ["c"]})
