import json
import sys

import numpy as np
import pytest
from PIL import Image

from src.unet import train
from src.unet.data import create_split
from src.unet.evaluate_watershed import WatershedParameters, evaluate_parameters
from src.unet.watershed import watershed_instances
from src.yoloseg.evaluate import load_unet_reference


@pytest.mark.parametrize("split_mode", ["explicit", "limited", "default"])
def test_training_preserves_requested_split(tmp_path, monkeypatch, split_mode) -> None:
    data_dir = tmp_path / "data"
    image_ids = [f"image_{i}" for i in range(10)]
    for image_id in image_ids:
        image_dir = data_dir / image_id / "images"
        image_dir.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(image_dir / f"{image_id}.png")

    output_dir = tmp_path / "output"
    argv = [
        "train", "--data-dir", str(data_dir), "--output-dir", str(output_dir),
        "--epochs", "0", "--base-channels", "2", "--device", "cpu",
    ]
    if split_mode == "explicit":
        expected = {
            "seed": 17,
            "train": image_ids[:6],
            "val": image_ids[6:8],
            "test": image_ids[8:],
        }
        split_file = tmp_path / "requested.json"
        split_file.write_text(json.dumps(expected), encoding="utf-8")
        argv.extend(["--split-file", str(split_file)])
    else:
        selected_ids = image_ids
        if split_mode == "limited":
            selected_ids = image_ids[:4]
            argv.extend(["--limit", "4"])
        train_ids, val_ids = create_split(selected_ids)
        expected = {"seed": 42, "train": train_ids, "val": val_ids}

    datasets = []
    original_dataset = train.NucleiDataset

    def record_dataset(*args, **kwargs):
        dataset = original_dataset(*args, **kwargs)
        datasets.append(dataset)
        return dataset

    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(train, "NucleiDataset", record_dataset)
    train.main()

    assert json.loads((output_dir / "split.json").read_text()) == expected
    assert datasets[0].image_ids == expected["train"]
    assert datasets[1].image_ids == expected["val"]
    assert set(expected.get("test", [])).isdisjoint(
        datasets[0].image_ids + datasets[1].image_ids
    )


def test_watershed_labels_disconnected_nuclei() -> None:
    probability = np.zeros((20, 20), dtype=np.float32)
    probability[2:7, 2:7] = 0.9
    probability[12:18, 12:18] = 0.9

    labels, distance, markers = watershed_instances(
        probability, threshold=0.5, min_distance=2, min_size=2, peak_threshold=1.0
    )

    assert labels.shape == probability.shape
    assert distance.shape == probability.shape
    assert int(labels.max()) == 2
    assert int(markers.max()) == 2


def test_unet_evaluation_emits_shared_comparison_metrics() -> None:
    probability = np.zeros((12, 12), dtype=np.float32)
    probability[3:9, 3:9] = 0.95
    target = np.zeros((24, 24), dtype=bool)
    target[6:18, 6:18] = True

    rows, elapsed = evaluate_parameters(
        np.stack([probability]),
        [[target]],
        WatershedParameters(threshold=0.5, min_distance=2, min_size=1, peak_threshold=1.0),
    )

    assert elapsed >= 0.0
    assert rows[0]["fg_dice"] == 1.0
    assert rows[0]["fg_iou"] == 1.0
    assert rows[0]["f1"] == 1.0
    assert rows[0]["fnr"] == 0.0
    assert rows[0]["merge_errors"] == 0
    assert rows[0]["split_errors"] == 0
    assert rows[0]["postprocess_ms"] >= 0.0


def test_yolo_comparison_can_load_measured_unet_results(tmp_path) -> None:
    metrics_path = tmp_path / "watershed_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "validation_images": 10,
                "parameter_count": 123,
                "mean_fg_dice": 0.91,
                "mean_fg_iou": 0.84,
                "precision": 0.8,
                "recall": 0.7,
                "f1": 0.75,
                "global_fnr": 0.3,
                "unet_inference_seconds": 0.2,
                "watershed_ms_per_image": 3.0,
                "connected_component_baseline": {
                    "precision": 0.9,
                    "recall": 0.6,
                    "f1": 0.72,
                },
            }
        ),
        encoding="utf-8",
    )

    reference = load_unet_reference(metrics_path)

    assert reference["parameters_count"] == 123
    assert reference["val_pixel_dice"] == 0.91
    assert reference["watershed"]["f1"] == 0.75
    assert reference["connected_components"]["precision"] == 0.9
    assert reference["unet_inference_ms_per_image"] == 20.0
    assert reference["total_ms_per_image"] == 23.0
