import json

import numpy as np

from src.unet.evaluate_watershed import WatershedParameters, evaluate_parameters
from src.unet.watershed import watershed_instances
from src.yoloseg.evaluate import load_unet_reference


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
