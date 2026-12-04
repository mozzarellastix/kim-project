import random
import json
import sys

import numpy as np
import pytest
import torch
from PIL import Image

from src.unet.data import NucleiDataset
from src.unet.evaluate_watershed import WatershedParameters, scale_parameters
from run_unet_improvements import accept_candidate
from src.unet.watershed import watershed_instances
from src.unet import evaluate_watershed as evaluation
from src.unet.model import UNet
from src.experiments import file_digest


def test_cache_preserves_preprocessing_and_random_augmentation(tmp_path):
    directory = tmp_path / "sample"
    (directory / "images").mkdir(parents=True)
    (directory / "masks").mkdir()
    array = np.zeros((16, 16), dtype=np.uint8)
    array[2:7, 3:11] = 255
    Image.fromarray(np.repeat(array[..., None], 3, axis=2)).save(directory / "images/sample.png")
    Image.fromarray(array).save(directory / "masks/one.png")
    for policy in ("flips", "dihedral"):
        direct = NucleiDataset(tmp_path, ["sample"], image_size=16, augment=True, augmentation=policy)
        cached = NucleiDataset(tmp_path, ["sample"], image_size=16, augment=True, cache=True, augmentation=policy)
        for seed in (42, 43, 44, 45):
            random.seed(seed)
            expected = direct[0]
            random.seed(seed)
            actual = cached[0]
            assert all(torch.equal(a, b) for a, b in zip(expected, actual))
            assert torch.equal(actual[0][0], actual[1][0])
        assert len(cached._cache) == 1


def test_resolution_scales_watershed_lengths_and_areas():
    original = WatershedParameters(threshold=0.45, min_distance=3, min_size=6, peak_threshold=1.5)
    scaled = scale_parameters(original, 2)
    assert scaled == WatershedParameters(threshold=0.45, min_distance=6, min_size=24, peak_threshold=3)
    assert scale_parameters(scaled, 0.5) == original
    with pytest.raises(ValueError):
        scale_parameters(original, 0)


def test_selection_requires_consistent_f1_gains_without_dice_collapse():
    baseline = [{"f1": 0.60, "mean_fg_dice": 0.85} for _ in range(3)]
    improved = [{"f1": value, "mean_fg_dice": 0.85} for value in (0.61, 0.62, 0.60)]
    assert accept_candidate(baseline, improved)
    one_seed_only = [{"f1": value, "mean_fg_dice": 0.85} for value in (0.90, 0.59, 0.59)]
    assert not accept_candidate(baseline, one_seed_only)
    dice_collapse = [{"f1": 0.80, "mean_fg_dice": 0.80} for _ in range(3)]
    assert not accept_candidate(baseline, dice_collapse)
    with pytest.raises(ValueError, match="three complete"):
        accept_candidate(baseline[:2], improved[:2])


@pytest.mark.parametrize("backend", ["python", "skimage"])
def test_watershed_backends_keep_disconnected_instances_and_foreground(backend):
    probability = np.zeros((24, 24), dtype=np.float32)
    probability[2:9, 2:9] = 0.9
    probability[14:21, 14:21] = 0.9
    labels, _, _ = watershed_instances(probability, min_size=1, backend=backend)
    assert labels.max() == 2
    np.testing.assert_array_equal(labels > 0, probability > 0.5)
    assert labels[5, 5] != labels[17, 17]


def test_scaled_parameters_preserve_backend():
    original = WatershedParameters(backend="skimage")
    assert scale_parameters(original, 2).backend == "skimage"


def test_postprocessing_only_reuses_verified_gpu_probabilities_on_cpu(tmp_path, monkeypatch):
    directory = tmp_path / "model"
    results = directory / "val"
    results.mkdir(parents=True)
    data = tmp_path / "data/val_sample"
    (data / "images").mkdir(parents=True)
    (data / "masks").mkdir()
    Image.new("RGB", (16, 16)).save(data / "images/val_sample.png")
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[4:12, 4:12] = 255
    Image.fromarray(mask).save(data / "masks/one.png")
    torch.save({"model_state_dict": UNet(base_channels=2).state_dict(), "base_channels": 2,
                "image_size": 16, "threshold": 0.5, "training_seed": 42}, directory / "best.pt")
    (directory / "split.json").write_text(json.dumps({"train": ["train"], "val": ["val_sample"], "test": ["test"]}))
    (directory / "watershed_parameters.json").write_text(json.dumps(
        {"threshold": 0.5, "min_distance": 2, "min_size": 1, "peak_threshold": 1}))
    np.savez_compressed(results / "validation_probabilities.npz", probabilities=(mask / 255)[None].astype(np.float32))
    identity = {"checkpoint_sha256": file_digest(directory / "best.pt"), "image_ids": ["val_sample"],
                "device": "cuda", "gpu": "recorded GPU", "protocol": "batch1_image_io_preprocess_inference_postprocess_v1"}
    cache_metadata = results / "inference_cache_metadata.json"
    cache_metadata.write_text(json.dumps({"identity": identity, "timings": [{"preprocess_ms": 1, "inference_ms": 2}]}))
    def forbidden_inference(*args, **kwargs):
        raise AssertionError("Postprocessing-only mode must not execute model inference")
    monkeypatch.setattr(evaluation, "infer_probabilities", forbidden_inference)
    for name in ("save_pipeline_figure", "save_examples_figure", "save_comparison_figure"):
        monkeypatch.setattr(evaluation, name, lambda *args: None)
    monkeypatch.setattr(evaluation, "save_density_figure", lambda *args: {"tertiles_3way": {}, "median_2way": {}, "median_nuclei_threshold": 1})
    monkeypatch.setattr(sys, "argv", ["evaluate_unet", "--output-dir", str(directory), "--results-dir", str(results),
                                      "--data-dir", str(tmp_path / "data"), "--device", "cpu", "--postprocess-only"])
    evaluation.main()
    summary = json.loads((results / "watershed_metrics.json").read_text())
    assert summary["f1"] == 1
    assert summary["timing_gpu"] == "recorded GPU"
    assert summary["postprocess_only"] is True
    identity["checkpoint_sha256"] = "a different checkpoint"
    cache_metadata.write_text(json.dumps({"identity": identity, "timings": []}))
    with pytest.raises(ValueError, match="does not belong"):
        evaluation.main()
