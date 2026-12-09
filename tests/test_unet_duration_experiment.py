import copy

import pytest

from run_unet_duration_experiment import check_comparable


def metadata():
    return {"split_sha256": "same-partitions", "training_seed": 42, "training_complete": True,
            "versions": {"torch": "recorded-version"}, "gpu": "same GPU",
            "config": {"epochs": 5, "image_size": 128, "base_channels": 8, "batch_size": 8,
                       "learning_rate": 0.001, "threshold": 0.5, "workers": 0}}


def test_duration_experiment_allows_only_longer_training_configuration():
    baseline = metadata()
    candidate = copy.deepcopy(baseline)
    candidate["config"]["epochs"] = 20
    check_comparable(baseline, candidate)
    candidate["config"]["image_size"] = 256
    with pytest.raises(ValueError, match="image_size differs"):
        check_comparable(baseline, candidate)


@pytest.mark.parametrize("field,value", [("split_sha256", "different-partitions"),
                                        ("training_seed", 43), ("training_complete", False)])
def test_duration_experiment_rejects_incompatible_runs(field, value):
    baseline = metadata()
    candidate = copy.deepcopy(baseline)
    candidate[field] = value
    with pytest.raises(ValueError):
        check_comparable(baseline, candidate)
