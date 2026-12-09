import random

import numpy as np
from PIL import Image
import pytest
import torch

from src.unet.data import NucleiDataset, separation_weights
from src.unet.metrics import BCEDiceLoss


def test_gap_weight_requires_distinct_instances_and_preserves_foreground():
    left = np.zeros((15, 21), dtype=bool)
    right = left.copy()
    left[4:11, 3:8] = True
    right[4:11, 11:16] = True
    weights = separation_weights([left, right], left.shape, 10, 2)
    assert weights[7, 9] > weights[0, 20]
    assert np.all(weights[left | right] == 1)
    assert np.all(separation_weights([left], left.shape) == 1)
    assert np.all(separation_weights([], left.shape) == 1)
    assert np.all(separation_weights([left, right], left.shape, 0) == 1)
    with pytest.raises(ValueError):
        separation_weights([left], left.shape, sigma=0)


def test_uniform_weights_match_original_loss_and_gradient():
    logits = torch.tensor([[[[0.3, -0.5], [0.7, -1.0]]]], requires_grad=True)
    targets = torch.tensor([[[[1., 0.], [0., 1.]]]])
    criterion = BCEDiceLoss()
    original = criterion(logits, targets)
    gradient = torch.autograd.grad(original, logits)[0]
    weighted = criterion(logits, targets, torch.ones_like(targets))
    torch.testing.assert_close(original, weighted)
    torch.testing.assert_close(gradient, torch.autograd.grad(weighted, logits)[0])
    weights = torch.ones_like(targets)
    weights[0, 0, 1, 0] = 10
    weighted_gradient = torch.autograd.grad(criterion(logits, targets, weights), logits)[0]
    assert weighted_gradient[0, 0, 1, 0] > gradient[0, 0, 1, 0]


def test_weight_maps_follow_augmentation_and_cache_is_not_mutated(tmp_path, monkeypatch):
    directory = tmp_path / 'example'
    (directory / 'images').mkdir(parents=True)
    (directory / 'masks').mkdir()
    Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(directory / 'images/image.png')
    for i, column in enumerate((2, 7)):
        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[2:7, column:column + 3] = 255
        Image.fromarray(mask).save(directory / f'masks/{i}.png')
    data = NucleiDataset(tmp_path, ['example'], 16, cache=True,
                         boundary_strength=10, augmentation='dihedral')
    original = data[0]
    data.augment = True
    monkeypatch.setattr(random, 'random', lambda: 0)
    monkeypatch.setattr(random, 'randrange', lambda _: 1)
    augmented = data[0]
    for initial, transformed in zip(original, augmented):
        expected = torch.rot90(torch.flip(initial, (1, 2)), 1, (1, 2))
        torch.testing.assert_close(transformed, expected)
    data.augment = False
    for initial, cached in zip(original, data[0]):
        torch.testing.assert_close(initial, cached)
