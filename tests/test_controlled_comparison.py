from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from src.controlled_training import make_optimizer, learning_rate_factor, yolo_options
from src.controlled_evaluation import labels_to_masks, restore_masks
from src.unet.data import NucleiDataset
from src.yoloseg.data import build_yolo_dataset
from src.yoloseg.evaluate import load_prediction_image
from src.yoloseg.train import SquareSegmentationTrainer, ControlledSquareSegmentationTrainer


def sample(root, name):
    folder = root / name
    (folder / 'images').mkdir(parents=True)
    (folder / 'masks').mkdir()
    y, x = np.indices((27, 53))
    rgb = np.stack((x * 4, y * 8, (x + y) * 3), axis=-1).astype('uint8')
    mask = np.zeros((27, 53), dtype='uint8')
    mask[5:19, 8:31] = 255
    Image.fromarray(rgb).save(folder / 'images' / f'{name}.png')
    Image.fromarray(mask).save(folder / 'masks/mask.png')
    return folder


def test_model_inputs_match_on_non_square_rgb_image(tmp_path):
    raw = tmp_path / 'raw'
    folders = {name: sample(raw, name) for name in ('a', 'b', 'c')}
    split = {'train': ['a'], 'val': ['b'], 'test': ['c']}
    target = tmp_path / 'yolo'
    build_yolo_dataset(folders, split, target, tmp_path / 'data.yaml', square_size=64)
    unet, _ = NucleiDataset(raw, ['a'], image_size=64)[0]
    exported = np.asarray(Image.open(target / 'images/train/a.png'))
    input_bgr, native_rgb = load_prediction_image(raw / 'a/images/a.png', 64)
    np.testing.assert_array_equal(input_bgr[..., ::-1], exported)
    np.testing.assert_array_equal(unet.numpy().transpose(1, 2, 0), exported.astype('float32') / 255.)
    assert native_rgb.shape == (27, 53, 3)
    assert Image.open(raw / 'a/images/a.png').size == (53, 27)


def test_yolo_validation_has_no_rectangular_padding(tmp_path):
    from ultralytics.cfg import get_cfg
    raw = tmp_path / 'raw'
    folders = {name: sample(raw, name) for name in ('a', 'b', 'c')}
    target = tmp_path / 'yolo'
    build_yolo_dataset(folders, {'train': ['a'], 'val': ['b'], 'test': ['c']},
                       target, tmp_path / 'data.yaml', square_size=64)
    cfg = get_cfg(overrides={'imgsz': 64, 'task': 'segment', 'cache': False, 'workers': 0})
    trainer = SimpleNamespace(args=cfg, model=SimpleNamespace(stride=torch.tensor([32])),
                              data={'names': {0: 'nucleus'}, 'nc': 1, 'channels': 3})
    dataset = SquareSegmentationTrainer.build_dataset(trainer, str(target / 'images/val'), mode='val', batch=1)
    assert not dataset.rect
    assert tuple(dataset[0]['img'].shape) == (3, 64, 64)
    expected = np.asarray(Image.open(target / 'images/val/b.png')).transpose(2, 0, 1)
    np.testing.assert_array_equal(dataset[0]['img'].numpy(), expected)


def test_shared_optimizer_decay_and_schedule():
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4))
    optimizer = make_optimizer(model)
    policy = {id(p): group['weight_decay'] for group in optimizer.param_groups for p in group['params']}
    assert policy[id(model[0].weight)] == .01
    assert policy[id(model[0].bias)] == 0
    assert policy[id(model[1].weight)] == 0
    assert policy[id(model[1].bias)] == 0
    options = yolo_options(8)
    assert options['nbs'] == 8 and options['pretrained'] is False
    assert options['optimizer'] == 'AdamW' and options['mosaic'] == 0
    assert learning_rate_factor(0, 100) == 1
    assert learning_rate_factor(99, 100) == pytest.approx(.0199)


def test_native_instance_restoration_discards_only_empty_representations():
    labels = np.zeros((4, 4), dtype='int32')
    labels[0:2, 0:2] = 1
    labels[2:4, 2:4] = 3  # nonconsecutive label IDs must not invent an instance
    masks = labels_to_masks(labels, (8, 12))
    assert masks.shape == (2, 8, 12)
    assert masks.sum() == 48
    restored, keep = restore_masks(np.concatenate([masks, np.zeros((1, 8, 12), dtype='uint8')]), (8, 12))
    assert len(restored) == 2 and list(keep) == [True, True, False]


def test_scratch_yolo_retains_original_topology_without_loading_weights():
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    cfg = YOLO('yolov8n-seg.yaml').model.yaml
    trainer = SimpleNamespace(data={'nc': 1, 'channels': 3, 'names': {0: 'nucleus'}},
                              args=get_cfg(), set_model_names_for_load=lambda m: m)
    torch.manual_seed(42)
    first = ControlledSquareSegmentationTrainer.get_model(trainer, cfg, verbose=False)
    torch.manual_seed(43)
    second = ControlledSquareSegmentationTrainer.get_model(trainer, cfg, verbose=False)
    assert sum(p.numel() for p in first.parameters()) == 3_390_771
    assert first.model[-1].cv3[0][-1].in_channels == 80
    assert first.model[-1].cv3[0][-1].out_channels == 1
    assert not torch.equal(next(first.parameters()), next(second.parameters()))
