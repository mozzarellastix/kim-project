"""Dataset loading and reproducible splitting for the nuclei images."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def separation_weights(instances, shape, strength=10.0, sigma=2.0):
    """Emphasize background gaps between two distinct resized nuclei.

    Distances and sigma are measured in network-input pixels. Unlike a binary
    edge map, this requires two distinct instance masks near a pixel.
    """
    from scipy.ndimage import distance_transform_edt

    if strength < 0 or sigma <= 0:
        raise ValueError("Boundary strength must be nonnegative and sigma positive")
    first = np.full(shape, np.inf, dtype=np.float32)
    second = first.copy()
    foreground = np.zeros(shape, dtype=bool)
    for instance in instances:
        binary = np.asarray(instance, dtype=bool)
        if binary.shape != shape:
            raise ValueError("Instance and weight-map shapes differ")
        if not binary.any():
            continue
        foreground |= binary
        distance = distance_transform_edt(~binary).astype(np.float32)
        second = np.minimum(second, np.maximum(first, distance))
        first = np.minimum(first, distance)
    bonus = strength * np.exp(-np.square(first + second) / (2 * sigma ** 2))
    return (1.0 + bonus * ~foreground).astype(np.float32)


def find_image_ids(train_dir: Path) -> list[str]:
    """Return valid image IDs in a stable order."""
    train_dir = Path(train_dir)
    ids = [
        folder.name
        for folder in train_dir.iterdir()
        if folder.is_dir() and any((folder / "images").glob("*.png"))
    ]
    if not ids:
        raise FileNotFoundError(f"No training images found under {train_dir.resolve()}")
    return sorted(ids)


def create_split(
    image_ids: Sequence[str], val_fraction: float = 0.2, seed: int = 42
) -> tuple[list[str], list[str]]:
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    shuffled = list(image_ids)
    random.Random(seed).shuffle(shuffled)
    val_count = max(1, round(len(shuffled) * val_fraction))
    return sorted(shuffled[val_count:]), sorted(shuffled[:val_count])


def save_split(path: Path, train_ids: Sequence[str], val_ids: Sequence[str], seed: int) -> None:
    """Save IDs so another model can use the identical split."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"seed": seed, "train": list(train_ids), "val": list(val_ids)}, indent=2),
        encoding="utf-8",
    )


class NucleiDataset(Dataset):
    """Load an RGB image and merge all of its instance masks into one mask."""

    def __init__(
        self,
        train_dir: Path,
        image_ids: Sequence[str],
        image_size: int = 256,
        augment: bool = False,
        cache: bool = False,
        augmentation: str = "flips",
        boundary_strength: float = 0.0,
        boundary_sigma: float = 2.0,
    ) -> None:
        self.train_dir = Path(train_dir)
        self.image_ids = list(image_ids)
        self.image_size = image_size
        self.augment = augment
        self.cache = cache
        if boundary_strength < 0 or boundary_sigma <= 0:
            raise ValueError("Invalid boundary weighting settings")
        self.boundary_strength = boundary_strength
        self.boundary_sigma = boundary_sigma
        if augmentation not in ("flips", "dihedral"):
            raise ValueError("Unknown augmentation policy")
        self.augmentation = augmentation
        self._cache = {}

    def __len__(self) -> int:
        return len(self.image_ids)

    def _load_arrays(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        image_id = self.image_ids[index]
        sample_dir = self.train_dir / image_id
        image_paths = list((sample_dir / "images").glob("*.png"))
        mask_paths = list((sample_dir / "masks").glob("*.png"))
        if len(image_paths) != 1:
            raise RuntimeError(f"Expected one image for {image_id}, found {len(image_paths)}")
        if not mask_paths:
            raise RuntimeError(f"No masks found for {image_id}")

        image = Image.open(image_paths[0]).convert("RGB")
        original_size = image.size
        combined_mask = np.zeros((original_size[1], original_size[0]), dtype=np.uint8)
        resized_instances = []
        for mask_path in sorted(mask_paths):
            mask = np.asarray(Image.open(mask_path).convert("L"))
            combined_mask |= (mask > 0).astype(np.uint8)
            if self.boundary_strength:
                resized = Image.fromarray((mask > 0).astype(np.uint8)).resize(
                    (self.image_size, self.image_size), resample=Image.Resampling.NEAREST)
                resized_instances.append(np.asarray(resized) > 0)

        output_size = (self.image_size, self.image_size)
        image = image.resize(output_size, resample=Image.Resampling.BILINEAR)
        mask_image = Image.fromarray(combined_mask * 255).resize(
            output_size, resample=Image.Resampling.NEAREST
        )

        image_array = np.asarray(image, dtype=np.float32) / 255.0
        mask_array = (np.asarray(mask_image) > 0).astype(np.float32)
        if self.boundary_strength:
            weights = separation_weights(resized_instances, mask_array.shape,
                                         self.boundary_strength, self.boundary_sigma)
            return image_array, mask_array, weights
        return image_array, mask_array

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index in self._cache:
            arrays = self._cache[index]
        else:
            arrays = self._load_arrays(index)
            if self.cache:
                self._cache[index] = arrays
        image_array, mask_array, *weight_arrays = arrays

        if self.augment:
            if random.random() < 0.5:
                image_array = np.flip(image_array, axis=1)
                mask_array = np.flip(mask_array, axis=1)
                weight_arrays = [np.flip(weight, axis=1) for weight in weight_arrays]
            if random.random() < 0.5:
                image_array = np.flip(image_array, axis=0)
                mask_array = np.flip(mask_array, axis=0)
                weight_arrays = [np.flip(weight, axis=0) for weight in weight_arrays]
            if self.augmentation == "dihedral":
                turns = random.randrange(4)
                image_array = np.rot90(image_array, turns)
                mask_array = np.rot90(mask_array, turns)
                weight_arrays = [np.rot90(weight, turns) for weight in weight_arrays]

        image_tensor = torch.from_numpy(image_array.copy()).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_array.copy()).unsqueeze(0)
        if weight_arrays:
            return image_tensor, mask_tensor, torch.from_numpy(weight_arrays[0].copy()).unsqueeze(0)
        return image_tensor, mask_tensor
