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
    ) -> None:
        self.train_dir = Path(train_dir)
        self.image_ids = list(image_ids)
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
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
        for mask_path in mask_paths:
            mask = np.asarray(Image.open(mask_path).convert("L"))
            combined_mask |= (mask > 0).astype(np.uint8)

        output_size = (self.image_size, self.image_size)
        image = image.resize(output_size, resample=Image.Resampling.BILINEAR)
        mask_image = Image.fromarray(combined_mask * 255).resize(
            output_size, resample=Image.Resampling.NEAREST
        )

        image_array = np.asarray(image, dtype=np.float32) / 255.0
        mask_array = (np.asarray(mask_image) > 0).astype(np.float32)

        if self.augment:
            if random.random() < 0.5:
                image_array = np.flip(image_array, axis=1)
                mask_array = np.flip(mask_array, axis=1)
            if random.random() < 0.5:
                image_array = np.flip(image_array, axis=0)
                mask_array = np.flip(mask_array, axis=0)

        image_tensor = torch.from_numpy(image_array.copy()).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_array.copy()).unsqueeze(0)
        return image_tensor, mask_tensor
