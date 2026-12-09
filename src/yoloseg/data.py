"""Dataset loading, reproducible splitting, and YOLO polygon conversion for DSB2018."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image
from ..experiments import validate_split


def find_image_dirs(raw_dir: Path) -> dict[str, Path]:
    """Return mapping of image_id -> sample_dir in a stable sorted order."""
    raw_dir = Path(raw_dir)
    sample_dirs = sorted({p.parent.parent for p in raw_dir.rglob("images/*.png")})
    if not sample_dirs:
        raise FileNotFoundError(f"No DSB2018 images found under {raw_dir.resolve()}")
    return {d.name: d for d in sample_dirs}


def create_shared_splits(
    image_ids: Sequence[str],
    seed: int = 42,
    mode: str = "shared_unet",
    unet_split_path: Path | None = None,
) -> dict[str, list[str]]:
    """Create reproducible 80/10/10 (536/67/67) and 80/20 (536/134) splits.

    Modes:
    - 'shared_unet': Uses the exact same seed-42 shuffle as Silvia's `src/unet/data.py`
      (`random.Random(42).shuffle`), keeping the exact same 536 training images and
      splitting her 134 validation images into 67 val + 67 test (plus 'val_all_134'
      for direct 134-image comparison with `watershed_per_image.csv`).
    - 'legacy_numpy': Uses `np.random.RandomState(42)` from the original YoloSeg.ipynb.
    """
    sorted_ids = sorted(image_ids)

    if unet_split_path is not None:
        unet_split = json.loads(Path(unet_split_path).read_text(encoding="utf-8"))
        validate_split(unet_split, sorted_ids)
        if "test" in unet_split:
            return unet_split
        train_ids = list(unet_split["train"])
        heldout_ids = list(unet_split["val"])
        half = len(heldout_ids) // 2
        return {
            "seed": unet_split.get("seed", seed),
            "mode": "from_unet_split_json",
            "train": train_ids,
            "val": heldout_ids[:half],
            "test": heldout_ids[half:],
            "unet_val_134": heldout_ids,
        }

    if mode == "shared_unet":
        shuffled = list(sorted_ids)
        random.Random(seed).shuffle(shuffled)
        val_count = max(1, round(len(shuffled) * 0.2))  # 134 held-out images
        train_ids = sorted(shuffled[val_count:])        # 536 training images (matches U-Net)
        heldout_ids = sorted(shuffled[:val_count])      # 134 validation images (matches U-Net)
        half = len(heldout_ids) // 2                    # 67 val / 67 test (80/10/10 proposal split)
        return {
            "seed": seed,
            "mode": "shared_unet",
            "train": train_ids,
            "val": heldout_ids[:half],
            "test": heldout_ids[half:],
            "unet_val_134": heldout_ids,
        }
    elif mode == "legacy_numpy":
        rng = np.random.RandomState(seed)
        shuffled = list(sorted_ids)
        rng.shuffle(shuffled)
        n_train = int(round(0.80 * len(shuffled)))
        n_val = int(round(0.10 * len(shuffled)))
        train_ids = shuffled[:n_train]
        val_ids = shuffled[n_train : n_train + n_val]
        test_ids = shuffled[n_train + n_val :]
        return {
            "seed": seed,
            "mode": "legacy_numpy",
            "train": train_ids,
            "val": val_ids,
            "test": test_ids,
            "unet_val_134": val_ids + test_ids,
        }
    else:
        raise ValueError(f"Unknown split mode: {mode}")


def mask_to_yolo_polygon(mask_path: Path, img_w: int, img_h: int) -> str | None:
    """Convert a single binary nucleus PNG mask into a normalized YOLO polygon line."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if len(c) < 3:
        return None

    coords = c.reshape(-1, 2).astype(np.float32)
    coords[:, 0] = np.clip(coords[:, 0] / img_w, 0.0, 1.0)
    coords[:, 1] = np.clip(coords[:, 1] / img_h, 0.0, 1.0)

    flat_coords = " ".join(f"{v:.6f}" for v in coords.flatten())
    return f"0 {flat_coords}"


def build_yolo_dataset(
    id_to_path: dict[str, Path],
    splits: dict[str, list[str]],
    yolo_dir: Path,
    yaml_path: Path,
    clean: bool = True,
    square_size: int | None = None,
) -> dict[str, int]:
    """Convert DSB2018 masks into Ultralytics YOLOv8-Seg dataset format and write YAML."""
    yolo_dir = Path(yolo_dir)
    yaml_path = Path(yaml_path)
    if square_size is not None and square_size < 1:
        raise ValueError("Square size must be positive")
    if clean and yolo_dir.exists():
        shutil.rmtree(yolo_dir)

    subset_keys = ["train", "val", "test"]
    if "unet_val_134" in splits:
        subset_keys.append("unet_val_134")

    stats = {"total_nuclei": 0}
    for split_name in subset_keys:
        ids = splits[split_name]
        img_out_dir = yolo_dir / "images" / split_name
        lbl_out_dir = yolo_dir / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        split_nuclei = 0
        for img_id in ids:
            sample_dir = id_to_path[img_id]
            img_file = sample_dir / "images" / f"{img_id}.png"
            mask_files = sorted((sample_dir / "masks").glob("*.png"))

            img = cv2.imread(str(img_file))
            if img is None:
                continue
            h, w = img.shape[:2]
            if square_size is None:
                shutil.copy(img_file, img_out_dir / f"{img_id}.png")
            else:
                # Same RGB conversion and PIL bilinear square resize as U-Net.
                # Normalized polygon coordinates are invariant under this warp.
                with Image.open(img_file) as source:
                    source.convert("RGB").resize(
                        (square_size, square_size), Image.Resampling.BILINEAR
                    ).save(img_out_dir / f"{img_id}.png")

            lines = [mask_to_yolo_polygon(mf, w, h) for mf in mask_files]
            lines = [line for line in lines if line]
            split_nuclei += len(lines)

            (lbl_out_dir / f"{img_id}.txt").write_text("\n".join(lines), encoding="utf-8")

        stats[f"{split_name}_images"] = len(ids)
        stats[f"{split_name}_nuclei"] = split_nuclei
        if split_name in ("train", "val", "test"):
            stats["total_nuclei"] += split_nuclei

    yaml_content = (
        f"path: {yolo_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"names:\n"
        f"  0: nucleus\n"
    )
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml_content, encoding="utf-8")
    return stats


def load_gt_instances(
    sample_dir: Path, target_size: tuple[int, int] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Load ground-truth per-nucleus binary masks (N, H, W) and combined foreground mask (H, W)."""
    sample_dir = Path(sample_dir)
    img_paths = list((sample_dir / "images").glob("*.png"))
    if not img_paths:
        raise FileNotFoundError(f"No image found in {sample_dir}")
    img = cv2.imread(str(img_paths[0]))
    h, w = img.shape[:2]
    if target_size is not None:
        h, w = target_size

    mask_files = sorted((sample_dir / "masks").glob("*.png"))
    instances = []
    for mf in mask_files:
        m = cv2.imread(str(mf), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        if target_size is not None and m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        binary = (m > 127).astype(np.uint8)
        if binary.sum() > 0:
            instances.append(binary)

    if not instances:
        return np.zeros((0, h, w), dtype=np.uint8), np.zeros((h, w), dtype=np.uint8)

    inst_arr = np.stack(instances, axis=0)
    fg_mask = (inst_arr.sum(axis=0) > 0).astype(np.uint8)
    return inst_arr, fg_mask
