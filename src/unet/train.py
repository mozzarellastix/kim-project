"""Command-line training entry point for the U-Net baseline."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .data import NucleiDataset, create_split, find_image_ids, save_split
from .metrics import BCEDiceLoss, segmentation_scores
from .model import UNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train U-Net for binary nuclei segmentation")
    parser.add_argument("--data-dir", type=Path, default=Path("data/stage1_train"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/unet"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument(
        "--split-file",
        type=Path,
        default=None,
        help="Optional JSON containing explicit train/val/test image IDs",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None, help="Use only N images for a quick test")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def run_epoch(
    model: UNet,
    loader: DataLoader,
    loss_function: BCEDiceLoss,
    device: torch.device,
    threshold: float,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "dice": 0.0, "iou": 0.0}
    samples = 0

    for images, masks in tqdm(loader, leave=False, desc="train" if training else "validate"):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = loss_function(logits, masks)
            if training:
                loss.backward()
                optimizer.step()

        dice, iou = segmentation_scores(logits, masks, threshold)
        batch_size = images.shape[0]
        totals["loss"] += loss.item() * batch_size
        totals["dice"] += dice * batch_size
        totals["iou"] += iou * batch_size
        samples += batch_size

    return {name: value / samples for name, value in totals.items()}


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = choose_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    image_ids = find_image_ids(args.data_dir)
    if args.split_file is not None:
        if args.limit is not None:
            raise ValueError("--limit cannot be combined with --split-file")
        split = json.loads(args.split_file.read_text(encoding="utf-8"))
        train_ids = list(split["train"])
        val_ids = list(split["val"])
        unknown = (set(train_ids) | set(val_ids)) - set(image_ids)
        if unknown:
            raise ValueError(f"Split file contains {len(unknown)} unknown image IDs")
        (args.output_dir / "split.json").write_text(
            json.dumps(split, indent=2), encoding="utf-8"
        )
    elif args.limit is not None:
        if args.limit < 2:
            raise ValueError("--limit must be at least 2")
        image_ids = image_ids[: args.limit]
        train_ids, val_ids = create_split(image_ids, args.val_fraction, args.seed)
        save_split(args.output_dir / "split.json", train_ids, val_ids, args.seed)
    else:
        train_ids, val_ids = create_split(image_ids, args.val_fraction, args.seed)
        save_split(args.output_dir / "split.json", train_ids, val_ids, args.seed)
    if args.limit is not None:
        if args.limit < 2:
            raise ValueError("--limit must be at least 2")
        image_ids = image_ids[: args.limit]
    train_ids, val_ids = create_split(image_ids, args.val_fraction, args.seed)
    save_split(args.output_dir / "split.json", train_ids, val_ids, args.seed)

    train_dataset = NucleiDataset(args.data_dir, train_ids, args.image_size, augment=True)
    val_dataset = NucleiDataset(args.data_dir, val_ids, args.image_size, augment=False)
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=pin_memory,
    )

    model = UNet(base_channels=args.base_channels).to(device)
    loss_function = BCEDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=0.5)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Device: {device} | train: {len(train_ids)} | val: {len(val_ids)}")
    print(f"Parameters: {parameter_count:,}")

    history: list[dict[str, float | int]] = []
    best_dice = -1.0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, loss_function, device, args.threshold, optimizer
        )
        val_metrics = run_epoch(model, val_loader, loss_function, device, args.threshold)
        scheduler.step(val_metrics["dice"])
        row: dict[str, float | int] = {"epoch": epoch}
        row.update({f"train_{key}": value for key, value in train_metrics.items()})
        row.update({f"val_{key}": value for key, value in val_metrics.items()})
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"loss {train_metrics['loss']:.4f}/{val_metrics['loss']:.4f} | "
            f"Dice {train_metrics['dice']:.4f}/{val_metrics['dice']:.4f} | "
            f"IoU {train_metrics['iou']:.4f}/{val_metrics['iou']:.4f}"
        )

        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "image_size": args.image_size,
                    "base_channels": args.base_channels,
                    "threshold": args.threshold,
                    "epoch": epoch,
                    "val_dice": best_dice,
                },
                args.output_dir / "best.pt",
            )

        with (args.output_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)

    elapsed = time.perf_counter() - started
    print(f"Finished in {elapsed / 60:.1f} minutes. Best validation Dice: {best_dice:.4f}")
    print(f"Saved results to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
