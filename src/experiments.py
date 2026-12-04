"""Shared split validation and provenance for independent training runs."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path


def validate_split(split: dict, available_ids=None, require_test: bool = False) -> None:
    keys = ["train", "val"] + (["test"] if require_test or "test" in split else [])
    if "external_test" in split:
        keys.append("external_test")
    seen = set()
    for key in keys:
        ids = split.get(key)
        if not isinstance(ids, list) or not ids or any(not isinstance(i, str) for i in ids):
            raise ValueError(f"Split {key!r} must be a nonempty list of image IDs")
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise ValueError(f"Duplicate or overlapping IDs in split {key!r}")
        if available_ids is not None and set(ids) - set(available_ids):
            raise ValueError(f"Unknown image IDs in split {key!r}")
        seen.update(ids)


def split_digest(split: dict) -> str:
    partitions = {k: sorted(split[k]) for k in ("train", "val", "test") if k in split}
    return hashlib.sha256(json.dumps(partitions, sort_keys=True).encode()).hexdigest()


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_metadata(args, split: dict, device) -> dict:
    import torch

    versions = {}
    for package in ("torch", "torchvision", "ultralytics", "numpy", "scipy", "Pillow", "matplotlib"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    gpu_name = None
    if str(device) != "cpu" and torch.cuda.is_available():
        index = int(str(device)) if str(device).isdigit() else torch.device(device).index
        gpu_name = torch.cuda.get_device_name(index)
    return {
        "training_seed": args.seed,
        "split_seed": split.get("seed"),
        "split_sha256": split_digest(split),
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "python": platform.python_version(),
        "versions": versions,
        "device": str(device),
        "gpu": gpu_name,
        "training_complete": False,
    }
