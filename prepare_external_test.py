"""Download official DSB stage-one test images and decode released RLE labels."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
from PIL import Image

from src.experiments import file_digest, validate_split

SOURCE = "https://data.broadinstitute.org/bbbc/BBBC038/"


def decode_rle(encoded, height, width):
    values = np.asarray([int(value) for value in encoded.split()], dtype=np.int64)
    if not len(values) or len(values) % 2:
        raise ValueError("Invalid run-length encoded mask")
    flat = np.zeros(height * width, dtype=np.uint8)
    for start, length in values.reshape(-1, 2):
        if start < 1 or length < 1 or start - 1 + length > len(flat):
            raise ValueError("Mask run exceeds image dimensions")
        flat[start - 1:start - 1 + length] = 255
    return flat.reshape((height, width), order="F")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/stage1_test"))
    parser.add_argument("--training-data-dir", type=Path, default=Path("data/stage1_train"))
    parser.add_argument("--training-split", type=Path, default=Path("experiments/shared_split.json"))
    parser.add_argument("--zip-file", type=Path)
    parser.add_argument("--solution-file", type=Path)
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = args.zip_file or args.data_dir.parent / "stage1_test.zip"
    solution_path = args.solution_file or args.data_dir.parent / "stage1_solution.csv"
    for path, filename in ((archive_path, "stage1_test.zip"), (solution_path, "stage1_solution.csv")):
        if not path.exists():
            urllib.request.urlretrieve(SOURCE + filename, path)
    with solution_path.open() as stream:
        rows = list(csv.DictReader(stream))
    ids = sorted({row["ImageId"] for row in rows})
    split = json.loads(args.training_split.read_text())
    split["external_test"] = ids
    validate_split(split)
    old_ids = set(split["train"] + split["val"] + split["test"])
    if old_ids.intersection(ids):
        raise ValueError("Official test IDs overlap the original project dataset")
    with zipfile.ZipFile(archive_path) as archive:
        image_paths = [name for name in archive.namelist() if "/images/" in name and name.endswith(".png")]
        if {name.split("/")[0] for name in image_paths} != set(ids):
            raise ValueError("Test images and ground-truth CSV have different image IDs")
        for name in image_paths:
            parts = Path(name).parts
            if len(parts) != 3 or parts[1] != "images" or parts[0] not in ids or parts[2] != parts[0] + ".png":
                raise ValueError("Unexpected archive member")
            destination = args.data_dir.joinpath(*parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(name))
    counts = {}
    for row in rows:
        if row["Usage"] not in ("Public", "Private"):
            raise ValueError(f"Unexpected test usage {row['Usage']!r}")
        image_id = row["ImageId"]
        height, width = int(row["Height"]), int(row["Width"])
        with Image.open(args.data_dir / image_id / "images" / f"{image_id}.png") as image:
            if image.size != (width, height):
                raise ValueError("RLE dimensions disagree with image dimensions")
        mask = decode_rle(row["EncodedPixels"], height, width)
        counts[image_id] = counts.get(image_id, 0) + 1
        mask_dir = args.data_dir / image_id / "masks"
        mask_dir.mkdir(exist_ok=True)
        Image.fromarray(mask).save(mask_dir / f"{counts[image_id]:04d}.png")

    def pixel_digest(path):
        with Image.open(path) as image:
            array = np.asarray(image.convert("RGB"))
        return hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()

    old_hashes = {pixel_digest(path) for path in args.training_data_dir.glob("*/images/*.png")}
    duplicates = [image_id for image_id in ids if pixel_digest(
        args.data_dir / image_id / "images" / f"{image_id}.png") in old_hashes]
    if duplicates:
        raise ValueError(f"Official test contains exact pixel duplicates: {duplicates}")
    manifest = {"source": "https://bbbc.broadinstitute.org/BBBC038", "license": "CC0 (BBBC038v1)",
                "images_url": SOURCE + "stage1_test.zip", "labels_url": SOURCE + "stage1_solution.csv",
                "images_zip_sha256": file_digest(archive_path), "labels_csv_sha256": file_digest(solution_path),
                "images": len(ids), "instances": len(rows), "ids": ids,
                "overlap_with_original_ids": 0, "exact_rgb_pixel_duplicates_with_original": duplicates,
                "purpose": "Final evaluation only; excluded from project training and model selection."}
    Path("experiments/external_test_split.json").write_text(json.dumps(split, indent=2))
    Path("experiments/external_test_source.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k != "ids"}, indent=2))


if __name__ == "__main__":
    main()
