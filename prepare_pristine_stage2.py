"""Audit unused DSB stage-two images, then unseal labels after model selection."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile

import numpy as np
from PIL import Image

from prepare_external_test import decode_rle
from src.experiments import file_digest, validate_split

BASE = "https://data.broadinstitute.org/bbbc/BBBC038/"


def scored_image_ids(rows):
    statuses = {}
    for row in rows:
        usage = row["Usage"].strip()
        if usage not in ("Private", "Public", "Ignored"):
            raise ValueError(f"Unknown official Usage value: {usage}")
        image_id = row["ImageId"]
        if len(image_id) != 64 or any(c not in "0123456789abcdef" for c in image_id):
            raise ValueError("Unexpected image ID")
        if image_id in statuses and statuses[image_id] != usage:
            raise ValueError("Conflicting official scoring status")
        statuses[image_id] = usage
    return sorted(i for i, usage in statuses.items() if usage != "Ignored")


def pixel_digest(path):
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"))
    return hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()


def verify_seal(seal, audit_path):
    if seal["source_audit_sha256"] != file_digest(audit_path):
        raise ValueError("Source audit differs from the model-selection seal")
    for model in ("unet", "yolo"):
        for entry in seal[model].values():
            if file_digest(Path(entry["checkpoint"])) != entry["checkpoint_sha256"]:
                raise ValueError("A sealed model checkpoint changed")
            if model == "unet" and json.loads(Path(entry["parameters_file"]).read_text()) != entry["parameters"]:
                raise ValueError("Sealed watershed parameters changed")


def audit(args):
    rows = list(csv.DictReader(args.labels_file.open()))
    ids = scored_image_ids(rows)
    previous = json.loads(Path("experiments/external_test_split.json").read_text())
    prior_ids = set(previous["train"] + previous["val"] + previous["test"] + previous["external_test"])
    for base in (Path("outputs"), Path("results"), Path("/home/silvia/old-kim-project/outputs")):
        for path in base.rglob("*_per_image.csv"):
            if "pristine_stage2" in path.parts:
                continue
            with path.open() as stream:
                prior_ids.update(row["image_id"] for row in csv.DictReader(stream) if row.get("image_id"))
    prior_pixels = set()
    for root in (Path("data/stage1_train"), Path("data/stage1_test")):
        prior_pixels.update(pixel_digest(path) for path in root.glob("*/images/*.png"))
    kept, excluded, image_hashes, new_pixels = [], {}, {}, {}
    archive = None
    if not args.images_dir.is_dir():
        archive_path = args.labels_file.parent / "stage2_test_final.zip"
        if not archive_path.exists():
            urllib.request.urlretrieve(BASE + "stage2_test_final.zip", archive_path)
        archive = zipfile.ZipFile(archive_path)
    try:
        for image_id in ids:
            if image_id in prior_ids:
                excluded[image_id] = "previously used image ID"
                continue
            destination = args.data_dir / image_id / "images" / f"{image_id}.png"
            destination.parent.mkdir(parents=True, exist_ok=True)
            if archive is None:
                source = args.images_dir / image_id / "images" / f"{image_id}.png"
                shutil.copyfile(source, destination)
            else:
                destination.write_bytes(archive.read(f"{image_id}/images/{image_id}.png"))
            digest = pixel_digest(destination)
            if digest in prior_pixels:
                excluded[image_id] = "exact RGB duplicate of prior development/test image"
                continue
            if digest in new_pixels:
                excluded[image_id] = f"duplicate within final cohort of {new_pixels[digest]}"
                continue
            new_pixels[digest] = image_id
            kept.append(image_id)
            image_hashes[image_id] = file_digest(destination)
    finally:
        if archive is not None:
            archive.close()
    if len(kept) < 3:
        raise ValueError("Too few unused scored images remain")
    split = json.loads(Path("experiments/shared_split.json").read_text())
    split.update(external_test=kept, final_test_key="external_test", dataset_name="DSB2018 official stage-two scored test",
                 prior_test_keys="test is the historical stage-one internal subset; external_test is the NEW final test")
    validate_split(split, require_test=True)
    args.split_file.write_text(json.dumps(split, indent=2))
    source = {"audited_at_utc": datetime.now(timezone.utc).isoformat(),
              "source": "https://bbbc.broadinstitute.org/BBBC038", "license": "CC0 (BBBC038v1)",
              "images_source": str(args.images_dir), "images_url": BASE + "stage2_test_final.zip",
              "labels_url": BASE + "stage2_solution_final.csv", "labels_file": str(args.labels_file),
              "labels_csv_sha256": file_digest(args.labels_file), "official_scored_images": len(ids),
              "official_ignored_images": len({row["ImageId"] for row in rows if row["Usage"] == "Ignored"}),
              "images": len(kept), "ids": kept, "excluded_images": excluded, "image_file_sha256": image_hashes,
              "prior_image_ids_checked": len(prior_ids), "labels_materialized_at_audit": False,
              "prior_usage_audit": "Old notebook only declares stage-two path; no recorded stage-two scoring or stage-two labels found before this run.",
              "scope": "No recorded project exposure; unknown human viewing or patient-level independence is not established.",
              "distribution": "Stage two contains experimental conditions absent from stage one; report external generalization."}
    args.audit_file.write_text(json.dumps(source, indent=2))
    print(f"Audited {len(ids)} scored images: {len(kept)} unused, {len(excluded)} excluded; labels remain unmaterialized.")


def materialize(args):
    if args.selection_seal is None:
        raise ValueError("A frozen model-selection seal is required before decoding final labels")
    seal = json.loads(args.selection_seal.read_text())
    verify_seal(seal, args.audit_file)
    source = json.loads(args.audit_file.read_text())
    if file_digest(args.labels_file) != source["labels_csv_sha256"]:
        raise ValueError("Official label CSV changed after the source audit")
    counts = {image_id: 0 for image_id in source["ids"]}
    mask_hashes = {}
    for row in csv.DictReader(args.labels_file.open()):
        image_id = row["ImageId"]
        if image_id not in counts:
            continue
        if not row["EncodedPixels"].strip():
            continue
        height, width = int(row["Height"]), int(row["Width"])
        image_file = args.data_dir / image_id / "images" / f"{image_id}.png"
        if file_digest(image_file) != source["image_file_sha256"][image_id]:
            raise ValueError("Audited image changed")
        with Image.open(image_file) as image:
            if image.size != (width, height):
                raise ValueError("Image dimensions disagree with official RLE labels")
        mask = decode_rle(row["EncodedPixels"], height, width)
        counts[image_id] += 1
        path = args.data_dir / image_id / "masks" / f"{counts[image_id]:04d}.png"
        path.parent.mkdir(exist_ok=True)
        Image.fromarray(mask).save(path)
        mask_hashes[str(path)] = file_digest(path)
    if any(count == 0 for count in counts.values()):
        raise ValueError("An official scored image has no masks; inspect annotation-format compatibility before prediction")
    destination = args.data_dir / "materialization.json"
    destination.write_text(json.dumps({"materialized_at_utc": datetime.now(timezone.utc).isoformat(),
                                      "selection_seal_sha256": file_digest(args.selection_seal),
                                      "source_audit_sha256": file_digest(args.audit_file),
                                      "images": len(counts), "instances": sum(counts.values()),
                                      "instances_per_image": counts, "mask_file_sha256": mask_hashes}, indent=2))
    print(f"Materialized sealed final labels: {len(counts)} images, {sum(counts.values())} nuclei.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("audit", "materialize"), required=True)
    parser.add_argument("--images-dir", type=Path, default=Path("../old-kim-project/data/stage2_test_final"))
    parser.add_argument("--labels-file", type=Path, default=Path("data/stage2_raw/stage2_solution_final.csv"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/pristine_stage2"))
    parser.add_argument("--audit-file", type=Path, default=Path("experiments/pristine_stage2_source.json"))
    parser.add_argument("--split-file", type=Path, default=Path("experiments/pristine_stage2_split.json"))
    parser.add_argument("--selection-seal", type=Path)
    args = parser.parse_args()
    if not args.labels_file.exists():
        args.labels_file.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BASE + "stage2_solution_final.csv", args.labels_file)
    if args.phase == "audit":
        if args.audit_file.exists():
            existing = json.loads(args.audit_file.read_text())
            if file_digest(args.labels_file) != existing["labels_csv_sha256"]:
                raise ValueError("Label source changed after audit")
            print("Preserving the existing source audit.")
        else:
            audit(args)
    else:
        materialize(args)


if __name__ == "__main__":
    main()
