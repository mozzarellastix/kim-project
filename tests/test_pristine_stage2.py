import json

import pytest

from evaluate_pristine_stage2 import arm_test_access
from prepare_pristine_stage2 import scored_image_ids, verify_seal
from src.experiments import file_digest


def test_official_usage_selects_unique_scored_images_not_nucleus_rows():
    rows = [{"ImageId": "a" * 64, "Usage": "Private"},
            {"ImageId": "a" * 64, "Usage": "Private"},
            {"ImageId": "b" * 64, "Usage": "Ignored"},
            {"ImageId": "c" * 64, "Usage": "Public"}]
    assert scored_image_ids(rows) == ["a" * 64, "c" * 64]
    rows.append({"ImageId": "a" * 64, "Usage": "Ignored"})
    with pytest.raises(ValueError, match="Conflicting"):
        scored_image_ids(rows)


def test_once_only_test_access_ledger_prevents_accidental_repeated_inference(tmp_path):
    path = tmp_path / "access.json"
    arm_test_access(path, {"status": "started"})
    with pytest.raises(ValueError, match="already started"):
        arm_test_access(path, {"status": "started"})
    assert json.loads(path.read_text()) == {"status": "started"}


def test_selection_seal_rejects_changed_weights_before_label_decoding(tmp_path):
    audit = tmp_path / "audit.json"
    audit.write_text("{}")
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"frozen synthetic fixture")
    parameters = tmp_path / "parameters.json"
    parameters.write_text('{"threshold":0.5}')
    entry = {"checkpoint": str(checkpoint), "checkpoint_sha256": file_digest(checkpoint)}
    seal = {"source_audit_sha256": file_digest(audit),
            "unet": {"42": {**entry, "parameters_file": str(parameters), "parameters": {"threshold": 0.5}}},
            "yolo": {"42": entry}}
    verify_seal(seal, audit)
    checkpoint.write_bytes(b"changed fixture")
    with pytest.raises(ValueError, match="checkpoint changed"):
        verify_seal(seal, audit)
