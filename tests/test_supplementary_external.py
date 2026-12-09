import io
import json
import zipfile

import numpy as np
from PIL import Image
import pytest

import prepare_supplementary_external as preparation
from src.experiments import file_digest


def configure(tmp_path, monkeypatch):
    raw = tmp_path / 'raw'
    raw.mkdir()
    archive = raw / 'dataset.zip'
    image_bytes = io.BytesIO()
    Image.fromarray(np.arange(12*12, dtype='uint8').reshape(12, 12)).save(image_bytes, format='TIFF')
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr('readme.txt', 'Synthetic test fixture; CC0')
        z.writestr('rawimages/sample.tif', image_bytes.getvalue())
        # Deliberately not a valid image: audit must not attempt to decode it.
        z.writestr('groundtruth/sample.tif', b'annotation raster must remain sealed')
    for name, value in [('ROOT', tmp_path), ('ARCHIVE', archive), ('DATA', tmp_path/'data'),
                        ('RESULTS', tmp_path/'results'), ('AUDIT', tmp_path/'results/source_audit.json')]:
        monkeypatch.setattr(preparation, name, value)
    return archive


def test_source_audit_reads_images_but_never_annotation_rasters(tmp_path, monkeypatch):
    configure(tmp_path, monkeypatch)
    actual_read = zipfile.ZipFile.read
    accessed = []
    def guarded_read(self, name, *args, **kwargs):
        accessed.append(name)
        assert not str(name).startswith('groundtruth/')
        return actual_read(self, name, *args, **kwargs)
    monkeypatch.setattr(zipfile.ZipFile, 'read', guarded_read)
    preparation.audit()
    result = json.loads(preparation.AUDIT.read_text())
    assert len(result['images']) == 1
    assert not result['mask_rasters_decoded']
    assert not list(preparation.DATA.rglob('masks'))
    assert 'rawimages/sample.tif' in accessed


def test_annotation_decode_requires_all_twelve_model_selections(tmp_path, monkeypatch):
    archive = configure(tmp_path, monkeypatch)
    preparation.audit()
    seal = tmp_path / 'seal.json'
    seal.write_text(json.dumps({'source_audit_sha256': file_digest(preparation.AUDIT), 'models': []}))
    with pytest.raises(AssertionError):
        preparation.materialize(seal)
    assert not (preparation.RESULTS/'annotation_access.json').exists()
    assert not list(preparation.DATA.rglob('masks'))
