"""Audit new external images without reading mask rasters; decode only after seal."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
from PIL import Image

from src.experiments import file_digest

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'data/independent_external_raw/dataset.zip'
DATA = ROOT / 'data/supplementary_external'
RESULTS = ROOT / 'results/supplementary_external'
AUDIT = RESULTS / 'source_audit.json'


def rgb_digest(array):
    return hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()


def perceptual_hash(array):
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    tiny = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype('float32')
    coefficients = cv2.dct(tiny)[:8, :8]
    bits = coefficients > np.median(coefficients.ravel()[1:])
    return np.packbits(bits).tobytes()


def audit():
    if AUDIT.exists():
        raise ValueError('Source cohort already fixed; do not overwrite the audit')
    RESULTS.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as archive:
        readme = archive.read('readme.txt').decode('utf8')
        assert 'CC0' in readme
        (ARCHIVE.parent / 'readme.txt').write_text(readme)
        members = set(archive.namelist())
        raw = sorted(n for n in members if n.startswith('rawimages/') and n.lower().endswith(('.tif', '.tiff')))
        assert raw
        prior_pixels = {}
        prior_hashes = []
        for location in ['data/stage1_train', 'data/stage1_test', 'data/pristine_stage2']:
            for p in sorted((ROOT / location).glob('*/images/*.png')):
                with Image.open(p) as source:
                    rgb = np.asarray(source.convert('RGB'))
                prior_pixels[rgb_digest(rgb)] = str(p.relative_to(ROOT))
                prior_hashes.append((str(p.relative_to(ROOT)), perceptual_hash(rgb)))
        chosen, excluded, candidates, seen = [], [], [], {}
        for name in raw:
            stem = Path(name).stem
            mask = f'groundtruth/{stem}.tif'
            if mask not in members:
                excluded.append({'source': name, 'reason': 'no paired released mask member'})
                continue
            with Image.open(io.BytesIO(archive.read(name))) as source:
                assert source.n_frames == 1
                # The declared pipeline converts to RGB without test-derived normalization.
                # Reject incompatible formats for technical review, rather than silently rescale.
                if source.mode not in ('L', 'RGB', 'RGBA'):
                    raise ValueError(f'Unexpected raw format requiring source review: {name} {source.mode}')
                rgb = np.asarray(source.convert('RGB'))
            digest = rgb_digest(rgb)
            if digest in prior_pixels or digest in seen:
                excluded.append({'source': name, 'reason': 'exact RGB duplicate',
                                 'duplicate_of': prior_pixels.get(digest, seen.get(digest))})
                continue
            current = perceptual_hash(rgb)
            for prior, phash in prior_hashes:
                distance = sum((a ^ b).bit_count() for a, b in zip(current, phash))
                if distance <= 6:
                    candidates.append({'source': name, 'prior': prior, 'phash_distance': distance})
            image_id = 'kromp_' + stem
            destination = DATA / image_id / 'images'
            destination.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb).save(destination / f'{image_id}.png')
            chosen.append({'image_id': image_id, 'source_image': name, 'source_mask': mask,
                           'height': rgb.shape[0], 'width': rgb.shape[1], 'rgb_sha256': digest,
                           'image_file_sha256': file_digest(destination / f'{image_id}.png')})
            seen[digest] = name
        document = {'audited_at_utc': datetime.now(timezone.utc).isoformat(),
                    'dataset': 'BioStudies S-BSST265; Kromp et al. 2020', 'license': 'CC0 (archive readme)',
                    'source': 'https://www.ebi.ac.uk/biostudies/studies/S-BSST265',
                    'download_url': 'http://ftp.ebi.ac.uk/biostudies/fire/S-BSST/265/S-BSST265/Files/dataset.zip',
                    'archive_sha256': file_digest(ARCHIVE), 'raw_members': len(raw),
                    'images': chosen, 'excluded': excluded, 'prior_images_checked': len(prior_hashes),
                    'near_duplicate_candidates': candidates, 'mask_rasters_decoded': False,
                    'selection': 'All paired raw images; exact duplicates excluded without model predictions.',
                    'limitations': 'External cohort; specimen-level independence is not proven by image hashes.'}
        AUDIT.write_text(json.dumps(document, indent=2))
        print(f'Audited {len(chosen)} images; {len(excluded)} exclusions; {len(candidates)} near-duplicate candidates. No mask raster read.')


def materialize(seal_path):
    source = json.loads(AUDIT.read_text())
    seal = json.loads(seal_path.read_text())
    assert not source['near_duplicate_candidates'], 'Resolve image-only overlap candidates before sealing'
    assert seal['source_audit_sha256'] == file_digest(AUDIT)
    assert source['archive_sha256'] == file_digest(ARCHIVE)
    for path, digest in seal.get('code_sha256', {}).items():
        assert file_digest(ROOT / path) == digest, f'Sealed evaluation code changed: {path}'
    expected = {(recipe, model, seed) for recipe in ('original', 'controlled')
                for model in ('unet', 'yolo') for seed in (42, 43, 44)}
    assert len(seal['models']) == 12
    assert {(m['recipe'], m['model'], m['seed']) for m in seal['models']} == expected
    for entry in seal['models']:
        assert file_digest(ROOT / entry['checkpoint']) == entry['checkpoint_sha256']
    access = RESULTS / 'annotation_access.json'
    with access.open('x') as stream:
        json.dump({'started_at_utc': datetime.now(timezone.utc).isoformat(),
                   'seal_sha256': file_digest(seal_path), 'purpose': 'one frozen external evaluation',
                   'status': 'running'}, stream, indent=2)
    counts = {}
    with zipfile.ZipFile(ARCHIVE) as archive:
        for entry in source['images']:
            image_id = entry['image_id']
            image_file = DATA / image_id / 'images' / f'{image_id}.png'
            assert file_digest(image_file) == entry['image_file_sha256']
            with Image.open(io.BytesIO(archive.read(entry['source_mask']))) as mask:
                labels = np.asarray(mask)
            if labels.ndim != 2 or labels.dtype.kind not in 'ui':
                raise ValueError('Released instance TIFF must contain unsigned/integer label IDs')
            assert labels.shape == (entry['height'], entry['width'])
            ids = np.unique(labels)
            ids = ids[ids > 0]
            destination = DATA / image_id / 'masks'
            destination.mkdir(exist_ok=True)
            for i, label in enumerate(ids, 1):
                Image.fromarray(((labels == label) * 255).astype('uint8')).save(destination / f'{i:04d}.png')
            counts[image_id] = len(ids)
    (RESULTS / 'annotation_counts.json').write_text(json.dumps(counts, indent=2))
    recorded = json.loads(access.read_text())
    recorded.update(status='completed', completed_at_utc=datetime.now(timezone.utc).isoformat(),
                    images=len(counts), nuclei=sum(counts.values()))
    access.write_text(json.dumps(recorded, indent=2))
    print(f'Decoded sealed annotations: {len(counts)} images, {sum(counts.values())} instances')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['audit', 'materialize'], required=True)
    parser.add_argument('--seal', type=Path)
    args = parser.parse_args()
    if args.phase == 'audit': audit()
    else:
        if args.seal is None: parser.error('--seal is required before accessing annotation rasters')
        materialize(args.seal)


if __name__ == '__main__':
    main()
