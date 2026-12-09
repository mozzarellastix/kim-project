"""Seal and score original plus controlled pipelines on one new external cohort."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch
from ultralytics import YOLO

from src.controlled_evaluation import labels_to_masks, restore_masks, write_csv, summarize_rows, TIMING
from src.experiments import file_digest
from src.report_results import METRICS, seed_statistics
from src.unet.predict import load_model
from src.unet.evaluate_watershed import load_target_instances
from src.unet.watershed import watershed_instances, connected_component_instances

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results/supplementary_external'
OUTPUT = ROOT / 'outputs/supplementary_external'
DATA = ROOT / 'data/supplementary_external'
SEAL = RESULTS / 'selection_seal.json'
ACCESS = RESULTS / 'test_access.json'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, document):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(document, indent=2))
    temp.replace(path)


def seal():
    if SEAL.exists() or ACCESS.exists():
        raise ValueError('External selection already sealed/accessed; preserve it')
    audit = json.loads((RESULTS / 'source_audit.json').read_text())
    assert not audit['near_duplicate_candidates']
    assert not audit['mask_rasters_decoded']
    original = json.loads((ROOT / 'results/pristine_stage2/selection_seal.json').read_text())
    specs = []
    for recipe in ('original', 'controlled'):
        for seed in (42, 43, 44):
            for model in ('unet', 'yolo'):
                folder = ROOT / ('outputs/pristine_stage2' if recipe == 'original' else 'outputs/matched_resolution_256') / model / f'seed_{seed}'
                filename = ('best.pt' if model == 'unet' else 'train_run/weights/best.pt') if recipe == 'original' else ('final.pt' if model == 'unet' else 'train_run/weights/final.pt')
                checkpoint = folder / filename
                if recipe == 'original':
                    assert file_digest(checkpoint) == original[model][str(seed)]['checkpoint_sha256']
                    parameters = original['unet'][str(seed)]['parameters'] if model == 'unet' else {'confidence': .25, 'nms_iou': .50, 'max_det': 1000}
                else:
                    metadata = json.loads((folder / 'run_metadata.json').read_text())
                    assert metadata['training_complete'] and metadata['config']['epochs'] == 100
                    assert metadata['checkpoint_selection'] == 'fixed_final_epoch'
                    assert metadata['checkpoint_sha256'] == file_digest(checkpoint)
                    selection = json.loads((folder / 'postprocessing_selection.json').read_text())
                    assert selection['candidate_count'] == 45 and selection['selected_on'] == 'val'
                    assert selection['checkpoint_sha256'] == file_digest(checkpoint)
                    parameters = selection['parameters']
                specs.append({'recipe': recipe, 'model': model, 'seed': seed,
                              'checkpoint': str(checkpoint.relative_to(ROOT)), 'checkpoint_sha256': file_digest(checkpoint),
                              'image_size': 256 if recipe == 'controlled' else 128 if model == 'unet' else 640,
                              'resize_policy': 'square' if recipe == 'controlled' or model == 'unet' else 'native_letterbox',
                              'parameters': parameters})
    code = [Path(__file__).resolve(), ROOT / 'prepare_supplementary_external.py',
            ROOT / 'build_supplementary_figures.py',
            ROOT / 'src/controlled_evaluation.py', ROOT / 'src/yoloseg/metrics.py',
            ROOT / 'src/unet/watershed.py', ROOT / 'src/unet/predict.py']
    save_json(SEAL, {'sealed_at_utc': stamp(), 'models': specs,
                    'source_audit_sha256': file_digest(RESULTS / 'source_audit.json'),
                    'image_ids': [r['image_id'] for r in audit['images']],
                    'protocol_sha256': file_digest(ROOT / 'experiments/MATCHED_RESOLUTION_PROTOCOL.txt'),
                    'timing_protocol': TIMING, 'cohort': 'BioStudies S-BSST265, all 79 paired images',
                    'selection': 'All settings fixed before decoding external annotation rasters.',
                    'code_sha256': {str(p.relative_to(ROOT)): file_digest(p) for p in code}})
    print('Sealed all 12 checkpoints, preprocessing, calibration and external cohort. No masks decoded.')


def load_input(spec, root, image_id, device):
    path = root / image_id / 'images' / f'{image_id}.png'
    if spec['resize_policy'] == 'native_letterbox':
        return cv2.imread(str(path))
    size = spec['image_size']
    with Image.open(path) as source:
        rgb = source.convert('RGB').resize((size, size), Image.Resampling.BILINEAR)
    array = np.asarray(rgb, dtype='float32') / 255.
    return torch.from_numpy(array).permute(2, 0, 1).contiguous().unsqueeze(0).to(device)


def predict_yolo(model, spec, value, shape, device):
    params = spec['parameters']
    result = model.predict(value, imgsz=spec['image_size'], conf=params['confidence'],
                           iou=params['nms_iou'], max_det=1000, retina_masks=True,
                           device=str(device.index), half=False, verbose=False)[0]
    if result.masks is None:
        return np.zeros((0, *shape), dtype='uint8'), np.zeros(0)
    masks, keep = restore_masks(result.masks.data.cpu().numpy() > .5, shape)
    return masks, result.boxes.conf.cpu().numpy()[keep]


@torch.no_grad()
def evaluate_one(spec, ids):
    from src.yoloseg.metrics import evaluate_single_image
    device = torch.device('cuda:0')
    key = f"{spec['recipe']}/{spec['model']}/seed_{spec['seed']}"
    destination = OUTPUT / key
    destination.mkdir(parents=True, exist_ok=True)
    assert not (destination / 'metrics.json').exists(), 'Do not repeat an external evaluation'
    checkpoint = ROOT / spec['checkpoint']
    model = load_model(checkpoint, device)[0] if spec['model'] == 'unet' else YOLO(str(checkpoint))
    # Warmup uses a development image, not a final-test case.
    development_id = json.loads((ROOT / 'experiments/shared_split.json').read_text())['val'][0]
    value = load_input(spec, ROOT / 'data/stage1_train', development_id, device)
    for _ in range(5):
        if spec['model'] == 'unet': model(value)
        else: predict_yolo(model, spec, value, (256, 256), device)
    rows, cc_rows = [], []
    predictions = destination / 'predictions'
    predictions.mkdir(exist_ok=True)
    for image_id in ids:
        with Image.open(DATA / image_id / 'images' / f'{image_id}.png') as source:
            shape = source.height, source.width
        targets = load_target_instances(DATA / image_id)
        gt = np.stack(targets).astype('uint8') if targets else np.zeros((0, *shape), dtype='uint8')
        gt_fg = np.any(gt, axis=0)
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        value = load_input(spec, DATA, image_id, device)
        torch.cuda.synchronize(device)
        pre = time.perf_counter()
        if spec['model'] == 'unet':
            probability = torch.sigmoid(model(value))[0, 0].cpu().numpy()
            torch.cuda.synchronize(device)
            inferred = time.perf_counter()
            labels = watershed_instances(probability, **spec['parameters'])[0]
            masks = labels_to_masks(labels, shape)
            scores = np.ones(len(masks), dtype='float32')
        else:
            masks, scores = predict_yolo(model, spec, value, shape, device)
            inferred = None
        foreground = np.any(masks, axis=0)
        torch.cuda.synchronize(device)
        end = time.perf_counter()
        row = evaluate_single_image(masks, foreground, gt, gt_fg)
        row.update(image_id=image_id, preprocess_ms=(pre-start)*1000,
                   inference_ms=((inferred or end)-pre)*1000,
                   postprocess_ms=(end-inferred)*1000 if inferred else 0., time_ms=(end-start)*1000,
                   image_pixels=int(np.prod(shape)), nuclei_per_million_pixels=len(gt)/np.prod(shape)*1e6)
        rows.append(row)
        saved = {'packed_masks': np.packbits(masks, axis=2), 'mask_shape': masks.shape, 'confidence': scores}
        if spec['model'] == 'unet':
            t = time.perf_counter()
            cc = labels_to_masks(connected_component_instances(probability, threshold=spec['parameters']['threshold'],
                                                               min_size=spec['parameters']['min_size']), shape)
            cc_fg = np.any(cc, axis=0)
            cc_ms = (time.perf_counter()-t)*1000
            assert np.array_equal(cc_fg, foreground)
            other = evaluate_single_image(cc, cc_fg, gt, gt_fg)
            other.update(image_id=image_id, preprocess_ms=row['preprocess_ms'], inference_ms=row['inference_ms'],
                         postprocess_ms=cc_ms, time_ms=row['preprocess_ms']+row['inference_ms']+cc_ms,
                         image_pixels=row['image_pixels'], nuclei_per_million_pixels=row['nuclei_per_million_pixels'])
            cc_rows.append(other)
            saved.update(packed_cc_masks=np.packbits(cc, axis=2), cc_mask_shape=cc.shape)
        np.savez_compressed(predictions / f'{image_id}.npz', **saved)
    summary = summarize_rows(rows)
    summary.update(**spec, evaluation_split='independent_external', timing_protocol=TIMING,
                   timing_gpu=torch.cuda.get_device_name(device), evaluated_at_utc=stamp())
    if cc_rows:
        summary['connected_component_baseline'] = summarize_rows(cc_rows)
        write_csv(destination / 'connected_components_per_image.csv', cc_rows)
    write_csv(destination / 'per_image.csv', rows)
    save_json(destination / 'metrics.json', summary)
    del model
    torch.cuda.empty_cache()
    return summary


def summarize():
    assert json.loads(ACCESS.read_text())['status'] == 'completed'
    seal_document = json.loads(SEAL.read_text())
    values = {}
    for spec in seal_document['models']:
        key = f"{spec['recipe']}/{spec['model']}/seed_{spec['seed']}"
        record = json.loads((OUTPUT / key / 'metrics.json').read_text())
        csv_rows = __import__('csv').DictReader((OUTPUT / key / 'per_image.csv').open())
        assert [r['image_id'] for r in csv_rows] == seal_document['image_ids']
        assert record['checkpoint_sha256'] == spec['checkpoint_sha256']
        method = f"{spec['recipe']}_{'watershed' if spec['model']=='unet' else 'yolo'}"
        values.setdefault(method, []).append(record)
        if spec['model'] == 'unet':
            values.setdefault(f"{spec['recipe']}_connected_components", []).append(record['connected_component_baseline'])
    metrics = {**METRICS, 'mean_image_f1': 'Mean-image instance F1',
               'count_mae': 'Count MAE (nuclei/image)', 'count_bias': 'Count bias (nuclei/image)'}
    stats = {method: {key: seed_statistics(r[key] for r in records) for key in metrics} for method, records in values.items()}
    group_keys = ['f1', 'precision', 'recall', 'global_fnr', 'mean_merge_errors', 'mean_split_errors']
    group_stats = {method: {group: {key: seed_statistics(r['nuclei_count_groups'][group][key] for r in records)
                                    for key in group_keys} for group in ['low','high']}
                   for method, records in values.items()}
    results = {'cohort': 'BioStudies S-BSST265 independent external test',
               'images': len(seal_document['image_ids']), 'nuclei': sum(json.loads((RESULTS / 'annotation_counts.json').read_text()).values()),
               'seeds': [42,43,44], 'std_ddof': 1, 'methods': stats, 'count_groups': group_stats,
               'interpretation': 'Supplementary original-versus-controlled comparison on the SAME external cohort; do not mix with original stage-two scores.',
               'test_status': 'Evaluated after seal; now consumed, not available for tuning.'}
    save_json(RESULTS / 'summary.json', results)
    lines = ['SUPPLEMENTARY INDEPENDENT EXTERNAL RESULTS', results['interpretation'],
             f"{results['images']} images, {results['nuclei']} nuclei; mean +/- sample std, seeds 42,43,44.", '']
    for method, columns in stats.items():
        lines.append(method)
        for metric, label in metrics.items():
            s = columns[metric]
            lines.append(f"  {label}: {s['mean']:.4f} +/- {s['std']:.4f}")
    (RESULTS / 'main_results.txt').write_text('\n'.join(lines)+'\n')
    csv_rows = [{'method': method, 'metric': metric, 'mean': s['mean'], 'sample_std': s['std'],
                 **{f'seed_{seed}': value for seed,value in zip([42,43,44],s['values'])}}
                for method, columns in stats.items() for metric, s in columns.items()]
    write_csv(RESULTS / 'seed_summary.csv', csv_rows)
    group_rows = [{'method': method, 'count_group': group, 'metric': metric,
                   'mean': s['mean'], 'sample_std': s['std'],
                   **{f'seed_{seed}': value for seed,value in zip([42,43,44],s['values'])}}
                  for method, groups in group_stats.items() for group, columns in groups.items()
                  for metric,s in columns.items()]
    write_csv(RESULTS / 'count_group_summary.csv', group_rows)
    print('\n'.join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['seal', 'evaluate', 'summarize'], required=True)
    args = parser.parse_args()
    if args.phase == 'seal':
        seal()
        return
    if args.phase == 'summarize':
        summarize()
        return
    assert torch.cuda.get_device_name(0) == 'NVIDIA GeForce RTX 3060', \
        'Use CUDA_VISIBLE_DEVICES=1 so all external latency measurements use the RTX3060'
    sealed = json.loads(SEAL.read_text())
    assert file_digest(RESULTS / 'source_audit.json') == sealed['source_audit_sha256']
    assert json.loads((RESULTS / 'annotation_access.json').read_text())['status'] == 'completed', \
        'All annotations must be decoded successfully after sealing before scoring'
    for path, digest in sealed['code_sha256'].items(): assert file_digest(ROOT / path) == digest
    for spec in sealed['models']: assert file_digest(ROOT / spec['checkpoint']) == spec['checkpoint_sha256']
    ledger = {'started_at_utc': stamp(), 'seal_sha256': file_digest(SEAL), 'completed': [], 'status': 'running'}
    with ACCESS.open('x') as stream: json.dump(ledger, stream, indent=2)
    try:
        for spec in sealed['models']:
            key = f"{spec['recipe']}/{spec['model']}/seed_{spec['seed']}"
            print('Scoring frozen checkpoint:', key, flush=True)
            evaluate_one(spec, sealed['image_ids'])
            ledger['completed'].append(key)
            save_json(ACCESS, ledger)
        ledger.update(status='completed', completed_at_utc=stamp())
        save_json(ACCESS, ledger)
        summarize()
    except Exception as error:
        ledger.update(status='failed', failure=repr(error), failed_at_utc=stamp())
        save_json(ACCESS, ledger)
        raise


if __name__ == '__main__':
    main()
