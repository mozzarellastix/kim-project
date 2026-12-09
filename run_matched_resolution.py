"""Supplementary shared-condition comparison; training/validation only."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

from src.experiments import file_digest, split_digest, validate_split
from src.report_results import METRICS, seed_statistics

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'outputs/matched_resolution_256'
RESULTS = ROOT / 'results/matched_resolution_256'
SEEDS = (42, 43, 44)


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def summarize(split):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    records = {m: [] for m in ('connected_components', 'watershed', 'yolo')}
    provenance = []
    ids = split['val']
    for seed in SEEDS:
        for model in ('unet', 'yolo'):
            folder = OUTPUT / model / f'seed_{seed}'
            filename = 'watershed_metrics.json' if model == 'unet' else 'yoloseg_metrics.json'
            record = json.loads((folder / 'val' / filename).read_text())
            assert record['evaluation_split'] == 'val'
            assert record['training_seed'] == seed
            assert record['split_sha256'] == split_digest(split)
            meta = json.loads((folder / 'run_metadata.json').read_text())
            checkpoint = folder / ('final.pt' if model == 'unet' else 'train_run/weights/final.pt')
            assert meta['training_complete']
            assert file_digest(checkpoint) == record['checkpoint_sha256']
            csv_name = 'watershed_per_image.csv' if model == 'unet' else 'yoloseg_per_image.csv'
            rows = list(csv.DictReader((folder / 'val' / csv_name).open()))
            assert [r['image_id'] for r in rows] == ids
            targets = [record]
            if model == 'unet':
                cc = record['connected_component_baseline']
                targets.append(cc)
                cc_rows = list(csv.DictReader((folder / 'val/connected_components_per_image.csv').open()))
                row_sets = [rows, cc_rows]
                methods = ['watershed', 'connected_components']
            else:
                row_sets, methods = [rows], ['yolo']
            for method, target, per_image in zip(methods, targets, row_sets):
                differences = np.array([int(r['predicted_instances']) - int(r['target_instances']) for r in per_image])
                target['count_mae'] = float(np.mean(abs(differences)))
                target['count_bias'] = float(np.mean(differences))
                records[method].append(target)
            provenance.append({'model': model, 'seed': seed, 'metadata': meta,
                               'checkpoint_sha256': file_digest(checkpoint)})
    metrics = {**METRICS, 'mean_image_f1': 'Mean-image F1',
               'count_mae': 'Count MAE (nuclei/image)', 'count_bias': 'Count bias (nuclei/image)'}
    stats = {m: {key: seed_statistics(r[key] for r in rows) for key in metrics}
             for m, rows in records.items()}
    summary = {'evaluation_split': 'val', 'validation_images': len(ids), 'test_evaluated': False,
               'interpretation': 'Exploratory validation only; independent final test pending.',
               'input_size': 256, 'input_resize_policy': 'PIL_bilinear_square',
               'seeds': list(SEEDS), 'std_ddof': 1, 'methods': stats}
    write_json(RESULTS / 'validation_summary.json', summary)
    write_json(RESULTS / 'run_provenance.json', provenance)
    with (RESULTS / 'validation_summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['method', 'metric', 'mean', 'sample_std', 'seed_42', 'seed_43', 'seed_44'])
        for method, values in stats.items():
            for key, s in values.items():
                writer.writerow([method, key, s['mean'], s['std'], *s['values']])
    lines = ['MATCHED 256 x 256 INPUTS -- VALIDATION ONLY',
             '536 training / 67 validation; three seeds; mean +/- sample std.',
             'No old test evaluated. Independent final test pending.',
             'Supplementary experiment; original study and its research questions retained.',
             'Both scratch; 100 epochs; batch 8; shared AdamW/schedule/flips;',
             'fixed final checkpoint and 45 validation calibration candidates each.',
             'Native architectures/objectives differ; this is not best-achievable tuning.', '']
    for key, label in metrics.items():
        lines.append(label + ': ' + '; '.join(f"{m} {stats[m][key]['mean']:.4f} +/- {stats[m][key]['std']:.4f}" for m in stats))
    (RESULTS / 'validation_results.txt').write_text('\n'.join(lines) + '\n')
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    for ax, key, label in zip(axes, ['mean_fg_dice', 'f1', 'median_time_ms'], ['Foreground Dice', 'Pooled instance F1', 'Median latency (ms/image)']):
        ax.bar(['U-Net + CC', 'U-Net + WS', 'YOLO'], [stats[m][key]['mean'] for m in stats],
               yerr=[stats[m][key]['std'] for m in stats], capsize=4)
        ax.set_ylabel(label)
        if key != 'median_time_ms': ax.set_ylim(0, 1)
    fig.suptitle('Exploratory validation: matched 256 × 256 inputs; 3 seeds')
    fig.savefig(RESULTS / 'validation_comparison.png', dpi=180)
    plt.close(fig)
    print('\n'.join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['all', 'train', 'validate', 'summarize'], default='all')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    split_file = ROOT / 'experiments/shared_split.json'
    split = json.loads(split_file.read_text())
    validate_split(split, require_test=True)
    protocol = ROOT / 'experiments/MATCHED_RESOLUTION_PROTOCOL.txt'
    inputs_path = OUTPUT / 'study_inputs.json'
    if inputs_path.exists():
        frozen = json.loads(inputs_path.read_text())
        assert frozen['protocol_sha256'] == file_digest(protocol), 'Protocol changed'
        assert frozen['split_sha256'] == split_digest(split), 'Split changed'
        for path, digest in frozen['code_sha256'].items():
            assert file_digest(ROOT / path) == digest, f'Code changed: {path}'
    else:
        protected = []
        for folder in ['results/pristine_stage2', 'results/three_seed', 'results/unet_final_comparison', 'reports']:
            protected.extend(p for p in (ROOT / folder).rglob('*') if p.is_file())
        protected.extend(p for p in (ROOT / 'outputs/pristine_stage2').rglob('*.pt'))
        protected.append(ROOT / 'experiments/pristine_stage2_test_access.json')
        code = sorted((ROOT / 'src').rglob('*.py')) + [ROOT / 'evaluate_yoloseg.py', Path(__file__).resolve()]
        frozen = {'created_at_utc': datetime.now(timezone.utc).isoformat(),
                  'protocol_sha256': file_digest(protocol), 'split_sha256': split_digest(split),
                  'preserved_files': {str(p.relative_to(ROOT)): file_digest(p) for p in sorted(set(protected))},
                  'code_sha256': {str(p.relative_to(ROOT)): file_digest(p) for p in code}}
        write_json(inputs_path, frozen)
    (RESULTS / 'protocol.txt').write_bytes(protocol.read_bytes())
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg',
               MPLCONFIGDIR='/tmp/kim-matched-resolution-mpl', PYTHONUNBUFFERED='1')

    def run(command, log):
        print('Running:', ' '.join(map(str, command)), flush=True)
        with log.open('x') as stream:
            subprocess.run([sys.executable, '-B', *map(str, command)], check=True, cwd=ROOT,
                           env=env, stdout=stream, stderr=subprocess.STDOUT)

    progress = []
    for seed in SEEDS:
        for model in ('unet', 'yolo'):
            folder = OUTPUT / model / f'seed_{seed}'
            folder.mkdir(parents=True, exist_ok=True)
            metadata_path = folder / 'run_metadata.json'
            if args.phase in ('all', 'train') and not metadata_path.exists():
                common = ['--data-dir', ROOT / 'data/stage1_train', '--split-file', split_file,
                          '--output-dir', folder, '--seed', seed]
                if model == 'unet':
                    command = ['-m', 'src.unet.train', *common, '--epochs', 100, '--batch-size', 8,
                               '--image-size', 256, '--base-channels', 20, '--learning-rate', .001,
                               '--weight-decay', .01, '--augmentation', 'flips', '--cache-data',
                               '--controlled-training', '--device', 'cuda']
                else:
                    command = ['-m', 'src.yoloseg.train', *common, '--epochs', 100, '--imgsz', 256,
                               '--square-resize', '--controlled-training', '--batch', 8,
                               '--workers', 4, '--device', '0', '--weights', 'yolov8n-seg.yaml',
                               '--yolo-dir', folder / 'dataset']
                run(command, folder / 'training.log')
            if args.phase in ('all', 'train', 'validate'):
                metadata = json.loads(metadata_path.read_text())
                assert metadata['training_complete'], f'Incomplete run; inspect {folder}/training.log'
                assert metadata['split_sha256'] == split_digest(split)
                assert metadata['training_seed'] == seed
                assert metadata['config'].get('image_size', metadata['config'].get('imgsz')) == 256
                assert metadata['checkpoint_selection'] == 'fixed_final_epoch'
                assert metadata['config']['epochs'] == 100
            if args.phase in ('all', 'validate'):
                destination = folder / 'val'
                destination.mkdir(exist_ok=True)
                if model == 'unet':
                    metric_path = destination / 'watershed_metrics.json'
                else:
                    (destination / 'split.json').write_bytes(split_file.read_bytes())
                    metric_path = destination / 'yoloseg_metrics.json'
                command = ['-m', 'src.controlled_evaluation', '--model', model, '--folder', folder,
                           '--data-dir', ROOT / 'data/stage1_train', '--split-file', split_file]
                if not metric_path.exists(): run(command, folder / 'validation.log')
            progress.append({'model': model, 'seed': seed, 'training_complete': True,
                             'validation_complete': (folder / 'val' / ('watershed_metrics.json' if model == 'unet' else 'yoloseg_metrics.json')).exists()})
            write_json(RESULTS / 'progress.json', {'runs': progress, 'test_evaluated': False})
    if args.phase in ('all', 'summarize'): summarize(split)
    for path, digest in frozen['preserved_files'].items():
        assert file_digest(ROOT / path) == digest, f'Previous artifact changed: {path}'
    write_json(RESULTS / 'integrity_check.json', {'preserved_files_verified': len(frozen['preserved_files']),
               'verified_at_utc': datetime.now(timezone.utc).isoformat(), 'test_evaluated': False})
    print('Previous evidence unchanged; no test set evaluated.', flush=True)


if __name__ == '__main__':
    main()
