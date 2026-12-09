"""Complete two predeclared, three-seed boundary-loss experiments on validation."""

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from run_unet_improvements import SEEDS, METRICS, accept_candidate, evidence, summarize_rows
from src.experiments import file_digest, split_digest, validate_split
from src.report_results import seed_statistics


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'outputs/unet_boundary_study'
RESULTS = ROOT / 'results/unet_boundary_study'
PROTOCOL = ROOT / 'experiments/UNET_BOUNDARY_PROTOCOL.txt'


def main():
    split_path = ROOT / 'experiments/shared_split.json'
    split = json.loads(split_path.read_text())
    validate_split(split, require_test=True)
    manifest_path = ROOT / 'results/unet_postprocessing/selected_model.json'
    manifest = json.loads(manifest_path.read_text())
    baseline = ROOT / manifest['directory']
    original = evidence(baseline, split)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    protected = [*baseline.rglob('*.pt'), *baseline.rglob('*.json'), *baseline.rglob('*.csv')]
    for folder in ('results/pristine_stage2', 'results/three_seed', 'results/unet_final_comparison'):
        protected.extend(path for path in (ROOT / folder).rglob('*') if path.is_file())
    protected.append(ROOT / 'experiments/pristine_stage2_test_access.json')
    protected_hashes = {str(path.relative_to(ROOT)): file_digest(path) for path in sorted(set(protected))}
    frozen = {'protocol_sha256': file_digest(PROTOCOL), 'split_sha256': split_digest(split),
              'manifest_sha256': file_digest(manifest_path), 'preserved_files': protected_hashes,
              'code_sha256': {str(path.relative_to(ROOT)): file_digest(path) for path in
                             [ROOT / 'src/unet/data.py', ROOT / 'src/unet/metrics.py',
                              ROOT / 'src/unet/train.py', Path(__file__).resolve()]}}
    freeze_path = OUTPUT / 'study_inputs.json'
    if freeze_path.exists() and json.loads(freeze_path.read_text()) != frozen:
        raise ValueError('Study inputs changed; existing experiment cannot be silently reused')
    freeze_path.write_text(json.dumps(frozen, indent=2))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')
    trials = [{'trial': 'baseline', 'directory': str(baseline.relative_to(ROOT)),
               'metrics': summarize_rows(original), 'accepted': True}]
    all_rows = {'baseline': original}
    for strength in (5, 10):
        name = f'boundary_w{strength}_sigma2'
        directory = OUTPUT / name
        for seed in SEEDS:
            folder = directory / f'seed_{seed}'
            folder.mkdir(parents=True, exist_ok=True)
            metadata_path = folder / 'run_metadata.json'
            if not metadata_path.exists():
                command = [sys.executable, '-m', 'src.unet.train', '--data-dir', str(ROOT / 'data/stage1_train'),
                           '--output-dir', str(folder), '--split-file', str(split_path), '--seed', str(seed),
                           '--epochs', '40', '--batch-size', '8', '--image-size', '128', '--base-channels', '20',
                           '--learning-rate', '.001', '--weight-decay', '.01', '--augmentation', 'flips',
                           '--cache-data', '--device', 'cuda', '--boundary-strength', str(strength),
                           '--boundary-sigma', '2']
                print(f'Training {name}, seed {seed}: 40 epochs, validation only.', flush=True)
                with (folder / 'training.log').open('w') as stream:
                    subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
            metadata = json.loads(metadata_path.read_text())
            if (not metadata['training_complete'] or metadata['training_seed'] != seed
                    or metadata['config']['boundary_strength'] != strength
                    or metadata['split_sha256'] != split_digest(split)):
                raise ValueError(f'Incomplete or incompatible training: {folder}')
            parameters = baseline / f'seed_{seed}/watershed_parameters.json'
            destination = folder / 'watershed_parameters.json'
            if destination.exists() and destination.read_bytes() != parameters.read_bytes():
                raise ValueError('Frozen watershed settings changed')
            shutil.copyfile(parameters, destination)
            if not (folder / 'val/watershed_metrics.json').exists():
                command = [sys.executable, 'evaluate_unet.py', '--data-dir', str(ROOT / 'data/stage1_train'),
                           '--output-dir', str(folder), '--results-dir', str(folder / 'val'),
                           '--split-file', str(split_path), '--eval-split', 'val', '--device', 'cuda', '--refresh-cache']
                with (folder / 'validation.log').open('w') as stream:
                    subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
            print(f'Completed training and validation: {name}, seed {seed}.', flush=True)
        rows = evidence(directory, split)
        all_rows[name] = rows
        trial = {'trial': name, 'strength': strength, 'sigma': 2,
                 'directory': str(directory.relative_to(ROOT)), 'metrics': summarize_rows(rows),
                 'accepted': accept_candidate(original, rows),
                 'paired_differences': {metric: seed_statistics(new[metric] - old[metric]
                     for old, new in zip(original, rows)) for metric in METRICS}}
        trials.append(trial)
        (RESULTS / 'progress.json').write_text(json.dumps(trials, indent=2))
        print(f'{name}: validation F1={trial["metrics"]["f1"]}; qualifies={trial["accepted"]}', flush=True)

    for path, digest in protected_hashes.items():
        if file_digest(ROOT / path) != digest:
            raise ValueError(f'Previously recorded evidence changed: {path}')
    eligible = [trial for trial in trials[1:] if trial['accepted']]
    winner = max(eligible, key=lambda trial: trial['metrics']['f1']['mean']) if eligible else trials[0]
    document = {'completed_at_utc': datetime.now(timezone.utc).isoformat(), 'evaluation_split': 'val',
                'test_evaluated': False, 'seeds': list(SEEDS), 'std_ddof': 1,
                'selection_rule': 'Mean F1 gain >=.005, >=2/3 seeds improve, mean Dice drop <=.01',
                'preferred_validation_recipe': winner['trial'], 'original_final_model_replaced': False,
                'trials': trials, 'preserved_file_count': len(protected_hashes)}
    (RESULTS / 'study.json').write_text(json.dumps(document, indent=2))
    with (RESULTS / 'seed_summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['trial', 'metric', 'mean', 'sample_std', 'seed_42', 'seed_43', 'seed_44'])
        for trial in trials:
            for metric, stat in trial['metrics'].items():
                writer.writerow([trial['trial'], metric, stat['mean'], stat['std'], *stat['values']])
    ablation = {name: summarize_rows([row['connected_component_baseline'] for row in rows])
                for name, rows in all_rows.items()}
    (RESULTS / 'connected_components.json').write_text(json.dumps(ablation, indent=2))
    lines = ['BOUNDARY-WEIGHTED U-NET: VALIDATION ONLY',
             '536 train / 67 validation; 40 epochs; three seeds 42,43,44; sample std.',
             'Same architecture, augmentations, optimizer, scheduler and fixed per-seed watershed.',
             'Baseline checkpoints reused; both weighted candidates trained independently from scratch.',
             'No test set was evaluated. These are exploratory development results.', '']
    for trial in trials:
        lines.append(trial['trial'])
        for metric in METRICS:
            stat = trial['metrics'][metric]
            lines.append(f'  {metric}: {stat["mean"]:.4f} +/- {stat["std"]:.4f}')
        if 'paired_differences' in trial:
            stat = trial['paired_differences']['f1']
            lines.append(f'  Paired F1 change: {stat["mean"]:+.4f} +/- {stat["std"]:.4f}; qualifies={trial["accepted"]}')
    lines += ['', f'Preferred validation recipe: {winner["trial"]}',
              'Existing final-test models/results remain unchanged.',
              'Frozen postprocessing isolates training effects; candidate-specific calibration was not attempted.',
              f'Integrity verified for {len(protected_hashes)} previous evidence files.']
    (RESULTS / 'comparison.txt').write_text('\n'.join(lines) + '\n')
    shutil.copyfile(PROTOCOL, RESULTS / 'protocol.txt')
    shutil.copyfile(freeze_path, RESULTS / 'study_inputs.json')
    print('\n'.join(lines), flush=True)
    plot_results(trials)


def plot_results(trials):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    labels = ['Baseline', 'Boundary weight 5', 'Boundary weight 10']
    for axis, metric, title in zip(axes, ('mean_fg_dice', 'f1', 'mean_split_errors'),
                                   ('Foreground Dice', 'Instance F1 at IoU 0.50', 'Split errors/image')):
        stats = [trial['metrics'][metric] for trial in trials]
        axis.bar(labels, [stat['mean'] for stat in stats], yerr=[stat['std'] for stat in stats], capsize=4)
        axis.tick_params(axis='x', rotation=15)
        axis.set_ylabel(title)
        axis.set_ylim(bottom=0)
        if metric != 'mean_split_errors':
            axis.set_ylim(0, 1)
    figure.suptitle('Validation only: mean ± sample std across three training seeds')
    figure.tight_layout()
    figure.savefig(RESULTS / 'comparison.png', dpi=180)
    plt.close(figure)


if __name__ == '__main__':
    main()
