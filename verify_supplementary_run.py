"""Independent artifact checks; never runs inference or changes model settings."""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import statistics

import torch
import numpy as np

from src.experiments import file_digest

ROOT = Path(__file__).resolve().parent


def training():
    checks = []
    for seed in [42,43,44]:
        for model in ['unet','yolo']:
            folder = ROOT / f'outputs/matched_resolution_256/{model}/seed_{seed}'
            metadata = json.loads((folder/'run_metadata.json').read_text())
            assert metadata['training_complete'] and metadata['checkpoint_selection'] == 'fixed_final_epoch'
            assert metadata['gradient_accumulation'] == 1 and metadata['precision'] == 'float32'
            checkpoint = folder / ('final.pt' if model == 'unet' else 'train_run/weights/final.pt')
            assert metadata['checkpoint_sha256'] == file_digest(checkpoint)
            payload = torch.load(checkpoint, map_location='cpu', weights_only=model=='unet')
            history_path = folder / ('history.csv' if model == 'unet' else 'train_run/results.csv')
            rows = list(csv.DictReader(history_path.open()))
            assert [int(r['epoch']) for r in rows] == list(range(1,101))
            if model == 'unet':
                assert payload['epoch'] == 100
                state = payload['model_state_dict']
                old = torch.load(ROOT/f'outputs/pristine_stage2/unet/seed_{seed}/best.pt', map_location='cpu', weights_only=True)['model_state_dict']
                lr = [float(r['learning_rate']) for r in rows]
            else:
                assert payload['epoch'] == 99 and metadata['pretrained'] is False
                state = payload['model'].state_dict()
                old = torch.load(ROOT/f'outputs/pristine_stage2/yolo/seed_{seed}/train_run/weights/best.pt', map_location='cpu', weights_only=False)['model'].state_dict()
                lr = [float(r['lr/pg0']) for r in rows]
                args = metadata['resolved_training_args']
                for key, value in {'epochs':100, 'batch':8, 'nbs':8, 'optimizer':'AdamW',
                                   'lr0':.001,'lrf':.01,'weight_decay':.01,'momentum':.9,
                                   'amp':False,'warmup_epochs':0.,'mosaic':0.,'flipud':.5,'fliplr':.5}.items():
                    assert args[key] == value, (key,args[key],value)
            assert {k:tuple(v.shape) for k,v in state.items()} == {k:tuple(v.shape) for k,v in old.items()}
            assert all(v.dtype == torch.float32 for v in state.values() if torch.is_floating_point(v))
            expected = [.001*(max(1-i/100,0)*.99+.01) for i in range(100)]
            assert all(abs(a-b)<5e-9 for a,b in zip(lr,expected))
            calibration = list(csv.DictReader((folder/'val/calibration_candidates.csv').open()))
            assert len(calibration) == 45
            filename = 'watershed_metrics.json' if model == 'unet' else 'yoloseg_metrics.json'
            metrics = json.loads((folder/'val'/filename).read_text())
            assert metrics['images'] == 67 and metrics['target_instances'] == 3348
            assert abs(max(float(r['f1']) for r in calibration)-metrics['f1']) < .001
            log = (folder/'training.log').read_text(errors='replace').lower()
            assert 'out of memory' not in log
            checks.append({'model':model,'seed':seed,'epochs':100,'topology_matches_original':True,
                           'precision':'float32','lr_schedule_verified':True,'calibration_candidates':45})
    frozen = json.loads((ROOT/'outputs/matched_resolution_256/study_inputs.json').read_text())
    assert all(file_digest(ROOT/path)==digest for path,digest in frozen['preserved_files'].items())
    (ROOT/'results/matched_resolution_256/independent_checks.json').write_text(json.dumps({'runs':checks,
        'original_artifacts_preserved':len(frozen['preserved_files'])},indent=2))
    print('Verified all six final checkpoints, shapes, LR histories, calibration and original evidence.')


def external():
    base = ROOT/'results/supplementary_external'
    seal = json.loads((base/'selection_seal.json').read_text())
    summary = json.loads((base/'summary.json').read_text())
    counts = json.loads((base/'annotation_counts.json').read_text())
    access = json.loads((base/'test_access.json').read_text())
    annotations = json.loads((base/'annotation_access.json').read_text())
    assert access['status']=='completed' and annotations['status']=='completed'
    assert datetime.fromisoformat(seal['sealed_at_utc']) < datetime.fromisoformat(annotations['started_at_utc'])
    assert datetime.fromisoformat(annotations['completed_at_utc']) < datetime.fromisoformat(access['started_at_utc'])
    assert len(access['completed']) == len(set(access['completed'])) == 12
    assert access['seal_sha256'] == annotations['seal_sha256'] == file_digest(base/'selection_seal.json')
    assert all(file_digest(ROOT/path)==digest for path,digest in seal['code_sha256'].items())
    assert len(seal['models'])==12
    values = {}
    for spec in seal['models']:
        folder = ROOT/f"outputs/supplementary_external/{spec['recipe']}/{spec['model']}/seed_{spec['seed']}"
        assert file_digest(ROOT/spec['checkpoint'])==spec['checkpoint_sha256']
        pairs=[('per_image.csv', 'metrics.json', f"{spec['recipe']}_{'watershed' if spec['model']=='unet' else 'yolo'}")]
        if spec['model']=='unet':
            pairs.append(('connected_components_per_image.csv','metrics.json',f"{spec['recipe']}_connected_components"))
        for csv_name,json_name,method in pairs:
            rows=list(csv.DictReader((folder/csv_name).open()))
            record=json.loads((folder/json_name).read_text())
            assert record['timing_gpu']=='NVIDIA GeForce RTX 3060'
            assert record['timing_protocol']==seal['timing_protocol']
            if 'components' in method:record=record['connected_component_baseline']
            assert [r['image_id'] for r in rows]==seal['image_ids']
            assert all(int(r['target_instances'])==counts[r['image_id']] for r in rows)
            assert all(int(r['tp'])+int(r['fp'])==int(r['predicted_instances']) for r in rows)
            assert all(int(r['tp'])+int(r['fn'])==int(r['target_instances']) for r in rows)
            for row in rows:
                with np.load(folder/'predictions'/f"{row['image_id']}.npz") as prediction:
                    shape = prediction['cc_mask_shape' if 'components' in method else 'mask_shape']
                    assert int(shape[0]) == int(row['predicted_instances'])
            tp=sum(int(r['tp']) for r in rows);fp=sum(int(r['fp']) for r in rows);fn=sum(int(r['fn']) for r in rows)
            computed={'f1':2*tp/(2*tp+fp+fn),'precision':tp/(tp+fp) if tp+fp else 0.,
                      'recall':tp/(tp+fn),'global_fnr':fn/(tp+fn),
                      'mean_fg_dice':statistics.mean(float(r['fg_dice']) for r in rows),
                      'mean_fg_iou':statistics.mean(float(r['fg_iou']) for r in rows),
                      'mean_image_f1':statistics.mean(float(r['f1']) for r in rows),
                      'mean_average_precision':statistics.mean(float(r['map']) for r in rows),
                      'median_time_ms':statistics.median(float(r['time_ms']) for r in rows),
                      'count_mae':statistics.mean(abs(int(r['predicted_instances'])-int(r['target_instances'])) for r in rows)}
            assert all(abs(record[k]-v)<1e-9 for k,v in computed.items())
            values.setdefault(method,[]).append(computed)
    for method,records in values.items():
        assert len(records)==3
        for key in records[0]:
            data=[r[key] for r in records]
            mean=sum(data)/3
            std=math.sqrt(sum((v-mean)**2 for v in data)/2)
            assert abs(summary['methods'][method][key]['mean']-mean)<1e-9
            assert abs(summary['methods'][method][key]['std']-std)<1e-9
    (base/'independent_checks.json').write_text(json.dumps({'checkpoint_evaluations':12,
        'method_seed_results':18,'identical_cohort_verified':True,'annotation_counts_verified':True,
        'pooled_and_image_aggregates_verified':True,'sample_standard_deviations_verified':True,
        'selection_precedes_annotation_access':True,'saved_prediction_counts_verified':True,
        'same_physical_gpu_and_timing_protocol':True,'sealed_evaluation_code_unchanged':True,
        'checkpoint_hashes_unchanged':True},indent=2))
    print('Verified 12 checkpoint evaluations / 18 method-seed results against identical labels and saved CSVs.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['training','external','all'],default='all')
    args=parser.parse_args()
    if args.phase in ['training','all']:training()
    if args.phase in ['external','all']:external()
