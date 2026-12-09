"""Read-only checks of existing experiments; write review evidence here only."""
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.yoloseg.metrics import evaluate_single_image
from src.unet.evaluate_watershed import load_target_instances

HERE = Path(__file__).resolve().parent


def aggregate(rows):
    totals = {k: sum(int(r[k]) for r in rows) for k in ['tp','fp','fn']}
    tp,fp,fn = (totals[k] for k in ['tp','fp','fn'])
    values = {**totals, 'f1':2*tp/(2*tp+fp+fn), 'precision':tp/(tp+fp),
              'recall':tp/(tp+fn), 'global_fnr':fn/(tp+fn),
              'median_time_ms':statistics.median(float(r['time_ms']) for r in rows),
              'count_mae':statistics.mean(abs(int(r['predicted_instances'])-int(r['target_instances'])) for r in rows)}
    for key,field in [('mean_fg_dice','fg_dice'),('mean_fg_iou','fg_iou'),
                      ('mean_average_precision','map'),('mean_image_f1','f1'),
                      ('mean_merge_errors','merge_errors'),('mean_split_errors','split_errors')]:
        values[key] = statistics.mean(float(r[field]) for r in rows)
    for r in rows:
        a,b,c = (int(r[k]) for k in ['tp','fp','fn'])
        assert a+b==int(r['predicted_instances']) and a+c==int(r['target_instances'])
        expected = 2*a/(2*a+b+c) if 2*a+b+c else 1.
        assert abs(expected-float(r['f1'])) < 1e-9
        expected = c/(a+c) if a+c else 0.
        assert abs(expected-float(r['fnr'])) < 1e-9
    return values


def main():
    checks=[]; spotchecks=[]; curves=[]; grouped={}; row_total=0
    external=json.loads((ROOT/'results/supplementary_external/summary.json').read_text())
    stage=json.loads((ROOT/'results/pristine_stage2/seed_summary.json').read_text())
    selection=json.loads((ROOT/'results/supplementary_external/qualitative_selection.json').read_text())
    selected_ids={entry['image_id'] for entry in selection['selection']}
    counts=json.loads((ROOT/'results/supplementary_external/annotation_counts.json').read_text())
    assert len(counts)==79 and sum(counts.values())==7764
    for cohort in ['stage2','external']:
        recipes=['original'] if cohort=='stage2' else ['original','controlled']
        for recipe in recipes:
            for seed in [42,43,44]:
                for model in ['unet','yolo']:
                    folder=ROOT/(f'outputs/pristine_stage2/{model}/seed_{seed}/external_test' if cohort=='stage2'
                                 else f'outputs/supplementary_external/{recipe}/{model}/seed_{seed}')
                    metrics_name=('watershed_metrics.json' if model=='unet' else 'yoloseg_metrics.json') if cohort=='stage2' else 'metrics.json'
                    root_record=json.loads((folder/metrics_name).read_text())
                    filename=('watershed_per_image.csv' if model=='unet' else 'yoloseg_per_image.csv') if cohort=='stage2' else 'per_image.csv'
                    pairs=[(filename,False)] + ([('connected_components_per_image.csv',True)] if model=='unet' else [])
                    for filename,cc in pairs:
                        method='connected_components' if cc else 'watershed' if model=='unet' else 'yolo'
                        rows=list(csv.DictReader((folder/filename).open()))
                        record=root_record['connected_component_baseline'] if cc else root_record
                        expected_n=106 if cohort=='stage2' else 79
                        assert len(rows)==expected_n and len({r['image_id'] for r in rows})==expected_n
                        assert sum(int(r['target_instances']) for r in rows)==(3716 if cohort=='stage2' else 7764)
                        values=aggregate(rows)
                        for key,value in values.items():
                            if key in record: assert abs(float(record[key])-value)<1e-8,(folder,key)
                        summary_key=method if cohort=='stage2' else f'{recipe}_{method}'
                        grouped.setdefault((cohort,summary_key),[]).append(values)
                        row_total+=len(rows)
                        if cohort=='external':
                            assert set(counts)=={r['image_id'] for r in rows}
                            for row in rows:
                                image_id=row['image_id']
                                assert int(row['target_instances'])==counts[image_id]
                                with np.load(folder/'predictions'/f'{image_id}.npz') as z:
                                    shape=z['cc_mask_shape' if cc else 'mask_shape']
                                    assert int(shape[0])==int(row['predicted_instances'])
                                    if image_id not in selected_ids or seed!=42: continue
                                    packed=z['packed_cc_masks' if cc else 'packed_masks']
                                    masks=np.unpackbits(packed,axis=2,count=int(shape[2]))
                                targets=np.stack(load_target_instances(ROOT/'data/supplementary_external'/image_id)).astype('uint8')
                                assert tuple(masks.shape[1:])==tuple(targets.shape[1:])
                                scored=evaluate_single_image(masks,np.any(masks,axis=0),targets,np.any(targets,axis=0))
                                for key,value in scored.items():
                                    if key in row: assert abs(float(row[key])-value)<1e-7,(image_id,key)
                                spotchecks.append({'recipe':recipe,'method':method,'image_id':image_id,'metrics_agree':True})
                        checks.append({'cohort':cohort,'recipe':recipe,'method':method,'seed':seed,'images':len(rows)})
    for (cohort,method),records in grouped.items():
        reference=(stage if cohort=='stage2' else external)['methods'][method]
        for metric in records[0]:
            if metric not in reference:continue
            data=[r[metric] for r in records]
            assert abs(statistics.mean(data)-reference[metric]['mean'])<1e-8
            assert abs(statistics.stdev(data)-reference[metric]['std'])<1e-8
    for seed in [42,43,44]:
        values={}
        for model,path,keys in [('unet','history.csv',['train_dice','val_dice']),
                                ('yolo','train_run/results.csv',['train/seg_loss','val/seg_loss','metrics/mAP50-95(M)'])]:
            rows=list(csv.DictReader((ROOT/f'outputs/matched_resolution_256/{model}/seed_{seed}'/path).open()))
            assert len(rows)==100
            for key in keys:
                a=statistics.mean(float(r[key]) for r in rows[60:80]); b=statistics.mean(float(r[key]) for r in rows[80:100])
                values[key]={'epochs61_80':a,'epochs81_100':b,'change':b-a}
        assert values['val_dice']['change']>0
        assert values['train/seg_loss']['change']<0 and values['val/seg_loss']['change']>0
        curves.append({'seed':seed,'values':values})
    ratios={recipe:external['methods'][recipe+'_yolo']['median_time_ms']['mean']/external['methods'][recipe+'_watershed']['median_time_ms']['mean'] for recipe in ['original','controlled']}
    report={'method_seed_csvs':checks,'verified_per_image_rows':row_total,'aggregate_means_and_sample_stds_agree':True,
            'saved_prediction_metric_spotchecks':spotchecks,'spotcheck_limit':'All five existing qualitative-manifest images, all six pipelines, seed42; no new inference.',
            'all_external_prediction_counts_verified':True,'controlled_curves':curves,'speed_ratio_of_mean_medians':ratios,
            'dataset_counts':{'train_images':536,'validation_images':67,'stage2_images':106,'stage2_nuclei':3716,'external_images':79,'external_nuclei':7764},
            'no_model_development_or_inference_performed':True}
    (HERE/'numerical_audit.json').write_text(json.dumps(report,indent=2))
    print(f'Checked {len(checks)} method-seed CSVs / {row_total} rows; {len(spotchecks)} saved-mask metric spotchecks; ratios {ratios}.')


if __name__=='__main__':main()
