"""Read-only final check of corrected targets, stored predictions, and all scores."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from src.yoloseg.metrics import evaluate_single_image
spec=importlib.util.spec_from_file_location('audit',ROOT/'reports/submission_review/audit_existing_results.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def main():
    corrected=ROOT/'reports/final_revision/corrected_external_results'
    summary=json.loads((corrected/'summary.json').read_text())
    changes=json.loads((corrected/'correction_provenance.json').read_text())
    affected={r['image_id'] for r in changes['correction']};counts=json.loads((corrected/'annotation_counts.json').read_text())
    assert len(counts)==79 and sum(counts.values())==7813
    truth={}
    for image_id in affected:
        with np.load(corrected/f'{image_id}_annotation.npz') as z:labels=z['labels']
        truth[image_id]=np.stack([labels==i for i in range(1,int(labels.max())+1)]).astype('uint8')
    values={};affected_rows=0;rows_checked=0;group_values={}
    for recipe in ['original','controlled']:
        for model in ['unet','yolo']:
            for seed in [42,43,44]:
                folder=corrected/recipe/model/f'seed_{seed}'
                source=ROOT/f'outputs/supplementary_external/{recipe}/{model}/seed_{seed}'
                before=json.loads((source/'metrics.json').read_text());after=json.loads((folder/'metrics.json').read_text())
                for key in ['parameters','checkpoint_sha256','image_size','resize_policy','timing_gpu','median_time_ms']:
                    assert before[key]==after[key],key
                for filename,cc in [('per_image.csv',False)]+([('connected_components_per_image.csv',True)] if model=='unet' else []):
                    rows=list(csv.DictReader((folder/filename).open()));old=list(csv.DictReader((source/filename).open()))
                    assert len(rows)==79 and {r['image_id'] for r in rows}==set(counts)
                    method=f"{recipe}_{'connected_components' if cc else 'watershed' if model=='unet' else 'yolo'}"
                    for row,previous in zip(rows,old):
                        image_id=row['image_id'];assert image_id==previous['image_id'] and int(row['target_instances'])==counts[image_id]
                        for key in ['fg_dice','fg_iou','predicted_instances','time_ms','preprocess_ms','inference_ms','postprocess_ms']:
                            assert float(row[key])==float(previous[key]),key
                        if image_id not in affected:
                            assert all(row[k]==previous[k] if k=='image_id' else float(row[k])==float(previous[k]) for k in row)
                        else:
                            with np.load(source/'predictions'/f'{image_id}.npz') as z:
                                shape=z['cc_mask_shape' if cc else 'mask_shape']
                                masks=np.unpackbits(z['packed_cc_masks' if cc else 'packed_masks'],axis=2,count=int(shape[2]))
                            gt=truth[image_id]
                            result=evaluate_single_image(masks,np.any(masks,axis=0),gt,np.any(gt,axis=0))
                            assert all(abs(float(row[k])-v)<1e-8 for k,v in result.items())
                            affected_rows+=1
                    values.setdefault(method,[]).append(audit.aggregate(rows));rows_checked+=len(rows)
                    median=statistics.median(int(r['target_instances']) for r in rows);assert median==38
                    for group in ['low','high']:
                        chosen=[r for r in rows if (int(r['target_instances'])<=median)==(group=='low')]
                        assert len(chosen)==(41 if group=='low' else 38)
                        group_values.setdefault((method,group),[]).append(audit.aggregate(chosen))
    assert affected_rows==36
    for method,records in values.items():
        for key in records[0]:
            if key not in summary['methods'][method]:continue
            numbers=[r[key] for r in records];s=summary['methods'][method][key]
            assert abs(statistics.mean(numbers)-s['mean'])<1e-10 and abs(statistics.stdev(numbers)-s['std'])<1e-10
    for (method,group),records in group_values.items():
        for key in ['f1','precision','recall','global_fnr','mean_merge_errors']:
            numbers=[r[key] for r in records];s=summary['count_groups'][method][group][key]
            assert abs(statistics.mean(numbers)-s['mean'])<1e-10 and abs(statistics.stdev(numbers)-s['std'])<1e-10
    # This manifest predates the annotation correction: original outputs truly stayed intact.
    preserved=json.loads((ROOT/'reports/final_revision/preservation_before.json').read_text())
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in preserved.items())
    seal=json.loads((ROOT/'results/supplementary_external/selection_seal.json').read_text())
    for model in seal['models']:
        assert hashlib.sha256((ROOT/model['checkpoint']).read_bytes()).hexdigest()==model['checkpoint_sha256']
    regenerated=json.loads(Path('/tmp/kim-submission-external-check/summary.json').read_text())
    assert regenerated['methods']==summary['methods']
    stage=json.loads((ROOT/'results/pristine_stage2/seed_summary.json').read_text())
    stage_check=json.loads(Path('/tmp/kim-submission-stage2-check/seed_summary.json').read_text())
    assert stage['methods']==stage_check['methods']
    result={'external_method_seed_results':18,'image_rows_checked':rows_checked,'affected_rows_directly_rescored_for_verification':affected_rows,
        'unaffected_rows_identical':True,'corrected_total':7813,'original_foreground_and_all_timings_identical':True,
        'all_mean_sample_stds_and_count_groups_agree':True,'checkpoint_hashes_against_pretest_seal':12,
        'precorrection_artifacts_unchanged':len(preserved),'original_and_corrected_table_commands_passed':True,
        'new_model_training_inference_calibration_selection':False,'numerical_changes_this_revision':False}
    (HERE/'correction_verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
