"""Correct reused external annotation IDs; rescore cached masks, never run models."""
from copy import deepcopy
import csv
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image
from skimage.measure import label

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
DEST=HERE/'corrected_external_results'
sys.path.insert(0,str(ROOT))
from src.controlled_evaluation import summarize_rows
from src.yoloseg.metrics import evaluate_single_image
from src.report_results import METRICS,seed_statistics


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    DEST.mkdir(exist_ok=True)
    audit=json.loads((ROOT/'results/supplementary_external/source_audit.json').read_text())
    correction=json.loads((HERE/'annotation_representation_audit.json').read_text())
    affected={r['image_id'] for r in correction['mismatched_images']}
    counts=json.loads((ROOT/'results/supplementary_external/annotation_counts.json').read_text())
    truth={};corrections=[]
    with zipfile.ZipFile(ROOT/'data/independent_external_raw/dataset.zip') as z:
        for entry in audit['images']:
            if entry['image_id'] not in affected:continue
            native=np.asarray(Image.open(io.BytesIO(z.read(entry['source_mask']))))
            regions,n=label(native,background=0,connectivity=2,return_num=True)
            masks=np.stack([regions==i for i in range(1,n+1)]).astype('uint8')
            assert np.array_equal(np.any(masks,axis=0),native>0)
            truth[entry['image_id']]=masks
            corrections.append({'image_id':entry['image_id'],'old_instances':counts[entry['image_id']],
                                'corrected_instances':n,'foreground_identical':True})
            counts[entry['image_id']]=n
            np.savez_compressed(DEST/f"{entry['image_id']}_annotation.npz",labels=regions)
    assert sum(counts.values())==7813
    (DEST/'annotation_counts.json').write_text(json.dumps(counts,indent=2))
    values={};row_changes=[];seed_records={}
    for recipe in ['original','controlled']:
        for model in ['unet','yolo']:
            for seed in [42,43,44]:
                source=ROOT/f'outputs/supplementary_external/{recipe}/{model}/seed_{seed}'
                destination=DEST/f'{recipe}/{model}/seed_{seed}';destination.mkdir(parents=True,exist_ok=True)
                original_record=json.loads((source/'metrics.json').read_text());record=deepcopy(original_record)
                pairs=[('per_image.csv',False)] + ([('connected_components_per_image.csv',True)] if model=='unet' else [])
                for filename,cc in pairs:
                    rows=[]
                    for raw in csv.DictReader((source/filename).open()):
                        row={k:v if k=='image_id' else float(v) for k,v in raw.items()}
                        for key in ['tp','fp','fn','predicted_instances','target_instances','merge_errors','split_errors','image_pixels']:row[key]=int(row[key])
                        image_id=row['image_id']
                        if image_id in affected:
                            old=deepcopy(row)
                            with np.load(source/'predictions'/f'{image_id}.npz') as saved:
                                shape=saved['cc_mask_shape' if cc else 'mask_shape']
                                masks=np.unpackbits(saved['packed_cc_masks' if cc else 'packed_masks'],axis=2,count=int(shape[2]))
                            gt=truth[image_id]
                            scored=evaluate_single_image(masks,np.any(masks,axis=0),gt,np.any(gt,axis=0))
                            assert abs(scored['fg_dice']-old['fg_dice'])<1e-12
                            assert abs(scored['fg_iou']-old['fg_iou'])<1e-12
                            assert scored['predicted_instances']==old['predicted_instances']
                            row.update(scored)
                            row['nuclei_per_million_pixels']=len(gt)/row['image_pixels']*1e6
                            row_changes.append({'recipe':recipe,'model':model,'cc':cc,'seed':seed,'image_id':image_id,
                                'old':{k:old[k] for k in ['tp','fp','fn','f1','target_instances','merge_errors','split_errors']},
                                'corrected':{k:row[k] for k in ['tp','fp','fn','f1','target_instances','merge_errors','split_errors']}})
                        rows.append(row)
                    summary=summarize_rows(rows)
                    assert summary['images']==79 and summary['target_instances']==7813
                    if cc:record['connected_component_baseline']=summary
                    else:record.update(summary)
                    method=f"{recipe}_{'connected_components' if cc else 'watershed' if model=='unet' else 'yolo'}"
                    values.setdefault(method,[]).append(summary)
                    write_csv(destination/filename,rows)
                record['annotation_correction']='Distinct 8-connected regions within each TIFF label value; cached predictions rescored, no model inference.'
                # Timing is copied; no fresh timing measurement or threshold selection.
                assert record['median_time_ms']==original_record['median_time_ms']
                (destination/'metrics.json').write_text(json.dumps(record,indent=2))
                seed_records[f'{recipe}/{model}/seed_{seed}']=record
                print('Rescored saved masks:',recipe,model,seed,flush=True)
    metrics={**METRICS,'mean_image_f1':'Mean-image F1','count_mae':'Count MAE','count_bias':'Count bias'}
    methods={method:{key:seed_statistics(r[key] for r in records) for key in metrics} for method,records in values.items()}
    group_keys=['f1','precision','recall','global_fnr','mean_merge_errors','mean_split_errors']
    groups={m:{g:{k:seed_statistics(r['nuclei_count_groups'][g][k] for r in records) for k in group_keys} for g in ['low','high']} for m,records in values.items()}
    summary={'cohort':'BioStudies S-BSST265; corrected parsing of released annotation IDs','images':79,'nuclei':7813,
             'seeds':[42,43,44],'std_ddof':1,'methods':methods,'count_groups':groups,
             'correction_scope':'Two image annotations, same foreground; all model predictions/checkpoints/settings and timing measurements retained.',
             'no_model_inference_training_or_selection':True}
    (DEST/'summary.json').write_text(json.dumps(summary,indent=2))
    (DEST/'correction_provenance.json').write_text(json.dumps({'correction':corrections,'corrected_rows':row_changes,
        'old_total':7764,'corrected_total':7813,'original_publication_total':7813,
        'publication':'https://doi.org/10.1038/s41597-020-00608-w',
        'annotation_source_sha256':audit['archive_sha256'],'all_original_artifacts_preserved':True,
        'same_foreground_all_images':True,'timing_values_reused_unchanged':True,
        'no_new_training_or_inference_or_hyperparameter_selection':True},indent=2))
    rows=[{'method':m,'metric':k,'mean':v['mean'],'sample_std':v['std']} for m,columns in methods.items() for k,v in columns.items()]
    write_csv(DEST/'metric_summary.csv',rows)
    print('CORRECTED METRICS')
    for m,r in methods.items():print(m, {k:(round(r[k]['mean'],6),round(r[k]['std'],6)) for k in ['f1','mean_image_f1','count_mae','mean_merge_errors','mean_split_errors']})


if __name__=='__main__':main()
