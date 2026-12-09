"""Regenerate corrected external tables from archived CSVs, without inference."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.controlled_evaluation import summarize_rows
from src.report_results import METRICS,seed_statistics


def regenerate(destination):
    source=Path(__file__).resolve().parent/'corrected_external_results'
    metrics={**METRICS,'mean_image_f1':'Mean-image F1','count_mae':'Count MAE','count_bias':'Count bias'}
    methods={}
    for recipe in ['original','controlled']:
        for model in ['unet','yolo']:
            for filename,method in [('per_image.csv','watershed' if model=='unet' else 'yolo')]+([('connected_components_per_image.csv','connected_components')] if model=='unet' else []):
                records=[]
                for seed in [42,43,44]:
                    folder=source/recipe/model/f'seed_{seed}'
                    rows=[]
                    for raw in csv.DictReader((folder/filename).open()):
                        row={k:v if k=='image_id' else float(v) for k,v in raw.items()}
                        rows.append(row)
                    records.append(summarize_rows(rows))
                methods[f'{recipe}_{method}']={k:seed_statistics(r[k] for r in records) for k in metrics}
    reference=json.loads((source/'summary.json').read_text())
    for method,columns in methods.items():
        for key,v in columns.items():
            assert abs(v['mean']-reference['methods'][method][key]['mean'])<1e-10
            assert abs(v['std']-reference['methods'][method][key]['std'])<1e-10
    destination.mkdir(parents=True,exist_ok=False)
    (destination/'summary.json').write_text(json.dumps({'images':79,'nuclei':7813,'methods':methods},indent=2))
    with (destination/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['method','metric','mean','sample_std']);w.writeheader()
        for method,columns in methods.items():
            for key,v in columns.items():w.writerow({'method':method,'metric':key,'mean':v['mean'],'sample_std':v['std']})
    print('Regenerated corrected tables from CSVs only:',destination)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',required=True,type=Path)
    regenerate(parser.parse_args().output_dir)
