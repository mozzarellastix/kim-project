"""Replot saved results and masks after annotation correction; no model inference."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from build_supplementary_figures import colors,label_map,load_masks
from src.unet.evaluate_watershed import load_target_instances

summary=json.loads((HERE/'corrected_external_results/summary.json').read_text())
order=['original_connected_components','original_watershed','original_yolo',
       'controlled_connected_components','controlled_watershed','controlled_yolo']
labels=['Original\nU-Net + CC','Original\nU-Net + WS','Original\nYOLO','Controlled\nU-Net + CC','Controlled\nU-Net + WS','Controlled\nYOLO']
fig,axes=plt.subplots(1,4,figsize=(17,4),layout='constrained')
for ax,key,title in zip(axes,['mean_fg_dice','f1','count_mae','median_time_ms'],
                        ['Foreground Dice','Pooled instance F1','Count MAE (nuclei/image)','Median latency (ms/image)']):
    values=[summary['methods'][m][key] for m in order]
    ax.bar(range(6),[v['mean'] for v in values],yerr=[v['std'] for v in values],capsize=3,color=['#91a8b8']*3+['#cf8c40']*3)
    ax.set_xticks(range(6),labels,fontsize=7);ax.set_ylabel(title)
    if key in ['mean_fg_dice','f1']:ax.set_ylim(0,1)
fig.suptitle('External cohort: 79 images / 7,813 nuclei; corrected annotation parsing; mean ± sample SD, three seeds')
fig.savefig(HERE/'corrected_external_comparison.pdf');fig.savefig(HERE/'corrected_external_comparison.png',dpi=180);plt.close(fig)
manifest=json.loads((ROOT/'results/supplementary_external/qualitative_selection.json').read_text())
counts=json.loads((HERE/'corrected_external_results/annotation_counts.json').read_text())
ids=[e['image_id'] for e in manifest['selection']]
columns=[('original','unet',True),('original','unet',False),('original','yolo',False),
         ('controlled','unet',True),('controlled','unet',False),('controlled','yolo',False)]
fig,axes=plt.subplots(len(ids),8,figsize=(17,2.4*len(ids)),squeeze=False)
titles=['Image','Ground truth','Original U-Net\nCC','Original U-Net\nwatershed','Original YOLO',
        'Controlled U-Net\nCC','Controlled U-Net\nwatershed','Controlled YOLO']
for row,image_id in enumerate(ids):
    root=ROOT/'data/supplementary_external'/image_id
    image=np.array(Image.open(root/'images'/f'{image_id}.png').convert('RGB'))
    corrected=HERE/'corrected_external_results'/f'{image_id}_annotation.npz'
    if corrected.exists():
        with np.load(corrected) as z:label=z['labels']
        gt=np.stack([label==i for i in range(1,int(label.max())+1)])
    else:gt=np.stack(load_target_instances(root))
    panels=[image,colors(label_map(gt))]
    for recipe,model,cc in columns:
        path=ROOT/f'outputs/supplementary_external/{recipe}/{model}/seed_42/predictions/{image_id}.npz'
        panels.append(colors(label_map(load_masks(path,cc))))
    for col,panel in enumerate(panels):
        axes[row,col].imshow(panel);axes[row,col].axis('off')
        if row==0:axes[row,col].set_title(titles[col],fontsize=9)
    reason='Retained count-based example; no model-score selection' if row<3 else 'Retained false-positive diagnostic' if row==3 else 'Retained split diagnostic'
    axes[row,0].text(0,-.06,f'{image_id}\nGT: {counts[image_id]} — {reason}',transform=axes[row,0].transAxes,fontsize=6,va='top')
fig.suptitle('Same previously selected external images; all methods, seed42; corrected annotation regions')
fig.subplots_adjust(left=.01,right=.995,top=.94,bottom=.06,hspace=.24,wspace=.04)
fig.savefig(HERE/'corrected_qualitative_comparison.pdf');fig.savefig(HERE/'corrected_qualitative_comparison.png',dpi=180);plt.close(fig)
(HERE/'corrected_qualitative_selection.json').write_text(json.dumps({'original_manifest':manifest,
    'all_original_case_ids_retained':True,'corrected_counts':{i:counts[i] for i in ids},
    'note':'Original quantile/error selections retained, not reselected using corrected model scores. Old worst-error labels are diagnostic provenance, not a new maximum-error claim.'},indent=2))
print('Created corrected supplementary charts from existing masks/results.')
