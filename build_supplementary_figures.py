"""Report-only figures; no model inference, tuning, or test-case exclusion."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results/supplementary_external'
OUTPUT = ROOT / 'outputs/supplementary_external'
DATA = ROOT / 'data/supplementary_external'


def training():
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), layout='constrained')
    for column, seed in enumerate([42, 43, 44]):
        folder = ROOT / 'outputs/matched_resolution_256'
        unet = list(csv.DictReader((folder / 'unet' / f'seed_{seed}/history.csv').open()))
        yolo = list(csv.DictReader((folder / 'yolo' / f'seed_{seed}/train_run/results.csv').open()))
        assert len(unet) == len(yolo) == 100
        for key, name in [('train_dice', 'Training'), ('val_dice', 'Validation')]:
            axes[0, column].plot([int(r['epoch']) for r in unet], [float(r[key]) for r in unet], label=name)
        axes[0, column].set(title=f'U-Net, seed {seed}', ylabel='Foreground Dice (256 grid)', xlabel='Epoch')
        for key, name in [('train/seg_loss', 'Training'), ('val/seg_loss', 'Validation')]:
            axes[1, column].plot([int(r['epoch']) for r in yolo], [float(r[key]) for r in yolo], label=name)
        axes[1, column].set(title=f'YOLO, seed {seed}', ylabel='Native segmentation loss', xlabel='Epoch')
        axes[2, column].plot([int(r['epoch']) for r in yolo], [float(r['metrics/mAP50-95(M)']) for r in yolo], label='Validation mask AP50–95')
        axes[2, column].set(ylabel='Ultralytics mask AP50–95', xlabel='Epoch')
        for row in range(3):
            axes[row, column].axvline(100, color='black', linestyle=':', linewidth=1)
            axes[row, column].legend(fontsize=7)
    fig.suptitle('Supplementary training: all seeds; fixed epoch-100 checkpoints (no test-guided stopping)')
    destination = ROOT / 'results/matched_resolution_256'
    fig.savefig(destination / 'training_curves.png', dpi=180)
    fig.savefig(destination / 'training_curves.pdf')
    plt.close(fig)
    # Preserve the original final-model histories as a separate comparison figure.
    import torch
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), layout='constrained')
    for column, seed in enumerate([42,43,44]):
        unet = list(csv.DictReader((ROOT/f'outputs/unet_improvements/epochs40/seed_{seed}/history.csv').open()))
        yolo = list(csv.DictReader((ROOT/f'outputs/three_seed/yolo/seed_{seed}/train_run/results.csv').open()))
        unet_epoch = int(torch.load(ROOT/f'outputs/pristine_stage2/unet/seed_{seed}/best.pt',map_location='cpu',weights_only=True)['epoch'])
        saved = torch.load(ROOT/f'outputs/pristine_stage2/yolo/seed_{seed}/train_run/weights/best.pt',map_location='cpu',weights_only=False)['train_metrics']
        keys = ['metrics/mAP50-95(B)','metrics/mAP50-95(M)']
        yolo_epoch = int(min(yolo,key=lambda r:sum(abs(float(r[k])-saved[k]) for k in keys))['epoch'])
        for key,name in [('train_dice','Training'),('val_dice','Validation')]:
            axes[0,column].plot([int(r['epoch']) for r in unet],[float(r[key]) for r in unet],label=name)
        for key,name in [('train/seg_loss','Training'),('val/seg_loss','Validation')]:
            axes[1,column].plot([int(r['epoch']) for r in yolo],[float(r[key]) for r in yolo],label=name)
        axes[2,column].plot([int(r['epoch']) for r in yolo],[float(r['metrics/mAP50-95(M)']) for r in yolo],label='Validation mask AP50–95')
        for row,epoch in [(0,unet_epoch),(1,yolo_epoch),(2,yolo_epoch)]:
            axes[row,column].axvline(epoch,color='black',linestyle=':',label=f'Selected epoch {epoch}')
            axes[row,column].set_xlabel('Epoch')
            axes[row,column].legend(fontsize=7)
        axes[0,column].set(title=f'Original U-Net, seed {seed}',ylabel='Foreground Dice (128 grid)')
        axes[1,column].set(title=f'Original YOLO, seed {seed}',ylabel='Native segmentation loss')
        axes[2,column].set_ylabel('Ultralytics mask AP50–95')
    fig.suptitle('Original final models: all seeds; original checkpoint selections retained')
    fig.savefig(destination/'original_training_curves.png',dpi=180)
    fig.savefig(destination/'original_training_curves.pdf')
    plt.close(fig)


def external():
    assert json.loads((RESULTS / 'test_access.json').read_text())['status'] == 'completed'
    summary = json.loads((RESULTS / 'summary.json').read_text())
    order = ['original_connected_components', 'original_watershed', 'original_yolo',
             'controlled_connected_components', 'controlled_watershed', 'controlled_yolo']
    labels = ['Original\nU-Net + CC', 'Original\nU-Net + WS', 'Original\nYOLO',
              'Controlled\nU-Net + CC', 'Controlled\nU-Net + WS', 'Controlled\nYOLO']
    fig, axes = plt.subplots(1, 4, figsize=(17, 4), layout='constrained')
    for ax, key, title in zip(axes, ['mean_fg_dice', 'f1', 'count_mae', 'median_time_ms'],
                             ['Foreground Dice', 'Pooled instance F1', 'Count MAE (nuclei/image)', 'Median latency (ms/image)']):
        values = [summary['methods'][m][key] for m in order]
        ax.bar(range(6), [v['mean'] for v in values], yerr=[v['std'] for v in values],
               capsize=3, color=['#91a8b8']*3+['#cf8c40']*3)
        ax.set_xticks(range(6), labels, fontsize=7)
        ax.set_ylabel(title)
        if key in ['mean_fg_dice', 'f1']: ax.set_ylim(0, 1)
    fig.suptitle(f"Supplementary external cohort: {summary['images']} images; mean ± sample SD across three seeds")
    fig.savefig(RESULTS / 'comparison.png', dpi=180)
    fig.savefig(RESULTS / 'comparison.pdf')
    plt.close(fig)
    qualitative()


def label_map(masks):
    result = np.zeros(masks.shape[1:], dtype='int32')
    for i, mask in enumerate(masks, 1): result[mask > 0] = i
    return result


def colors(labels):
    ids = np.arange(int(labels.max())+1)
    cmap = plt.get_cmap('turbo')(((ids * .61803398875) % 1))[:, :3]
    cmap[0] = 0
    return cmap[labels]


def load_masks(path, cc=False):
    with np.load(path) as saved:
        key = 'packed_cc_masks' if cc else 'packed_masks'
        shape = saved['cc_mask_shape' if cc else 'mask_shape']
        return np.unpackbits(saved[key], axis=2, count=int(shape[2]))


def qualitative():
    counts = json.loads((RESULTS / 'annotation_counts.json').read_text())
    ids = sorted(counts)
    selected = []
    reasons = []
    for quantile in [.2, .5, .8]:
        target = np.quantile(list(counts.values()), quantile)
        chosen = min((i for i in ids if i not in selected), key=lambda i: (abs(counts[i]-target), i))
        selected.append(chosen)
        reasons.append(f'Count quantile {quantile:.1f}; selected without model scores')
    for model, field, reason in [('yolo', 'fp', 'Worst YOLO false-positive count: diagnostic'),
                                  ('unet', 'split_errors', 'Worst watershed split count: diagnostic')]:
        candidates = []
        for recipe in ['original', 'controlled']:
            path = OUTPUT / recipe / model / 'seed_42/per_image.csv'
            candidates.extend((int(r[field]), r['image_id'], recipe) for r in csv.DictReader(path.open()))
        _, chosen, recipe = sorted(candidates, key=lambda r: (-r[0], r[1], r[2]))[0]
        if chosen not in selected:
            selected.append(chosen)
            reasons.append(reason+f' ({recipe})')
    record = {'seed': 42, 'selection': [{'image_id': i, 'reason': reason} for i, reason in zip(selected, reasons)],
              'policy': 'Three deterministic count-quantile examples without performance selection; two explicitly labeled error diagnostics.'}
    (RESULTS / 'qualitative_selection.json').write_text(json.dumps(record, indent=2))
    columns = [('original', 'unet', True), ('original', 'unet', False), ('original', 'yolo', False),
               ('controlled', 'unet', True), ('controlled', 'unet', False), ('controlled', 'yolo', False)]
    titles = ['Image', 'Ground truth', 'Original U-Net\nCC', 'Original U-Net\nwatershed', 'Original YOLO',
              'Controlled U-Net\nCC', 'Controlled U-Net\nwatershed', 'Controlled YOLO']
    fig, axes = plt.subplots(len(selected), 8, figsize=(17, 2.4*len(selected)), squeeze=False)
    from src.unet.evaluate_watershed import load_target_instances
    for row, image_id in enumerate(selected):
        image = np.array(Image.open(DATA / image_id / 'images' / f'{image_id}.png').convert('RGB'))
        targets = load_target_instances(DATA / image_id)
        gt = np.stack(targets) if targets else np.zeros((0,*image.shape[:2]), dtype=bool)
        panels = [image, colors(label_map(gt))]
        for recipe, model, cc in columns:
            masks = load_masks(OUTPUT / recipe / model / 'seed_42/predictions' / f'{image_id}.npz', cc)
            panels.append(colors(label_map(masks)))
        for column, panel in enumerate(panels):
            axes[row, column].imshow(panel)
            axes[row, column].axis('off')
            if row == 0: axes[row, column].set_title(titles[column], fontsize=9)
        axes[row, 0].set_ylabel(image_id, fontsize=7)
        axes[row, 0].text(0, -.06, f'{image_id}\nGT: {counts[image_id]} — {reasons[row]}',
                          transform=axes[row, 0].transAxes, fontsize=6, va='top')
    fig.suptitle('Same external images for all methods; seed 42; representative selection and diagnostics identified')
    fig.subplots_adjust(left=.01, right=.995, top=.94, bottom=.06, hspace=.24, wspace=.04)
    fig.savefig(RESULTS / 'qualitative_comparison.png', dpi=180)
    fig.savefig(RESULTS / 'qualitative_comparison.pdf')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['training', 'external', 'all'], default='all')
    arguments = parser.parse_args()
    if arguments.phase in ['training', 'all']: training()
    if arguments.phase in ['external', 'all']: external()
