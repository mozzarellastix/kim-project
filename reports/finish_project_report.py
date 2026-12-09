"""Finish the report from archived evidence; never train or evaluate a model."""
from pathlib import Path
import csv
import hashlib
import json
import math
import shutil
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports'
SUMMARY = json.loads((ROOT / 'results/pristine_stage2/seed_summary.json').read_text())
METHODS = SUMMARY['methods']


def verify():
    seal = json.loads((ROOT / 'results/pristine_stage2/selection_seal.json').read_text())
    checks = []
    for model in ('unet', 'yolo'):
        for seed, entry in seal[model].items():
            path = ROOT / entry['checkpoint']
            if not path.exists():
                suffix = 'best.pt' if model == 'unet' else 'train_run/weights/best.pt'
                path = ROOT / f'outputs/pristine_stage2/{model}/seed_{seed}' / suffix
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['checkpoint_sha256']
            hist = (ROOT / f'outputs/unet_improvements/epochs40/seed_{seed}/history.csv'
                    if model == 'unet' else ROOT / f'outputs/three_seed/yolo/seed_{seed}/train_run/results.csv')
            epochs = len(list(csv.DictReader(hist.open())))
            assert epochs == (40 if model == 'unet' else 100)
            checks.append({'model': model, 'seed': int(seed), 'epochs': epochs, 'checkpoint_hash_verified': True})
    for metrics in METHODS.values():
        for metric in metrics.values():
            assert math.isclose(statistics.mean(metric['values']), metric['mean'], abs_tol=1e-12)
            assert math.isclose(statistics.stdev(metric['values']), metric['std'], abs_tol=1e-12)
    expected_ids = set(json.loads((ROOT / 'results/pristine_stage2/split.json').read_text())['external_test'])
    for model in ('unet', 'yolo'):
        for seed in (42, 43, 44):
            name = 'watershed_per_image.csv' if model == 'unet' else 'yoloseg_per_image.csv'
            rows = list(csv.DictReader((ROOT / f'outputs/pristine_stage2/{model}/seed_{seed}/external_test/{name}').open()))
            assert len(rows) == 106
            idkey = 'image_id' if 'image_id' in rows[0] else 'id'
            assert {r[idkey] for r in rows} == expected_ids
    (OUT / 'report_evidence_check.json').write_text(json.dumps({'runs': checks, 'aggregate_statistics_verified': True, 'same_106_test_ids_verified': True}, indent=2))


verify()
source = OUT / 'project_report.docx'
backup = OUT / 'project_report.before_completion.docx'
if not backup.exists():
    shutil.copy2(source, backup)
old = Document(backup)
references = [p.text for p in old.paragraphs if p.style.name == 'Bibliography']
doc = Document(backup)  # The user's working copy carries the template styles.
body = doc._element.body
for el in list(body):
    if el.tag != qn('w:sectPr'):
        body.remove(el)
section = doc.sections[0]
section._sectPr.find(qn('w:cols')).set(qn('w:num'), '1')
normal = doc.styles['Normal']
normal.font.name = 'Times New Roman'
normal.font.size = Pt(10)
normal.paragraph_format.space_after = Pt(5)
normal.paragraph_format.line_spacing = 1.0
normal.paragraph_format.widow_control = True
for name in ('Heading 1', 'Heading 2'):
    style = doc.styles[name]
    style.font.name = 'Times New Roman'
    style.font.size = Pt(10)
    style.font.color.rgb = RGBColor(0, 0, 0)
    style.paragraph_format.keep_with_next = True
    style.paragraph_format.space_before = Pt(8)
    style.paragraph_format.space_after = Pt(4)


def p(text, style=None):
    para = doc.add_paragraph(text, style)
    if style == 'Bibliography':
        para.paragraph_format.keep_together = True
    return para


def h(text, level=1):
    para = doc.add_heading(text, level)
    # The template's Heading 2 carries automatic lettering; labels are explicit.
    numbering = OxmlElement('w:numPr')
    numid = OxmlElement('w:numId')
    numid.set(qn('w:val'), '0')
    numbering.append(numid)
    para._p.get_or_add_pPr().append(numbering)
    return para


def stat(method, key, digits=3):
    value = METHODS[method][key]
    return f'{value["mean"]:.{digits}f} ± {value["std"]:.{digits}f}'


def caption(text):
    para = p(text)
    if text.startswith('TABLE'):
        para.paragraph_format.keep_with_next = True
    para.paragraph_format.space_after = Pt(4)
    for run in para.runs:
        run.font.size = Pt(9)
    return para


def table(headers, rows, best=()):
    t = doc.add_table(rows=1, cols=len(headers))
    t.autofit = False
    width = 3.5 / len(headers)
    for col in t.columns:
        col.width = Inches(width)
    for cell, value in zip(t.rows[0].cells, headers):
        cell.text = value
        cell._tc.get_or_add_tcPr().append(OxmlElement('w:shd'))
        cell._tc.tcPr[-1].set(qn('w:fill'), 'EAEAEA')
    for i, values in enumerate(rows):
        cells = t.add_row().cells
        for j, (cell, value) in enumerate(zip(cells, values)):
            cell.text = str(value)
            if (i, j) in best:
                cell.paragraphs[0].runs[0].bold = True
    for i, row in enumerate(t.rows):
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        for cell in row.cells:
            for para in cell.paragraphs:
                para.paragraph_format.space_after = Pt(3)
                para.paragraph_format.space_before = Pt(3)
                for run in para.runs:
                    run.font.size = Pt(8)
                    if i == 0:
                        run.bold = True
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    p('').paragraph_format.space_after = Pt(0)


def figure(path, text):
    para = p('')
    para.paragraph_format.keep_with_next = True
    para.add_run().add_picture(str(path), width=Inches(3.45))
    caption(text)


def equation(text):
    para = p('')
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    omath = OxmlElement('m:oMathPara')
    node = OxmlElement('m:oMath')
    run = OxmlElement('m:r')
    value = OxmlElement('m:t')
    value.text = text
    run.append(value)
    node.append(run)
    omath.append(node)
    para._p.append(omath)


plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8})
fig, axes = plt.subplots(3, 1, figsize=(3.45, 3.1), layout='constrained')
for ax, key, label in zip(axes, ['mean_fg_dice', 'f1', 'median_time_ms'], ['Foreground Dice', 'Pooled instance F1', 'Median latency (ms/image)']):
    for y, (method, color) in enumerate([('connected_components', '#607d8b'), ('watershed', '#246b94'), ('yolo', '#c47b29')]):
        value = METHODS[method][key]
        ax.errorbar(value['mean'], y, xerr=value['std'], fmt='o', color=color, capsize=3)
    ax.set_yticks(range(3), ['U-Net + CC', 'U-Net + WS', 'YOLOv8n-Seg'])
    ax.set_xlabel(label, labelpad=2)
    ax.set_ylim(2.6, -.6)
    ax.set_xlim((0, 20) if key == 'median_time_ms' else (0, 1))
    ax.spines[['top', 'right']].set_visible(False)
fig.savefig(OUT / 'report_main_results.png', dpi=240)
plt.close(fig)
fig, axes = plt.subplots(2, 1, figsize=(3.45, 2.8), layout='constrained')
for ax, key, label in zip(axes, ['fnr', 'mean_merge_errors'], ['False-negative rate', 'Merge errors/image']):
    for offset, method, color, name in [(-.08, 'watershed', '#246b94', 'U-Net + watershed'), (.08, 'yolo', '#c47b29', 'YOLOv8n-Seg')]:
        vals = [METHODS[method][f'density_groups_2way.{g}.{key}'] for g in ['Low-Density', 'High-Density']]
        ax.errorbar([offset, 1 + offset], [v['mean'] for v in vals], yerr=[v['std'] for v in vals], fmt='o', capsize=3, color=color, label=name)
    ax.set_xticks([0, 1], ['Low count (≤22)', 'High count (≥23)'])
    ax.set_xlim(-.4, 1.4)
    ax.set_ylabel(label)
    ax.set_ylim(bottom=0)
    ax.spines[['top', 'right']].set_visible(False)
axes[0].legend(fontsize=7, loc='upper left')
fig.savefig(OUT / 'report_count_errors.png', dpi=240)
plt.close(fig)
fig, ax = plt.subplots(figsize=(3.45, 2.4))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')
def box(x, y, text, width=.84, height=.13):
    ax.text(x, y, text, ha='center', va='center', fontsize=8,
            bbox={'boxstyle': 'round,pad=0.35', 'facecolor': '#edf2f6', 'edgecolor': '#607080'})
def arrow(a, b):
    ax.annotate('', xy=b, xytext=a, arrowprops={'arrowstyle': '->', 'color': '#607080'})
box(.5, .92, 'RGB microscopy image')
box(.5, .69, 'U-Net: 128 × 128; 3.03 M parameters')
arrow((.5, .85), (.5, .77))
box(.5, .47, 'Foreground probabilities → threshold')
arrow((.5, .62), (.5, .55))
box(.24, .23, 'Connected\ncomponents')
box(.76, .23, 'Markers +\nwatershed')
arrow((.45, .40), (.24, .32))
arrow((.55, .40), (.76, .32))
ax.text(.5, .015, 'Instance labels → native-resolution scoring', ha='center', fontsize=8)
arrow((.24, .15), (.40, .07))
arrow((.76, .15), (.60, .07))
fig.subplots_adjust(left=.01, right=.99, top=.97, bottom=.03)
fig.savefig(OUT / 'report_pipeline.png', dpi=240)
plt.close(fig)


for i, text in enumerate([
    'Accuracy, Speed, and Crowding in Nucleus Segmentation: YOLOv8n-Seg versus Compact U-Net',
    'Team 10', 'Christian Saldana, Silvia Flores-Osuna',
    'CSCI 6379 / CSCI 4353 Intro to Deep Learning, Fall 2026',
    'Department of Computer Science, The University of Texas Rio Grande Valley',
    '{christian.saldana02, silvia.floresosuna01}@utrgv.edu',
]):
    para = p(text)
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.space_after = Pt(4)
    if i == 0:
        para.runs[0].font.size = Pt(16)
        para.runs[0].bold = True
p('Abstract. Separating individual nuclei is necessary for reliable cell counting, but touching nuclei and varied microscopy conditions make pixel overlap alone an incomplete measure of performance. We compared a compact U-Net followed by marker-controlled watershed with pretrained YOLOv8n-Seg on the 2018 Data Science Bowl dataset. Both pipelines used 536 training images, 67 validation images, and three training seeds; frozen models were evaluated on 106 scored stage-two images containing 3,716 nuclei. U-Net plus watershed achieved foreground Dice of 0.8489 ± 0.0076 and pooled instance F1 of 0.5988 ± 0.0141, compared with 0.8050 ± 0.0109 and 0.4414 ± 0.0544 for YOLO. It also processed images faster: 6.94 versus 16.77 ms per image. YOLO had higher recall and DSB mAP, while false detections on several low-count images reduced its pooled F1. Both pipelines missed and merged more nuclei in the high-count group. Watershed reduced merges but lowered F1 relative to connected components. These results favor different pipelines for different counting priorities; unequal resolution, pretraining, and training budgets limit conclusions about architecture alone.')
p('Index Terms. nucleus segmentation, U-Net, YOLOv8n-Seg, watershed, microscopy')
section = doc.add_section(WD_SECTION_START.CONTINUOUS)
cols = section._sectPr.find(qn('w:cols'))
cols.set(qn('w:num'), '2')
cols.set(qn('w:space'), '360')
footer = section.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
field = OxmlElement('w:fldSimple')
field.set(qn('w:instr'), 'PAGE')
footer._p.append(field)

h('I. Introduction')
p('Nucleus segmentation supports cell counting and microscopy analysis. Nuclei can touch, vary in appearance, or occupy only a few pixels. A model may recover most foreground pixels while merging neighboring nuclei or missing smaller ones. We therefore evaluate both pixel overlap and individual nucleus recovery.')
p('We compare two practical approaches: compact U-Net with marker-controlled watershed and pretrained YOLOv8n-Seg. U-Net predicts a foreground mask that needs instance separation; YOLO predicts instance masks directly. The comparison asks:')
for text in [
    'RQ1: How does the segmentation accuracy of lightweight YOLOv8n-Seg compare with a compact U-Net baseline?',
    'RQ2: What accuracy–speed tradeoff do the two pipelines offer for nucleus segmentation?',
    'RQ3: How does nucleus crowding affect missed and merged nuclei in each pipeline?',
]:
    p(text)
p('Our contributions are shared image partitions and native-resolution scoring (Sections III–V), a three-seed accuracy and timing comparison (Section VI), and a connected-components ablation using the same U-Net predictions (Section VI-D).')
p('For RQ1, U-Net had higher Dice and pooled F1, while YOLO had higher recall and DSB mAP. For RQ2, U-Net plus watershed was about 2.42 times faster under our timing procedure. For RQ3, both pipelines had more missed and merged nuclei in the high-count group, with YOLO recovering more nuclei there.')

h('II. Related Work')
p('Biomedical encoder–decoder models provide our starting point. Ronneberger, Fischer, and Brox [1] introduced U-Net, combining contextual features with precise localization through skip connections and showing that augmentation supports training with limited annotations. We use a smaller implementation and evaluate its instance-separation step explicitly. Caicedo et al. [2] showed that Data Science Bowl methods could generalize across diverse imaging experiments. Their separate evaluation study [3] measured accuracy, biologically relevant errors, and computational efficiency, finding that deep learning could halve relevant errors. These studies motivate our combination of overlap, instance, and error metrics rather than a pixel-only comparison.')
p('YOLO-based cell segmentation studies examine architectural improvements. Kang et al. [4] introduced attentional scale-sequence fusion in ASF-YOLO, reporting mask mAP of 0.887 and 47.3 FPS on Data Science Bowl images. Zhang et al. [5] combined multiscale fusion, adaptive kernels, and Soft-NMS in AKB-YOLO, reporting mask mAP50 of 95.0% and 38 FPS on glioma stem-cell images. We instead evaluate standard YOLOv8n-Seg. Their datasets, metrics, hardware, and timing boundaries differ, so those numbers are context rather than direct baselines.')
p('Crowding also changes the usefulness of a model. Sankaranarayanan et al. [6] compared tools across seven tissue types and approximately 20,000 nuclei. Mesmer had the best overall accuracy, while StarDist was faster but struggled in dense regions. We examine the same accuracy–speed concern in a smaller two-pipeline study, grouping images by nucleus count. Our contribution is a controlled comparison of established implementations, including postprocessing and error analysis, rather than a new segmentation architecture.')

h('III. Data')
p('We used BBBC038v1, the 2018 Data Science Bowl dataset, available from the Broad Bioimage Benchmark Collection under CC0 [7]. It contains microscopy images with varied organisms, stains, magnifications, and illumination. Each target mask identifies one nucleus. Table I gives verified image, instance, and foreground counts.')
caption('TABLE I. Final partitions. Foreground is the percentage of native-resolution pixels occupied by annotated nuclei.')
table(['Partition', 'Images', 'Nuclei', 'Foreground (%)'], [
    ['Training', '536', '22,843', '13.72'], ['Validation', '67', '3,348', '10.15'], ['Stage-two test', '106', '3,716', '10.78']])
p('Both models used the fixed seed-42 image split in experiments/shared_split.json. Training seeds changed initialization and stochastic training, not partition membership. The final comparison uses the same 106 stage-two test images for every pipeline and seed.')
p('We decoded released stage-two RLE answers for the 106 scored Private images and excluded 2,913 Ignored images. Checkpoints and watershed settings were fixed before decoding these labels and scoring. No image-ID or exact RGB duplicate was found between the stage-two test images and the stage-one images. Stage two includes experimental conditions absent from stage one [7]. Image-level checks do not establish specimen or patient independence.')
p('U-Net inputs were converted to RGB, resized to 128 × 128 with bilinear interpolation, and scaled to [0, 1]. Combined foreground masks used nearest-neighbor resizing. Horizontal and vertical training flips were independent, each with probability 0.5. YOLO used 640-pixel input sizing with Ultralytics resizing and padding. Each training nucleus became a normalized polygon from its largest external contour; contours with fewer than three points were omitted. Evaluation retained the original instance annotations for both methods, with predicted masks restored to native dimensions by nearest-neighbor interpolation.')

h('IV. Method')
h('A. Compact U-Net', 2)
p('Given an RGB image x, the task is to return individual binary nucleus masks and their foreground union. Our U-Net predicts a foreground probability pᵢ for each pixel i. Its target y is the union of all nucleus annotations. We implemented the PyTorch data loader, model, training loop, and postprocessing, following U-Net [1].')
p('The encoder widths are 20, 40, 80, and 160, with 320 bottleneck channels. Each block has two padded 3 × 3 convolutions with batch normalization and ReLU. Four 2 × 2 max-pooling layers downsample features; 2 × 2 transposed convolutions and skip connections restore resolution. A final 1 × 1 convolution and sigmoid produce probabilities. The model has 3,034,141 parameters and is trained from scratch.')
p('The objective equally weights mean binary cross-entropy and soft Dice loss:')
equation('L = 0.5 L_BCE + 0.5 L_Dice.                 (1)')
equation('L_Dice = 1 − (2Σᵢ pᵢyᵢ + ε)/(Σᵢ pᵢ + Σᵢ yᵢ + ε).  (2)')
p('Here ε = 10⁻⁶; Dice loss is calculated per image and averaged over the batch. BCE is averaged over pixels. Semantic targets do not directly teach separate instance labels.')
h('B. Instance separation and baseline', 2)
p('We threshold probabilities, fill holes, remove small components, and calculate a distance transform. Local maxima define markers, with at least one marker per foreground component. Scikit-image watershed [8] operates on the negative distance map with eight-neighbor connectivity. The simpler U-Net baseline labels connected foreground components directly. Both alternatives use the same probabilities, thresholds, and minimum areas.')
p('Validation-selected thresholds for seeds 42, 43, and 44 were 0.65, 0.45, and 0.55. All used minimum marker distance 4 pixels, minimum component area 4 pixels, and peak threshold 1.5 on the 128 × 128 grid. Figure 1 shows both pipelines.')
figure(OUT / 'report_pipeline.png', 'Fig. 1. Compact U-Net pipeline and its connected-component alternative. Both outputs are scored at the original image dimensions.')
h('C. YOLOv8n-Seg', 2)
p('We reused Ultralytics YOLOv8n-Seg and its pretrained yolov8n-seg.pt weights [9], adapting the output to one nucleus class. Its multiscale features support detection and a segmentation head that combines prototype masks with per-instance coefficients. The trained model has 3,390,771 parameters before inference fusion. Ultralytics supplies the box, classification, distribution-focal, and segmentation objectives; we did not replace its loss or architecture.')
p('At evaluation, confidence was 0.25, NMS IoU was 0.50, and maximum detections were 1,000. Native-resolution masks used retina_masks=True. Their union supplied foreground metrics. These settings were fixed before final testing.')

h('V. Experimental Setup')
h('A. Training and selection', 2)
p('Every method used seeds 42, 43, and 44. U-Net trained for 40 epochs with batch 8, AdamW, learning rate 0.001, and weight decay 0.01. ReduceLROnPlateau halved the learning rate after two non-improving validation epochs. There was no early stopping. The best checkpoint maximized validation Dice at threshold 0.5. Watershed calibration then maximized validation pooled instance F1 over 45 combinations: thresholds {0.35, 0.45, 0.50, 0.55, 0.65}, marker distances {3, 4, 5}, and minimum areas {4, 6, 10}; peak threshold stayed 1.5.')
p('YOLO fine-tuned for 100 epochs with batch 32 and four workers. Saved metadata records AdamW, initial learning rate 0.002, final-rate fraction 0.01, weight decay 0.0005, and three warmup epochs. The schedule was linear. Training used horizontal flips (0.5), HSV jitter (0.015, 0.7, 0.4), translation (0.1), scale variation (0.5), and mosaic, disabled in the last ten epochs. Patience was 100; all runs completed the budget. Best checkpoints used Ultralytics validation fitness.')
h('B. Metrics and compute', 2)
p('Foreground Dice and IoU average overlap across images. Hungarian matching assigns instances one-to-one at IoU ≥ 0.50. Precision, recall, and F1 pool TP, FP, and FN over all test images within each seed:')
equation('F1 = 2TP/(2TP + FP + FN).                    (3)')
p('False-negative rate is FN/(TP + FN). DSB mAP averages TP/(TP + FP + FN) over IoU thresholds 0.50–0.95 in steps of 0.05 and then over images. It is neither COCO AP nor Ultralytics validation mask mAP. A merge occurs when one prediction covers at least half of two or more targets. A split occurs when two or more predictions each have at least half of their area within one target.')
p('All reported spreads are sample standard deviations across three seed-level scores (denominator n − 1). Timing used an NVIDIA GeForce RTX 3060, batch 1, GPU warmup, and CUDA synchronization. It included image loading, preprocessing, inference, and postprocessing, excluding model loading, annotations, and scoring. We report mean ± standard deviation of the three per-seed median latencies.')
caption('TABLE II. Training wall time per run, in seconds. U-Net includes epoch validation but excludes watershed calibration; YOLO includes its trainer setup and validation.')
table(['Seed', 'U-Net (40 epochs)', 'YOLO (100 epochs)'], [[r['seed'], f"{r['unet']:.2f}", f"{r['yolo']:.2f}"] for r in [
    {'seed': seed, **{model: next(x['run_metadata']['training_seconds'] for x in json.loads((ROOT / 'results/pristine_stage2/run_provenance.json').read_text()) if x['method'] == model and x['seed'] == seed) for model in ('unet', 'yolo')}} for seed in (42, 43, 44)]])

h('VI. Results')
h('A. RQ1: Segmentation accuracy', 2)
p('U-Net achieved higher Dice and pooled instance F1, while YOLO achieved higher recall and DSB mAP. Table III includes the connected-component baseline. U-Net plus watershed reached Dice 0.8489 ± 0.0076 and F1 0.5988 ± 0.0141; YOLO reached 0.8050 ± 0.0109 and 0.4414 ± 0.0544. YOLO recall was 0.7416 ± 0.0096 versus 0.5918 ± 0.0223 for watershed.')
caption('TABLE III. Stage-two test results on 106 images, mean ± sample std across three seeds. CC = connected components; best means are bold. All metrics are unitless; higher is better.')
keys = ['mean_fg_dice', 'mean_fg_iou', 'f1', 'mean_average_precision']
names = [('connected_components', 'U-Net + CC'), ('watershed', 'U-Net + WS'), ('yolo', 'YOLOv8n-Seg')]
best = set()
for j, key in enumerate(keys, 1):
    maximum = max(METHODS[m][key]['mean'] for m, _ in names)
    best.update((i, j) for i, (m, _) in enumerate(names) if math.isclose(METHODS[m][key]['mean'], maximum))
table(['Method', 'Dice', 'IoU', 'Instance F1', 'DSB mAP'], [[label, *[stat(m, k) for k in keys]] for m, label in names], best)
p('The ranking changes because the metrics weight errors differently. YOLO produced many false detections on several images with few nuclei, which strongly penalized pooled F1. For example, seed 43 predicted 981 instances on image 0682759f…c2f1, which had three targets and no match at IoU ≥ 0.50. DSB mAP weights each image equally and therefore responds differently to these failures. We retained every scored image and kept all inference settings fixed.')
figure(OUT / 'report_main_results.png', 'Fig. 2. Final Dice, pooled instance F1, and per-seed median latency. Error bars show sample standard deviation across three training seeds.')
h('B. RQ2: Accuracy and speed', 2)
p('U-Net plus watershed was faster and had higher Dice and pooled F1 under the selected recipes. Median latency was 6.94 ± 0.06 ms/image, versus 16.77 ± 0.38 for YOLO, a ratio of about 2.42. Connected components took 5.34 ± 0.09 ms/image. Corresponding rates from median latency were 144.2, 59.7, and 187.4 images/s. YOLO offered higher recall instead. U-Net’s 128-pixel input versus YOLO’s 640-pixel sizing contributes to the speed difference; this is not an equal-resolution architecture benchmark.')
h('C. RQ3: Missed and merged nuclei', 2)
p('Both pipelines missed and merged more nuclei in the high-count group. Images were divided at the median of 22.5 annotated nuclei: 53 had at most 22 and 53 had at least 23. Table IV reports the paired group comparison. YOLO had fewer misses and merges in both groups, although its low-count false positives reduced overall F1. Count per image approximates crowding; it is not nuclei per unit area, and image size and imaging conditions may confound this comparison.')
caption('TABLE IV. Errors by nucleus-count group (53 images each), mean ± sample std across three seeds. FNR is unitless; merges are errors/image. Lower is better.')
table(['Pipeline / group', 'FNR', 'Merges/image'], [[label + ' / ' + group_label, stat(m, f'density_groups_2way.{group}.fnr'), stat(m, f'density_groups_2way.{group}.mean_merge_errors')] for m, label in [('watershed', 'U-Net + WS'), ('yolo', 'YOLO')] for group, group_label in [('Low-Density', 'low'), ('High-Density', 'high')]])
figure(OUT / 'report_count_errors.png', 'Fig. 3. Nucleus-count-stratified errors on stage two. Error bars show sample standard deviation across three seeds; groups use the same annotated counts for both models.')
h('D. Ablation and error analysis', 2)
p('Watershed reduced merges but lowered pooled F1 relative to connected components: 0.5988 versus 0.6194. Merge errors fell from 4.000 ± 0.134 to 2.541 ± 0.153 per image, while splits rose from 0.252 ± 0.054 to 3.899 ± 0.113. Recall increased, but precision fell from 0.744 ± 0.007 to 0.606 ± 0.006. Dice stayed unchanged because the foreground masks were shared. We retain the frozen primary pipeline and report this negative ablation.')

h('VII. Discussion and Limitations')
p('The main tradeoff is between reliable foreground coverage, missed nuclei, and false detections. U-Net gave stronger overlap and pooled F1 with lower latency. YOLO recovered more nuclei and had higher image-averaged DSB mAP, but a few severe false-positive failures hurt pooled counting performance. Watershed exchanged merges for splits and did not improve every metric. A counting workflow should therefore inspect instance errors alongside Dice.')
p('These findings cover one benchmark and three seeds. Resolution, pretraining, augmentation, and training duration differ, so the results cannot isolate architecture. Count-based groups do not measure spatial crowding directly. The final test measures generalization across imaging conditions, but the available records do not establish patient or specimen independence.')
p('The stage-two test has now been evaluated and should not guide further tuning without a new independent test set. Matched-resolution experiments and confidence calibration on validation images could clarify the observed accuracy–speed and false-positive tradeoffs.')

h('VIII. Conclusion')
p('On the final stage-two cohort, compact U-Net had higher Dice and pooled instance F1 and ran faster than YOLOv8n-Seg under the selected settings. YOLO had higher recall and DSB mAP and fewer missed and merged nuclei in high-count images. Watershed reduced merges but increased splits enough to lower F1 relative to connected components. The practical choice depends on which counting errors matter most; foreground overlap alone does not settle it.')
h('Team Contributions')
p('Christian Saldana: YOLO model development and writing. Silvia Flores-Osuna: U-Net model development and writing.')
h('AI Use Statement')
p('Codex assisted with code, debugging, experiment audits, evidence checks, literature verification, and drafting and editing this report. ChatGPT assisted with code and writing. The authors are responsible for the report and its results.')
h('Code and Data Availability')
p('Code, split manifests, protocols, and result summaries: https://github.com/mozzarellastix/kim-project. Data and released annotations: BBBC038v1 [7]. Raw data and checkpoints are excluded from GitHub and must be retained separately for inference reproduction.')
p('With archived outputs available, regenerate the main tables and figures without retraining or test inference:')
para = p('python evaluate_pristine_stage2.py --summarize-only')
for run in para.runs:
    run.font.name = 'Courier New'
    run.font.size = Pt(8)
p('Final evidence is in results/pristine_stage2/. Training seeds were 42, 43, and 44. Archived provenance records Python 3.12.3, PyTorch 2.15.0, torchvision 0.29.2, Ultralytics 8.4.216, NumPy 2.5.5, SciPy 1.18.1, and scikit-image 0.26.0 for evaluation. Saved run metadata and checkpoint hashes identify the reported models.')
h('References')
for ref in references:
    # Preserve the user's bibliography and fix its access date.
    p(ref.replace('Accessed: Dec. 03, 2026', 'Accessed: Dec. 7, 2026'), 'Bibliography')
p('[8] scikit-image contributors, “Watershed segmentation,” scikit-image 0.26.0 documentation. https://scikit-image.org/docs/stable/auto_examples/segmentation/plot_watershed.html (accessed Dec. 7, 2026).', 'Bibliography')
p('[9] Ultralytics, “YOLOv8,” model documentation and pretrained weights, 2023. https://docs.ultralytics.com/models/yolov8/ (accessed Dec. 7, 2026).', 'Bibliography')
doc.core_properties.title = 'Accuracy, Speed, and Crowding in Nucleus Segmentation'
doc.core_properties.author = 'Christian Saldana; Silvia Flores-Osuna'
doc.core_properties.subject = 'Team 10 final report; three-seed frozen stage-two comparison'
doc.save(source)

# Export source for a PDF preview: this host's LibreOffice omits native OMML.
preview = Document(source)
ns = {'m': 'http://schemas.openxmlformats.org/officeDocument/2006/math'}
for para in preview.paragraphs:
    for node in list(para._p.findall('m:oMathPara', ns)):
        text = ''.join(v.text or '' for v in node.findall('.//m:t', ns))
        para._p.remove(node)
        run = para.add_run(text)
        run.font.name = 'Cambria Math'
        run.font.size = Pt(9)
tmp = Path('/tmp/kim-final-report-preview')
tmp.mkdir(exist_ok=True)
preview.save(tmp / 'project_report.docx')
print('Saved', source)
print('Words:', len(' '.join(p.text for p in doc.paragraphs).split()))
