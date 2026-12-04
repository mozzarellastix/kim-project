"""Build Silvia's U-Net sections from the preserved experimental records."""
from pathlib import Path
import json
import math
from docx import Document
from docx.shared import Inches, Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports'
summary = json.loads((ROOT/'results/pristine_stage2/seed_summary.json').read_text())
study = json.loads((ROOT/'results/unet_boundary_study/study.json').read_text())
methods = summary['methods']
text = []
doc = Document()
section = doc.sections[0]
section.top_margin = section.bottom_margin = Inches(.7)
section.left_margin = section.right_margin = Inches(.7)
normal = doc.styles['Normal']
normal.font.name = 'Times New Roman'
normal.font.size = Pt(11)
normal.paragraph_format.space_after = Pt(6)
for style in ('Heading 1','Heading 2','Heading 3'):
    doc.styles[style].font.name='Times New Roman'
    doc.styles[style].font.color.rgb = __import__('docx').shared.RGBColor(0,0,0)
    doc.styles[style].paragraph_format.keep_with_next=True
footer = section.footer.paragraphs[0]
footer.alignment=2
footer.add_run('U-Net methodology and results • ')
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)

def p(s):
    doc.add_paragraph(s);text.append(s+'\n')
def h(s, level=1):
    doc.add_heading(s,level);text.append(s+'\n')
def equation(s):
    para=doc.add_paragraph()
    para.alignment=1
    omath=OxmlElement('m:oMathPara');mathnode=OxmlElement('m:oMath')
    run=OxmlElement('m:r');node=OxmlElement('m:t');node.text=s
    run.append(node);mathnode.append(run);omath.append(mathnode);para._p.append(omath)
    text.append(s+'\n')
def stat(method, metric):
    v=methods[method][metric];return f'{v["mean"]:.4f} ± {v["std"]:.4f}'
def table(caption,headers,rows,best=None):
    p(caption)
    t=doc.add_table(rows=1,cols=len(headers));t.style='Table Grid'
    for c,label in zip(t.rows[0].cells,headers):
        c.text=label
        for r in c.paragraphs[0].runs:r.bold=True
    repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
    for i,row in enumerate(rows):
        cells=t.add_row().cells
        for j,value in enumerate(row):
            cells[j].text=str(value)
            for para in cells[j].paragraphs:
                para.paragraph_format.space_after=Pt(3)
                for run in para.runs:
                    run.font.size=Pt(9)
                    if best and (i,j) in best:run.bold=True
    text.append(' | '.join(headers))
    text.extend(' | '.join(map(str,row)) for row in rows);text.append('')
def figure(path,caption,width=7):
    doc.add_picture(str(path),width=Inches(width));p(caption)
    text.append('Figure file: '+str(path.relative_to(ROOT))+'\n')

h('Compact U-Net: Methodology and Results')
p('Silvia Flores-Osuna — U-Net sections for the team report')
h('IV. Method')
h('A. Compact U-Net',2)
p('We used a compact U-Net to identify nucleus pixels, followed by watershed to separate individual nuclei. For an input image x, the network predicts a foreground probability p at each pixel. The training target y is the combined binary mask of all annotated nuclei in the image. After postprocessing, each predicted nucleus receives its own label, and background pixels are labeled zero.')
p('Our PyTorch model follows the U-Net encoder–decoder design with skip connections [1]. The encoder has channel widths of 20, 40, 80, and 160, with 320 channels at the bottleneck. Each block uses two padded 3 × 3 convolutions, each followed by batch normalization and ReLU. Four 2 × 2 max-pooling layers reduce the image resolution. The decoder uses 2 × 2 transposed convolutions and combines its features with the matching encoder features through skip connections. A final 1 × 1 convolution and sigmoid produce the foreground probabilities.')
p('We trained the model from scratch. It has 3,034,141 parameters, slightly fewer than the 3,390,771 parameters in YOLOv8n-Seg. This kept the U-Net small enough for our comparison of lightweight models. Our implementation includes the data loader, training code, and postprocessing; the architecture follows the established U-Net design.')
p('We converted images to RGB, resized them to 128 × 128 using bilinear interpolation, and divided pixel values by 255. The combined training masks were resized with nearest-neighbor interpolation. The training loss gave equal weight to binary cross-entropy and soft Dice loss:')
equation('L = 0.5 L_BCE + 0.5 L_Dice.                                      (1)')
equation('L_Dice = 1 − (2 Σ_i p_i y_i + ε)/(Σ_i p_i + Σ_i y_i + ε).        (2)')
p('In these equations, i indexes pixels, L_BCE is the mean binary cross-entropy, and ε = 10⁻⁶ prevents division by zero. We calculated Dice loss for each image and averaged it over the batch. Because the target combines all nuclei into one foreground mask, the network does not directly learn a separate label for each nucleus.')

fig,ax=plt.subplots(figsize=(11,1.8));ax.set_xlim(0,11);ax.set_ylim(0,1.8);ax.axis('off')
labels=['RGB image\n128 × 128','Compact U-Net\n3.03 M parameters','Foreground\nprobabilities','Threshold +\nwatershed','Instance labels\nnative resolution']
for i,label in enumerate(labels):
    x=.1+2.2*i
    ax.add_patch(FancyBboxPatch((x,.48),1.95,.85,boxstyle='round,pad=.03',facecolor='#e9eef5',edgecolor='#344861'))
    ax.text(x+.975,.9,label,ha='center',va='center',fontsize=10)
    if i<4:ax.annotate('',xy=(x+2.16,.9),xytext=(x+1.97,.9),arrowprops={'arrowstyle':'->','color':'#344861'})
fig.tight_layout();pipeline=OUT/'unet_pipeline.png';fig.savefig(pipeline,dpi=200,bbox_inches='tight');plt.close(fig)
figure(pipeline,'Fig. 1. U-Net instance-segmentation pipeline. Connected components replace watershed in the postprocessing ablation.')

h('B. Separating individual nuclei',2)
p('To obtain individual nuclei, we thresholded the probability map, filled holes, and removed small foreground components. We calculated a distance transform and used its local maxima as watershed markers, ensuring that each foreground component had at least one marker. We then applied scikit-image watershed to the negative distance map with eight-neighbor connectivity [2]. Before scoring, we resized the instance labels to the original image dimensions using nearest-neighbor interpolation.')
p('We chose watershed settings on the validation set for each seed. Seeds 42, 43, and 44 used foreground thresholds of 0.65, 0.45, and 0.55, respectively. The remaining settings were the same: minimum marker distance 4, minimum component area 4, and distance-peak threshold 1.5, measured on the 128 × 128 input grid. We also evaluated connected components as a simpler alternative to watershed. This used the same probability maps, thresholds, and minimum areas, but assigned one label to each connected foreground region.')

h('V. Experimental Setup')
h('A. Data and model selection',2)
p('We used the 2018 Data Science Bowl dataset, available as BBBC038v1 under CC0 [3]. Both models used the same 536 training images and 67 validation images. The original 67-image internal test set had been used in earlier validation work, and the 65 official stage-one test images had been evaluated during earlier experiments. For the final comparison, we used 106 scored stage-two images with 3,716 annotated nuclei. We decoded the released annotations from the official Private rows and excluded the 2,913 images marked Ignored before scoring.')
p('We checked the stage-two images against the 735 stage-one images used previously and found no matching image IDs or exact RGB duplicates. Stage two includes experimental conditions absent from stage one [3], allowing us to examine performance on a different set of microscopy images. These checks do not establish whether images come from independent patients or specimens.')
p('During development, we tested training duration, network width, input resolution, rotations, weight decay, encoder initialization, and postprocessing on the validation set. We changed these settings in stages. Training durations were 5, 20, and 40 epochs; input sizes were 128, 256, and 512 pixels; classic U-Net base widths were 8 and 20; and weight decay values were 0.01 and 0.001. At 256-pixel input, we also compared classic U-Net with randomly initialized and ImageNet-pretrained MobileNetV3-small encoders. We accepted a change if mean validation instance F1 increased by at least 0.005, at least two seeds improved, and mean Dice decreased by no more than 0.01. We also allowed the standard watershed backend to replace the earlier implementation if its mean F1 decreased by no more than 0.002, Dice stayed unchanged for every seed, and mean median postprocessing time decreased by at least 20%.')
p('The initial watershed search used probability thresholds {0.35, 0.45, 0.50, 0.55, 0.65}, marker distances {3, 4, 5}, and minimum areas {4, 6, 10}, with peak threshold 1.5. Later searches changed one parameter at a time: peak threshold 0.5–2, marker distance 1–5, probability threshold 0.30–0.70, and minimum area {1, 2, 4, 6, 10}. All searches used validation images. We fixed the selected model and each seed’s watershed settings before decoding the stage-two masks and evaluating the test set. We reused the trained checkpoints for this evaluation.')
h('B. Training and repeated runs',2)
p('We trained the selected U-Net with seeds 42, 43, and 44, using the same data split for every run. Training lasted 40 epochs with batch size 8 and AdamW, an initial learning rate of 0.001, and weight decay of 0.01. ReduceLROnPlateau monitored validation Dice with patience 2 and reduction factor 0.5. We applied horizontal and vertical flips independently, each with probability 0.5. We did not use early stopping. For each seed, we saved the checkpoint with the highest validation Dice at threshold 0.5, then selected its watershed settings on validation images.')
p('The selected U-Net runs used an NVIDIA GeForce RTX 3060, with preprocessed training arrays cached in memory. Training took 73.43, 73.36, and 73.48 seconds for seeds 42, 43, and 44. These times include the training loop and validation at each epoch, but exclude watershed calibration and final evaluation. Evaluation used PyTorch 2.15.0, NumPy 2.5.5, SciPy 1.18.1, and scikit-image 0.26.0.')
p('We kept the standard YOLOv8n-Seg architecture and its baseline training recipe. Changes to its code ensured that both models used the intended data split, recorded seeds and checkpoint information, and followed the same timing procedure. We did not run a separate YOLO improvement study. YOLO used 640-pixel input, pretrained weights, 100 epochs, and a different augmentation policy. These differences are part of the pipeline comparison and limit what we can attribute to architecture alone.')
h('C. Metrics and timing',2)
p('We measured foreground Dice and IoU to assess pixel overlap, and instance precision, recall, and F1 to assess individual nucleus recovery. Predicted and annotated nuclei were matched one-to-one using Hungarian matching at IoU ≥ 0.50. For each seed, we summed true positives, false positives, and false negatives across images and calculated:')
equation('F1 = 2TP/(2TP + FP + FN).                                      (3)')
p('Foreground Dice and IoU were averaged across images. For DSB-style mAP, we calculated TP/(TP + FP + FN) for each image at IoU thresholds from 0.50 to 0.95 in steps of 0.05, then averaged over thresholds and images. This differs from both COCO average precision and our pooled instance F1. False-negative rate was FN/(TP + FN). We counted a merge when one prediction covered at least half of two or more annotated nuclei. We counted a split when two or more predictions each had at least half of their area inside the same annotated nucleus.')
p('We report the mean and sample standard deviation of the three seed-level scores, using the n − 1 denominator. The connected-component comparison uses the same three U-Net checkpoints. We measured processing time on the RTX 3060 at batch size 1, after GPU warmup and with CUDA synchronization. Timing included image loading, preprocessing, inference, and postprocessing. It excluded model loading, training, annotation loading, and metric calculation. We took the median time across images for each seed, then reported the mean and sample standard deviation of those three medians.')

h('VI. Results')
h('A. RQ1: How does U-Net segmentation accuracy compare with YOLOv8n-Seg?',2)
p('U-Net plus watershed had higher foreground Dice and pooled instance F1 on the stage-two test images, while YOLO had higher recall and DSB-style mAP. As shown in Table II, U-Net reached Dice 0.8489 ± 0.0076 and instance F1 0.5988 ± 0.0141. YOLO reached 0.8050 ± 0.0109 and 0.4414 ± 0.0544, respectively. However, YOLO had higher DSB-style mAP, 0.4788 ± 0.0127 compared with 0.2960 ± 0.0047, and higher recall, 0.7416 ± 0.0096 compared with 0.5918 ± 0.0223. The two models therefore had different strengths.')
keys=['mean_fg_dice','mean_fg_iou','f1','mean_average_precision','median_time_ms']
names=[('connected_components','U-Net + CC'),('watershed','U-Net + watershed'),('yolo','YOLOv8n-Seg')]
rows=[[label,*[stat(method,key) for key in keys]] for method,label in names]
best=set()
for j,key in enumerate(keys,1):
    values=[methods[method][key]['mean'] for method,label in names]
    value=min(values) if key=='median_time_ms' else max(values)
    best.update((i,j) for i,v in enumerate(values) if math.isclose(v,value,abs_tol=1e-12))
table('TABLE II. Final stage-two results on 106 images: mean ± sample std across three seeds (42, 43, 44). Bold indicates the best mean in each column; lower latency is better. CC denotes connected components.', ['Method','Dice','IoU','Instance F1','DSB mAP','Median ms/image'],rows,best)
p('YOLO’s lower pooled F1 was mainly caused by false detections in images with few annotated nuclei. The 16 images containing four or fewer nuclei accounted for approximately 88% of its false positives across seeds. In one example, seed 43 predicted 981 instances in an image with three annotated nuclei, and none matched at IoU ≥ 0.50. These errors strongly affect F1 because it pools detections across images. DSB-style mAP gives each image equal weight, which helps explain the different ranking. We kept all scored images and did not adjust inference settings after seeing these results.')
figure(ROOT/'results/pristine_stage2/main_results.png','Fig. 2. Stage-two foreground Dice, pooled instance F1, and median latency. Error bars show sample standard deviation across three training seeds.')
h('B. RQ2: What accuracy–speed tradeoff does the compact U-Net offer?',2)
p('U-Net plus watershed processed images faster at batch size 1: 6.9354 ± 0.0634 ms per image, compared with 16.7674 ± 0.3833 ms for YOLO. The ratio of the mean median times was about 2.42. With connected components, U-Net took 5.3385 ± 0.0888 ms per image. The smaller U-Net input contributes to this comparison: these are processing times for the chosen pipelines, not measurements under matched input resolution.')
h('C. RQ3: How does crowding affect missed and merged nuclei?',2)
p('U-Net missed more nuclei and produced more merges in images with higher nucleus counts. We grouped images by the number of annotated nuclei, using this as a proxy for crowding. The median was 22.5 nuclei: 53 images contained at most 22, and 53 contained at least 23. As Table III shows, the false-negative rate increased from 0.2566 in the low-count group to 0.4342 in the high-count group. Merges also increased, from 0.2579 to 4.8239 per image.')
rows=[]
for group,label in [('Low-Density','Low count (≤22)'),('High-Density','High count (≥23)')]:
    rows.append([label,53,*[stat('watershed',f'density_groups_2way.{group}.{k}') for k in ('f1','fnr','mean_merge_errors')]])
table('TABLE III. U-Net plus watershed by annotated nucleus count: mean ± sample std across three seeds.', ['Group','Images','Instance F1','False-negative rate','Merges/image'], rows)
p('In the high-count group, YOLO missed fewer nuclei and produced fewer merges. Its false-negative rate was 0.2803 ± 0.0093, compared with 0.4342 ± 0.0242 for U-Net. YOLO also had 2.9937 ± 0.7408 merges per image, compared with 4.8239 ± 0.2888. Although U-Net had higher pooled F1 across the full test set, it recovered fewer nuclei in this group. Nuclei per image is not an area-normalized density measure, and image size and experimental conditions may also affect these differences.')
h('D. Postprocessing and boundary-loss ablations',2)
p('Watershed reduced merges, but connected components had higher overall instance F1 on the final test set: 0.6194 ± 0.0093 compared with 0.5988 ± 0.0141. With watershed, merge errors fell from 4.0000 ± 0.1337 to 2.5409 ± 0.1528 per image, while split errors rose from 0.2516 ± 0.0536 to 3.8994 ± 0.1126. Foreground Dice stayed the same because both methods used the same foreground mask. We kept watershed as the primary pipeline selected before testing and report connected components as an ablation.')
p('After the stage-two evaluation, we tested a boundary-weighted loss using training and validation images only. The aim was to give more weight to background gaps between nearby nuclei, following the motivation in the original U-Net paper [1]. We added a exp(−(d₁ + d₂)²/(2σ²)) to the BCE weight of background pixels, where d₁ and d₂ are distances to the nearest two distinct resized instance masks. We tested a = 5 and 10 with σ = 2 input pixels. BCE was normalized by the sum of weights; the Dice term and foreground targets stayed the same. We also kept the architecture, training settings, and each seed’s watershed parameters fixed. Our weighting adapts the paper’s idea, but does not reproduce its original loss or modified training labels.')
rows=[]
for trial,label in zip(study['trials'],['Baseline','Boundary weight 5','Boundary weight 10']):
    values=[]
    for key in ['mean_fg_dice','f1','mean_merge_errors','mean_split_errors']:
        v=trial['metrics'][key];values.append(f'{v["mean"]:.4f} ± {v["std"]:.4f}')
    rows.append([label,*values])
table('TABLE IV. Boundary-loss follow-up on 67 validation images only: mean ± sample std across three seeds. These are not test results.', ['Training loss','Dice','Instance F1','Merges/image','Splits/image'],rows)
p('Neither boundary weighting met our improvement rule. Weight 5 increased mean validation F1 by 0.0015, and weight 10 increased it by 0.0006; both were below the required 0.005 gain. Both reduced merges but increased splits. We kept the existing compact U-Net and stopped this experiment after the six planned 40-epoch runs. This does not mean further improvement is impossible. It means these two changes did not give enough validation improvement to replace the current model. We did not load or evaluate test images during this follow-up, or rerun the final comparison.')
p('Our conclusions are limited to the configurations and data we tested. We used one benchmark, three training seeds, and repeated validation searches. The earlier test exposure and the timing of the boundary-loss experiment are described above. The models also differ in input resolution, pretraining, augmentation, and training duration, so we cannot separate the effect of architecture from those choices. Future experiments could test explicit boundary or distance-map outputs, or train on image patches.')

h('References for these sections')
p('[1] O. Ronneberger, P. Fischer, and T. Brox, “U-Net: Convolutional Networks for Biomedical Image Segmentation,” arXiv:1505.04597, 2015. https://arxiv.org/abs/1505.04597')
p('[2] scikit-image contributors, “skimage.segmentation.watershed,” scikit-image 0.26.0 documentation. https://scikit-image.org/docs/0.26.x/api/skimage.segmentation.html#skimage.segmentation.watershed')
p('[3] Broad Bioimage Benchmark Collection, “BBBC038v1: Kaggle 2018 Data Science Bowl,” dataset and released annotations, CC0. https://bbbc.broadinstitute.org/BBBC038 (accessed Dec. 4, 2026).')
doc.core_properties.title='Compact U-Net: Methodology and Results'
doc.core_properties.author='Silvia Flores-Osuna'
doc.core_properties.subject='U-Net contribution to Team 10 report; methodology, setup, and results only'
doc.save(OUT/'Silvia_UNet_Methodology_Results.docx')
(OUT/'Silvia_UNet_Methodology_Results.txt').write_text('\n'.join(text))
print('Saved DOCX and plain-text sections. Word count:',len(' '.join(text).split()))

# LibreOffice on this host lacks equation rendering. Preserve native Word
# equations in the deliverable and create a text-equation copy for PDF export.
preview = Document(OUT/'Silvia_UNet_Methodology_Results.docx')
ns = {'m': 'http://schemas.openxmlformats.org/officeDocument/2006/math'}
for para in preview.paragraphs:
    nodes = para._p.findall('.//m:oMathPara', ns)
    if nodes:
        value = ''.join(node.text or '' for node in nodes[0].findall('.//m:t',ns))
        para._p.remove(nodes[0])
        run = para.add_run(value)
        run.font.name = 'Cambria Math'
        run.font.size = Pt(10)
pdf_source = Path('/tmp/kim-unet-report-pdf-source')
pdf_source.mkdir(exist_ok=True)
preview.save(pdf_source/'Silvia_UNet_Methodology_Results.docx')
