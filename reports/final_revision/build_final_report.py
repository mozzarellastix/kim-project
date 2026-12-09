"""Targeted template revision. Reads archived evidence; no training or inference."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np
from PIL import Image
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, Twips
from docx.text.paragraph import Paragraph

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
SOURCE=ROOT/'reports/project_report.revised.docx'
DEST=ROOT/'reports/project_report.final_revised.docx'
sys.path.insert(0,str(ROOT))
from src.unet.evaluate_watershed import load_target_instances

CORRECTED=HERE/'corrected_external_results'
EXTERNAL_SUMMARY=json.loads((CORRECTED/'summary.json').read_text())
EXT=EXTERNAL_SUMMARY['methods']
OLD=json.loads((ROOT/'results/pristine_stage2/seed_summary.json').read_text())['methods']


def stat(method,key,digits=3):
    d=EXT[method][key]
    return f"{d['mean']:.{digits}f} ± {d['std']:.{digits}f}"


def group_stat(method,group,key):
    d=EXTERNAL_SUMMARY['count_groups'][method][group][key]
    return f"{d['mean']:.3f} ± {d['std']:.3f}"


def pipeline_figure():
    fig,ax=plt.subplots(figsize=(3.5,3.35))
    ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    def node(x,y,text,color='#edf3f7',size=9):
        ax.text(x,y,text,ha='center',va='center',fontsize=size,
                bbox=dict(boxstyle='round,pad=.32',fc=color,ec='#536b7b',lw=.8))
    def arrow(a,b):ax.add_patch(FancyArrowPatch(a,b,arrowstyle='->',mutation_scale=10,color='#536b7b',lw=.8))
    node(.5,.94,'Microscopy image\nRGB preprocessing')
    node(.28,.73,'Compact U-Net\nForeground probability')
    node(.81,.73,'YOLOv8n-Seg\nInstance prediction')
    node(.15,.50,'Connected\ncomponents',size=8.8)
    node(.49,.50,'Marker-controlled\nwatershed',size=8.5)
    node(.84,.50,'Instance\nmasks',size=8.8)
    node(.5,.29,'Restore predictions to\noriginal image dimensions')
    node(.5,.085,'Common evaluation\nDice/IoU, instance F1, FNR\nmerges/splits, count MAE, latency',size=8.6)
    for a,b in [((.43,.88),(.28,.81)),((.62,.88),(.81,.81)),((.21,.65),(.15,.58)),
                ((.35,.65),(.49,.58)),((.81,.65),(.84,.58)),((.15,.43),(.38,.35)),
                ((.49,.43),(.49,.35)),((.84,.43),(.62,.35)),((.5,.22),(.5,.17))]:arrow(a,b)
    fig.subplots_adjust(left=.015,right=.985,top=.995,bottom=.005)
    fig.savefig(HERE/'figure1_complete_pipeline.png',dpi=350)
    fig.savefig(HERE/'figure1_complete_pipeline.pdf');plt.close(fig)


def diagnostic_figure():
    """Use the existing labeled worst-split case; deterministic ROI from saved masks."""
    selection=json.loads((ROOT/'results/supplementary_external/qualitative_selection.json').read_text())
    entry=next(x for x in selection['selection'] if 'watershed split' in x['reason'])
    image_id=entry['image_id'];folder=ROOT/'outputs/supplementary_external/original/unet/seed_42'
    with np.load(folder/'predictions'/f'{image_id}.npz') as z:
        shape=z['mask_shape'];ws=np.unpackbits(z['packed_masks'],axis=2,count=int(shape[2]))
        shape=z['cc_mask_shape'];cc=np.unpackbits(z['packed_cc_masks'],axis=2,count=int(shape[2]))
    with np.load(CORRECTED/f'{image_id}_annotation.npz') as saved:
        labels=saved['labels']
    truth=np.stack([labels==i for i in range(1,int(labels.max())+1)]).astype('uint8')
    # Same split criterion as the reported metric: >=50% of each prediction in GT.
    fractions=ws.reshape(len(ws),-1).astype('float32')@truth.reshape(len(truth),-1).astype('float32').T
    fractions/=ws.sum(axis=(1,2))[:,None]+1e-7
    counts=(fractions>=.5).sum(axis=0);target_index=int(np.argmax(counts))
    assert counts[target_index]>=2
    yy,xx=np.where(truth[target_index]);pad=18
    y0=max(0,int(yy.min())-pad);y1=min(truth.shape[1],int(yy.max())+pad+1)
    x0=max(0,int(xx.min())-pad);x1=min(truth.shape[2],int(xx.max())+pad+1)
    def colored(masks):
        labels=np.zeros(masks.shape[1:],dtype='int32')
        for i,m in enumerate(masks,1):labels[m>0]=i
        lut=plt.get_cmap('turbo')((np.arange(int(labels.max())+1)*.61803398875)%1)[:,:3];lut[0]=0
        return lut[labels]
    image=np.array(Image.open(ROOT/'data/supplementary_external'/image_id/'images'/f'{image_id}.png').convert('RGB'))
    panels=[image,colored(cc),colored(ws)]
    fig,axes=plt.subplots(1,3,figsize=(3.5,1.45))
    for ax,panel,title in zip(axes,panels,['Image + target','Connected comp.',f'Watershed ({counts[target_index]})']):
        ax.imshow(panel[y0:y1,x0:x1]);ax.contour(truth[target_index,y0:y1,x0:x1],levels=[.5],colors=['white'],linewidths=.9)
        ax.set_title(title,fontsize=8);ax.axis('off')
    fig.subplots_adjust(left=.01,right=.99,top=.83,bottom=.10,wspace=.06)
    fig.savefig(HERE/'figure6_split_diagnostic.png',dpi=400)
    fig.savefig(HERE/'figure6_split_diagnostic.pdf');plt.close(fig)
    result={'image_id':image_id,'source_selection':entry,'configuration':'original','seed':42,
            'target_index_zero_based':target_index,'predicted_fragments':int(counts[target_index]),
            'roi_native_xyxy':[x0,y0,x1,y1],'selection':'Existing split-diagnostic image retained; corrected target with most split fragments, first index wins ties; 18-pixel padding.',
            'display':'Same crop for all panels, all saved predictions retained in crop; white contour is the selected target, not a prediction.'}
    (HERE/'diagnostic_selection.json').write_text(json.dumps(result,indent=2))
    return result


def set_table_width(table,widths,font=9):
    """Set total, grid, and EACH cell width; setting grid alone is insufficient."""
    table.autofit=False
    total=round(sum(widths)*1440)
    exact_widths=[round(v*1440) for v in widths[:-1]]
    exact_widths.append(total-sum(exact_widths))
    pr=table._tbl.tblPr
    w=pr.find(qn('w:tblW'));w.set(qn('w:type'),'dxa');w.set(qn('w:w'),str(total))
    indent=pr.find(qn('w:tblInd'))
    if indent is None:indent=OxmlElement('w:tblInd');pr.append(indent)
    indent.set(qn('w:type'),'dxa');indent.set(qn('w:w'),'0')
    margins=pr.find(qn('w:tblCellMar'))
    if margins is None:margins=OxmlElement('w:tblCellMar');pr.append(margins)
    for side in ['left','right','top','bottom']:
        n=margins.find(qn('w:'+side))
        if n is None:n=OxmlElement('w:'+side);margins.append(n)
        n.set(qn('w:type'),'dxa');n.set(qn('w:w'),'40' if side in ['left','right'] else '25')
    for col,width in zip(table.columns,exact_widths):col.width=Twips(width)
    for i,row in enumerate(table.rows):
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        for j,(cell,width) in enumerate(zip(row.cells,exact_widths)):
            cell.width=Twips(width)
            if i==0:
                shade=cell._tc.get_or_add_tcPr().find(qn('w:shd'))
                if shade is None:shade=OxmlElement('w:shd');cell._tc.get_or_add_tcPr().append(shade)
                shade.set(qn('w:fill'),'E8E8E8')
            for p in cell.paragraphs:
                p.paragraph_format.space_after=Pt(1)
                p.paragraph_format.space_before=Pt(0)
                p.paragraph_format.keep_with_next=i<len(table.rows)-1
                p.paragraph_format.keep_together=True
                p.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 else WD_ALIGN_PARAGRAPH.CENTER
                for run in p.runs:run.font.size=Pt(font);run.bold=(i==0)


def mr(text):
    r=OxmlElement('m:r');pr=OxmlElement('w:rPr');size=OxmlElement('w:sz');size.set(qn('w:val'),'18');pr.append(size);r.append(pr)
    t=OxmlElement('m:t');t.text=text;r.append(t);return r


def sub(base,label):
    n=OxmlElement('m:sSub');e=OxmlElement('m:e');e.append(mr(base));s=OxmlElement('m:sub');s.append(mr(label));n.extend([e,s]);return n


def fraction(numerator,denominator):
    n=OxmlElement('m:f')
    for tag,parts in [('num',numerator),('den',denominator)]:
        element=OxmlElement('m:'+tag)
        for part in parts:element.append(mr(part) if isinstance(part,str) else part)
        n.append(element)
    return n


def replace_equations(doc):
    paragraphs=[p for p in doc.paragraphs if p._p.xpath('.//m:oMath')]
    assert len(paragraphs)==3
    parts=[
        [mr('L = 0.5 '),sub('L','BCE'),mr(' + 0.5 '),sub('L','Dice')],
        [sub('L','Dice'),mr(' = 1 − '),fraction(['2Σᵢ pᵢyᵢ + ε'],['Σᵢ pᵢ + Σᵢ yᵢ + ε'])],
        [mr('F1 = '),fraction(['2TP'],['2TP + FP + FN'])],
    ]
    for i,(p,terms) in enumerate(zip(paragraphs,parts),1):
        for n in list(p._p):
            if n.tag!=qn('w:pPr'):p._p.remove(n)
        p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        math=OxmlElement('m:oMath')
        for n in terms:math.append(n)
        p._p.append(math);run=p.add_run(f'   ({i})');run.font.size=Pt(9)
        p.paragraph_format.keep_together=True
        p.paragraph_format.space_after=Pt(4)


def main():
    pipeline_figure();diagnostic=diagnostic_figure()
    doc=Document(SOURCE);original=Document(SOURCE);p=list(doc.paragraphs);changes=[]
    def replace(i,text):
        changes.append({'paragraph':i,'before':p[i].text,'after':text});p[i].text=text
        for r in p[i].runs:r.font.size=Pt(9 if text.startswith(('Fig.','TABLE ')) else 10)
        if text.startswith('TABLE '):p[i].paragraph_format.keep_with_next=True
    def before(anchor,text,style='Normal'):
        e=OxmlElement('w:p');anchor._p.addprevious(e);q=Paragraph(e,anchor._parent);q.style=style;q.add_run(text)
        q.paragraph_format.space_after=Pt(4);return q
    def replace_picture(i,path,width=3.45):
        assert p[i]._p.xpath('.//w:drawing')
        for n in list(p[i]._p):
            if n.tag!=qn('w:pPr'):p[i]._p.remove(n)
        p[i].add_run().add_picture(str(path),width=Inches(width));p[i].paragraph_format.keep_with_next=True
    def section_break_before(anchor,columns):
        q=before(anchor,'');q.paragraph_format.space_after=Pt(0);q.paragraph_format.space_before=Pt(0)
        q.paragraph_format.line_spacing=Pt(1)
        sect=deepcopy(doc.sections[-1]._sectPr)
        sect.find(qn('w:cols')).set(qn('w:num'),str(columns));sect.find(qn('w:cols')).set(qn('w:space'),'360')
        kind=sect.find(qn('w:type'))
        if kind is None:kind=OxmlElement('w:type');sect.insert(0,kind)
        kind.set(qn('w:val'),'continuous');q._p.get_or_add_pPr().append(sect)
        return q

    replace(6,
        'Abstract. Accurate nucleus segmentation supports cell counting, but strong pixel overlap can conceal missed or merged nuclei. '
        'Using the 2018 Data Science Bowl dataset, we compared compact U-Net with marker-controlled watershed and pretrained YOLOv8n-Seg. '
        'Both used 536 training images, 67 validation images, and three seeds. A supplementary comparison trained both architectures from scratch with common 256 × 256 inputs and training settings. '
        'We evaluated the original models on 106 stage-two images and both configurations on 79 external fluorescence images. '
        f"U-Net had higher stage-two pooled instance F1 (0.599 versus 0.441). Externally, original pretrained YOLO achieved the highest pooled F1 ({EXT['original_yolo']['f1']['mean']:.3f} versus {EXT['original_watershed']['f1']['mean']:.3f}) and lowest count MAE ({EXT['original_yolo']['count_mae']['mean']:.2f} nuclei/image). "
        f"Controlled U-Net had slightly higher mean pooled F1 ({stat('controlled_watershed','f1')} versus {stat('controlled_yolo','f1')}), while controlled YOLO had higher mean-image F1 and lower count MAE. "
        'Comparable external latency favored U-Net by 1.82× under original configurations and 1.13× under controlled conditions. '
        'Higher nucleus counts were associated with higher false-negative rates and more merges. Watershed improved pooled F1 externally but reduced it on stage two. '
        'The preferred pipeline depends on the dataset, configuration, metric, and application errors; the combined controls do not isolate individual architectural or training factors.')
    gap=before(p[11],
        'Although previous studies demonstrate effective nucleus segmentation, differences in datasets, training procedures, and timing methods make their results difficult to compare directly. '
        'They do not establish how these compact U-Net and YOLO pipelines compare in segmentation accuracy, counting errors, and latency under common evaluation conditions. '
        'This matters because accurate foreground pixels do not necessarily imply accurate identification of individual nuclei.')
    replace(11,
        'We compare compact U-Net with marker-controlled watershed and pretrained YOLOv8n-Seg. U-Net predicts foreground probabilities that require instance separation; YOLO predicts instance masks directly. '
        'The supplementary controlled comparison and shared external evaluation examine whether the original findings persist under common conditions. We ask:')
    replace(14,'RQ3: How do missed and merged nuclei vary with nucleus count in each segmentation pipeline?')
    contribution_texts=[
        'Evaluate both models on shared data partitions using annotations at the original image resolutions (Sections III–V).',
        'Compare segmentation accuracy, counting errors, and processing time across three seeds under original and controlled configurations (Section VI).',
        'Evaluate watershed against connected components using identical U-Net predictions to isolate instance postprocessing (Section VI-D).']
    replace(15,'Our contributions are:')
    for text in contribution_texts:
        q=before(p[16],'• '+text);q.paragraph_format.left_indent=Inches(.12);q.paragraph_format.first_line_indent=Inches(-.12)
    replace(18,
        'Biomedical encoder–decoder architectures provide our starting point. Ronneberger, Fischer, and Brox [1] introduced U-Net, using skip connections to combine contextual features with precise localization. '
        'They showed that augmentation supports training with limited annotations. We retain this design in a smaller network and evaluate its instance-separation step explicitly.')
    before(p[19],
        'Generalization and error measurement motivate our evaluation. Caicedo et al. [2] showed that Data Science Bowl models could generalize across imaging experiments. '
        'Their separate study [3] compared segmentation accuracy, biologically relevant errors, and computational efficiency; deep learning reduced some relevant errors by half. '
        'We therefore measure foreground Dice/IoU, instance F1, missed nuclei, merges, splits, count errors, and processing time rather than relying on pixel overlap alone.')
    replace(19,
        'YOLO-based studies seek both accuracy and computational efficiency. Kang et al. [4] introduced attentional scale-sequence fusion in ASF-YOLO, reporting mask mAP50 of 0.887 and 47.3 FPS on Data Science Bowl images. '
        'Zhang et al. [5] combined multiscale fusion, adaptive kernels, and Soft-NMS in AKB-YOLO, reporting mask mAP50 of 95.0% and 38 FPS on glioma stem-cell images. '
        'We evaluate standard YOLOv8n-Seg rather than these architectural modifications. Their datasets, metrics, hardware, and timing procedures differ, so published numbers are context rather than direct baselines.')
    replace(20,
        'Crowding motivates analysis of missed and merged nuclei. Sankaranarayanan et al. [6] compared tools across seven tissue types and approximately 20,000 nuclei. '
        'Mesmer had the highest overall accuracy, while StarDist was faster but struggled in dense regions. '
        'Our images are grouped by nucleus count, although a higher count does not necessarily mean that nuclei are more closely packed together.')
    before(p[21],
        'These studies motivate a joint assessment of accuracy, speed, and nucleus-level errors, but do not resolve the choice between the two implementations studied here under our data and evaluation conditions. '
        'We address this practical gap with three-seed comparisons, an external cohort, controlled training, and a watershed ablation, without proposing a new architecture.')
    replace(22,
        'We used BBBC038v1, the 2018 Data Science Bowl dataset, available from the Broad Bioimage Benchmark Collection under CC0 [7]. '
        'Its stage1_train.zip and stage2_test_final.zip archives contain varied organisms, stains, magnifications, and illumination. '
        'Released stage2_solution_final.csv answers provide the final test annotations. Each instance mask identifies one nucleus. Dataset access: https://bbbc.broadinstitute.org/BBBC038.')
    replace(23,'TABLE I. Evaluation data. Foreground is the percentage of all native-resolution pixels covered by annotated nuclei. Counts describe the released masks used here.')
    replace(25,
        'Both models used the fixed seed-42 split in experiments/shared_split.json. Sorted IDs from 670 stage-one training images were shuffled with Python random.Random(42); 536 formed training and the remaining 134 were sorted and divided into 67 validation and 67 earlier internal-test images. '
        'Training seeds changed initialization and training randomness without changing these sets. Validation supplied checkpoint selection and calibration. '
        'The earlier internal test was used during development and is not the final test reported here. Every original pipeline and seed was evaluated on the same 106 stage-two images.')
    replace(26,
        'We decoded the released stage-two RLE answers for the 106 scored Private images, excluding the 2,913 officially Ignored images rather than filtering by performance. '
        'Checkpoint and postprocessing choices were fixed before annotation decoding and scoring. No image-ID or exact RGB duplicate was found against stage-one images. '
        'Stage two includes imaging conditions absent from stage one [7]; image-level checks do not establish patient or specimen independence.')
    foreground=json.loads((HERE/'external_foreground_statistics.json').read_text())
    replace(28,
        'The external cohort used all 79 paired raw images from Kromp et al. [8], downloaded as dataset.zip from BioStudies S-BSST265 (https://www.ebi.ac.uk/biostudies/studies/S-BSST265; CC0 in the archive readme). '
        'The released TIFF masks contain 7,813 instance regions; their pooled foreground percentage was calculated directly from existing annotations (Table I). '
        'Two images reuse label values across separate nuclei, so targets are distinct eight-connected regions within each label value. '
        'None of these images entered training, validation, or calibration. Original and controlled settings were fixed before external annotations were decoded. '
        'No exact or flagged near-duplicate images matched previously used DSB data. Both final cohorts have now been evaluated and are unavailable for further model selection.')
    replace(31,
        'Given an RGB microscopy image x, the task is to return binary masks {Mₖ} for individual nuclei at the original H × W dimensions and their foreground union. '
        'Our U-Net predicts a foreground probability pᵢ for each pixel i, with the union of all annotations as target y. '
        'The team’s implementation includes the PyTorch data loader, compact model, training loop, and postprocessing, following U-Net [1].')
    replace(38,
        'We threshold probabilities, fill holes, remove small components, and calculate a distance transform. Local maxima define markers, with at least one per foreground component. '
        'Scikit-image watershed [9] partitions the negative distance map with eight-neighbor connectivity. '
        'The simpler U-Net + connected-components baseline labels connected foreground regions directly. Both methods use the same probability maps, thresholds, and minimum areas, isolating watershed’s contribution. '
        'This remains a deep-learning pipeline; it does not isolate the benefit of deep learning over a separate classical segmentation method.')
    replace(39,
        'Original validation-selected thresholds for seeds 42, 43, and 44 were 0.65, 0.45, and 0.55. All used minimum marker distance 4 pixels, component area 4 pixels, and peak threshold 1.5 on the 128 × 128 grid. '
        'Figure 1 shows both architectures and common evaluation.')
    replace_picture(40,HERE/'figure1_complete_pipeline.png',3.5)
    replace(41,'Fig. 1. Complete experimental pipeline. U-Net + connected components is the simpler instance-separation baseline. Input settings differ by configuration (Table II); all outputs are restored to original dimensions for common scoring.')
    replace(48,
        p[48].text+' Original U-Net had no early stopping. Original YOLO used patience 100 and completed 100 epochs; controlled early stopping was disabled.')
    replace(51,
        'Dice and IoU measure foreground overlap; instance F1 measures individual nucleus identification. FNR, merges, and splits identify specific failures. Count MAE measures counting accuracy, and latency measures computational efficiency. '
        'Hungarian matching assigns instances one-to-one at IoU ≥ 0.50. Primary pooled F1 combines TP, FP, and FN over all images in each seed; mean-image F1 averages each image’s score:')
    replace(55,'TABLE II. (a) Original and controlled configurations. (b) Per-seed training wall time (seconds), including epoch validation and excluding postprocessing calibration; YOLO also includes trainer setup.')
    replace(57,
        p[57].text.replace('weight decay 0.01 on ordinary weights','weight decay 0.01 on ordinary weights and zero on biases/normalization weights')
        .replace('Each pipeline calibrated','Controlled horizontal/vertical flips were the only augmentations. Each pipeline calibrated'))
    replace(60,
        p[60].text.replace('The answer depends on the cohort and metric.','Neither pipeline consistently achieved the highest segmentation accuracy across datasets and evaluation metrics.'))
    replace(65,'Fig. 2. Original stage-two accuracy; error bars show sample SD across three seeds. Fig. 3 gives comparable timing; original timing values are retained separately in RQ2.')
    replace(66,
        f"On the external cohort, original pretrained YOLO instead led pooled F1 ({stat('original_yolo','f1')} versus {stat('original_watershed','f1')} for original watershed U-Net) "
        f"and had the lowest count MAE of all pipelines ({stat('original_yolo','count_mae',2)} nuclei/image; Table V). "
        f"With controlled training, U-Net had slightly higher mean pooled F1 ({stat('controlled_watershed','f1')} versus {stat('controlled_yolo','f1')}). "
        f"Controlled YOLO had higher mean-image F1 ({stat('controlled_yolo','mean_image_f1')} versus {stat('controlled_watershed','mean_image_f1')}) "
        f"and lower count MAE ({stat('controlled_yolo','count_mae',2)} versus {stat('controlled_watershed','count_mae',2)}). "
        'These differences show why overlap, instance recovery, and counting accuracy should be assessed separately.')
    replace(74,'TABLE IV. Stage-two errors by nucleus-count group (53 images each), mean ± sample SD across three seeds. FNR is unitless; merges are errors/image. Lower is better; bold means are best within each count group.')
    replace(78,
        'The external median was 38 nuclei (41 low-count and 38 high-count images). '
        f"Controlled U-Net FNR rose from {group_stat('controlled_watershed','low','global_fnr')} to {group_stat('controlled_watershed','high','global_fnr')}, "
        f"and controlled YOLO from {group_stat('controlled_yolo','low','global_fnr')} to {group_stat('controlled_yolo','high','global_fnr')}. "
        f"Merges/image rose from {group_stat('controlled_watershed','low','mean_merge_errors')} to {group_stat('controlled_watershed','high','mean_merge_errors')} for U-Net "
        f"and from {group_stat('controlled_yolo','low','mean_merge_errors')} to {group_stat('controlled_yolo','high','mean_merge_errors')} for YOLO. "
        'The same direction held for original models. These are count associations, not causal crowding effects. More nuclei also provide more opportunities for merges, so merges/image is not a per-nucleus risk estimate.')
    replace(80,
        p[80].text+' Watershed can create multiple markers inside one irregular nucleus, reducing merges while introducing splits and false-positive instances. A recall gain therefore need not outweigh the precision loss.')
    replace(81,
        'On the external cohort, watershed increased pooled F1 over connected components for both configurations while still reducing merges and increasing splits (Table V). '
        'The balance between separating touching nuclei and subdividing single nuclei therefore differed by cohort. '
        'Figure 5 gives the existing controlled-model examples. Figure 6 shows a labeled split diagnostic from saved original-model predictions; the supplementary figure retains all configurations and failure cases.')
    replace(82,'TABLE V. Shared external cohort, 79 images: mean ± sample SD over three seeds. CC = connected components; WS = watershed. Count MAE: nuclei/image. Latency: visualization-free ms/image. Bold indicates best means within each configuration (higher Dice/F1; lower MAE/latency), including ties.')
    replace(84,'Fig. 5. External images and saved predictions, controlled models, seed 42. Rows: (a) Neuroblastoma_12 (22 nuclei), (b) Ganglioneuroblastoma_9 (83). Examples were selected by the original count-quantile rule without model scores and retained after annotation correction. Colors identify instances independently, not cross-panel matches.')
    q=before(p[85],'');q.paragraph_format.keep_with_next=True;q.add_run().add_picture(str(HERE/'figure6_split_diagnostic.png'),width=Inches(3.5))
    q=before(p[85],f"Fig. 6. Post-hoc split diagnostic, original U-Net, seed 42, external {diagnostic['image_id'].replace('kromp_','')}. White outlines one annotated nucleus; watershed produces {diagnostic['predicted_fragments']} fragments meeting the split criterion. Same crop in every panel. The previously chosen diagnostic image and maximum-fragment target define this example, not a representative sample.")
    for r in q.runs:r.font.size=Pt(8.5)
    before(p[90],
        'Future work could vary input resolution, pretraining, and training procedures separately, measure nuclear density and neighbor distances directly, and assess additional datasets and training runs. '
        'Any further model development should use fresh held-out evaluation data rather than repeatedly selecting configurations on the current test sets.')
    replace(91,p[91].text.replace('The three research questions support application-specific pipeline choices.',
        'Accurate nucleus segmentation requires identifying individual nuclei while maintaining reasonable processing times.')
        .replace('0.821 versus 0.503',f"{EXT['original_yolo']['f1']['mean']:.3f} versus {EXT['original_watershed']['f1']['mean']:.3f}")
        .replace('MAE 10.20',f"MAE {EXT['original_yolo']['count_mae']['mean']:.2f}")
        .replace('0.523 versus 0.491',f"{EXT['controlled_watershed']['f1']['mean']:.3f} versus {EXT['controlled_yolo']['f1']['mean']:.3f}"))
    replace(95,p[95].text.replace('prepared the final report revisions','prepared the report revisions, template-compliance checks, and final document layout'))
    replace(97,
        'Project repository: https://github.com/mozzarellastix/kim-project (the configured Git remote). '
        'Data access is given in Section III and [7], [8]. The local project archive contains split manifests, configurations, checkpoints, predictions, and result summaries. '
        'Raw data and checkpoints are excluded from GitHub and must be supplied separately; supplementary changes also require repository synchronization before public reproduction.')
    replace(98,'To regenerate tables from archived results without training or test inference:')
    replace(101,
        'Corrected external tables: python reports/final_revision/regenerate_tables.py --output-dir /tmp/kim-final-tables. '
        'Original training/selection commands are recorded in experiments/UNET_IMPROVEMENT_REPRODUCTION.txt; controlled training is documented in experiments/MATCHED_RESOLUTION_PROTOCOL.txt with run_matched_resolution.py. '
        'These training/evaluation workflows are distinct from table regeneration and require the archived data and weights. '
        'Original results and calibration records remain in results/ and outputs/. Corrected external metrics and annotation-correction provenance are in reports/final_revision/corrected_external_results/. '
        'Only existing predictions were rescored; models, thresholds, and recorded timings were unchanged. Full curves and corrected qualitative comparisons: reports/supplementary_figures.final_revised.pdf.')

    tables=list(doc.tables);assert len(tables)==6
    data,config,times,stage,groups,external=tables
    row=data.add_row().cells
    for c,t in zip(row,['External fluorescence','79','7,813',f"{foreground['foreground_percentage']:.2f}"]):c.text=t
    corrected_methods=['original_connected_components','original_watershed','original_yolo','controlled_connected_components','controlled_watershed','controlled_yolo']
    for row,method in zip(external.rows[1:],corrected_methods):
        for cell,key in zip(row.cells[1:],['mean_fg_dice','f1','count_mae','median_time_ms']):
            cell.text=stat(method,key,2 if key in ['count_mae','median_time_ms'] else 3)
    set_table_width(data,[1.4,.5,.7,.9])
    set_table_width(config,[1.45,1.8,1.8,2.2])
    set_table_width(times,[.65,1.65,1.65,1.65,1.65])
    set_table_width(stage,[.85,.6,.6,.75,.7])
    set_table_width(groups,[1.6,.8,1.1])
    set_table_width(external,[2.1,1.18,1.18,1.33,1.46])
    # Recreate all best-value emphasis from archived means, never from rank wishes.
    for j,key in enumerate(['mean_fg_dice','mean_fg_iou','f1','mean_average_precision'],1):
        values=[OLD[m][key]['mean'] for m in ['connected_components','watershed','yolo']]
        for row,value in zip(stage.rows[1:],values):
            for r in row.cells[j].paragraphs[0].runs:r.bold=abs(value-max(values))<1e-12
    for group_indices in [[1,3],[2,4]]:
        for col in [1,2]:
            best=min(float(groups.rows[i].cells[col].text.split('±')[0]) for i in group_indices)
            for i in group_indices:
                for r in groups.rows[i].cells[col].paragraphs[0].runs:r.bold=float(groups.rows[i].cells[col].text.split('±')[0])==best
    names=['original_connected_components','original_watershed','original_yolo','controlled_connected_components','controlled_watershed','controlled_yolo']
    for first,last in [(0,3),(3,6)]:
        for col,key in enumerate(['mean_fg_dice','f1','count_mae','median_time_ms'],1):
            values=[EXT[name][key]['mean'] for name in names[first:last]]
            best=(max if col<3 else min)(values)
            for index,value in enumerate(values,first+1):
                for r in external.rows[index].cells[col].paragraphs[0].runs:r.bold=abs(value-best)<1e-12
    # Put configuration and timing together in Training and selection, spanning
    # the full text width. The template's two-column body resumes afterwards.
    p[50]._p.addprevious(p[57]._p)
    for node in [p[55]._p,config._tbl,times._tbl]:p[50]._p.addprevious(node)
    section_break_before(p[55],2);section_break_before(p[50],1)
    section_break_before(p[82],2);section_break_before(p[83],1)
    replace_equations(doc)
    for q in doc.paragraphs:
        if q.style.name=='Normal' and q.text.startswith(('Fig.','TABLE ')):
            for r in q.runs:r.font.size=Pt(8.5)
    assert doc.paragraphs[0].text==original.paragraphs[0].text
    questions=[q.text for q in doc.paragraphs if q.text.startswith(('RQ1:','RQ2:','RQ3:'))]
    old_questions=[q.text for q in original.paragraphs if q.text.startswith(('RQ1:','RQ2:','RQ3:'))]
    assert questions[:2]==old_questions[:2] and len(questions)==3
    assert p[93].text==original.paragraphs[93].text
    assert len(doc.inline_shapes)==6 and len(doc.element.xpath('//m:oMath'))==3
    abstract=next(q.text for q in doc.paragraphs if q.text.startswith('Abstract.'))
    assert 150<=len(abstract.split())-1<=250 and not re.search(r'\[\d+\]',abstract)
    # Original model-result cells stay unchanged, apart from formatting.
    for index in [3,4]:
        assert [[c.text for c in r.cells] for r in doc.tables[index].rows]==[[c.text for c in r.cells] for r in original.tables[index].rows]
    doc.save(DEST)
    (HERE/'text_changes.json').write_text(json.dumps(changes,indent=2,ensure_ascii=False))
    (HERE/'document_checks.json').write_text(json.dumps({'source':str(SOURCE.relative_to(ROOT)),
        'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'destination':str(DEST.relative_to(ROOT)),
        'title_preserved':True,'RQ1_RQ2_exact':True,'RQ3_old':old_questions[2],'RQ3_revised':questions[2],
        'abstract_words':len(abstract.split())-1,'native_editable_equations':3,'figures':6,
        'original_stage2_result_table_values_preserved':True,'author_contributions_unchanged':True,
        'external_results_corrected_from_saved_predictions':True,'external_corrected_nuclei':7813,
        'external_foreground_percent_added':foreground['foreground_percentage'],
        'single_column_width_inches':3.5,'full_width_tables':['II(a)','II(b)','V'],'full_width_inches':7.25},indent=2))
    print('Saved',DEST,'abstract words',len(abstract.split())-1)


if __name__=='__main__':main()
