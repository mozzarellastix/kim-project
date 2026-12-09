"""Targeted submission edits; reads existing evidence and writes separate files."""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.text.paragraph import Paragraph

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from src.unet.evaluate_watershed import load_target_instances

SOURCE=ROOT/'reports/project_report.with_supplement.docx'
DEST=ROOT/'reports/project_report.revised.docx'
EXT=json.loads((ROOT/'results/supplementary_external/summary.json').read_text())['methods']
OLD=json.loads((ROOT/'results/pristine_stage2/seed_summary.json').read_text())['methods']


def stat(method,key,digits=3):
    d=EXT[method][key]
    return f"{d['mean']:.{digits}f} ± {d['std']:.{digits}f}"


def figures():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8})
    # Retain stage-two accuracy; report the unequal-boundary latency in RQ2 text.
    fig,axes=plt.subplots(2,1,figsize=(3.45,2.08),layout='constrained')
    methods=['connected_components','watershed','yolo']
    names=['U-Net + CC','U-Net + WS','YOLOv8n-Seg']
    for ax,key,label in zip(axes,['mean_fg_dice','f1'],['Foreground Dice','Pooled instance F1']):
        for i,m in enumerate(methods):
            d=OLD[m][key]
            ax.errorbar(d['mean'],i,xerr=d['std'],fmt='o',capsize=2,color=['#607f8c','#176386','#cc8125'][i],ms=4)
        ax.set_yticks(range(3),names);ax.invert_yaxis();ax.set_xlabel(label,labelpad=2)
        ax.spines[['top','right']].set_visible(False)
        ax.set_xlim(0,1 if key!='median_time_ms' else 20)
    fig.savefig(HERE/'figure2_stage2.png',dpi=300);fig.savefig(HERE/'figure2_stage2.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(3.45,1.80),layout='constrained')
    for offset,model,label,color in [(-.13,'watershed','U-Net + WS','#176386'),(.13,'yolo','YOLOv8n-Seg','#cc8125')]:
        values=[EXT[f'{r}_{model}']['median_time_ms'] for r in ['original','controlled']]
        ax.errorbar([v['mean'] for v in values],np.arange(2)+offset,xerr=[v['std'] for v in values],
                    fmt='o',capsize=3,label=label,color=color,ms=4)
    ax.set_yticks([0,1],['Original','Controlled']);ax.invert_yaxis()
    ax.set_xlabel('Median pipeline latency (ms/image)');ax.set_xlim(0,80)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(fontsize=7.5,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    fig.savefig(HERE/'figure4_external_latency.png',dpi=300);fig.savefig(HERE/'figure4_external_latency.pdf');plt.close(fig)
    manifest=json.loads((ROOT/'results/supplementary_external/qualitative_selection.json').read_text())
    ids=[manifest['selection'][i]['image_id'] for i in [0,2]]
    fig,axes=plt.subplots(2,4,figsize=(3.45,2.05))
    def colored(masks):
        labels=np.zeros(masks.shape[1:],dtype='int32')
        for i,m in enumerate(masks,1):labels[m>0]=i
        cmap=plt.get_cmap('turbo')((np.arange(int(labels.max())+1)*.61803398875)%1)[:,:3];cmap[0]=0
        return cmap[labels]
    for row,image_id in enumerate(ids):
        root=ROOT/'data/supplementary_external'/image_id
        original=np.array(Image.open(root/'images'/f'{image_id}.png').convert('RGB'))
        targets=np.stack(load_target_instances(root)).astype('uint8')
        panels=[original,colored(targets)]
        for model in ['unet','yolo']:
            with np.load(ROOT/f'outputs/supplementary_external/controlled/{model}/seed_42/predictions/{image_id}.npz') as z:
                masks=np.unpackbits(z['packed_masks'],axis=2,count=int(z['mask_shape'][2]))
            panels.append(colored(masks))
        for col,panel in enumerate(panels):
            axes[row,col].imshow(panel);axes[row,col].axis('off')
            if row==0:axes[row,col].set_title(['Image','Truth','U-Net + WS','YOLO'][col],fontsize=8,pad=4)
        axes[row,0].text(0,-.08,f"({chr(97+row)}) {len(targets)} nuclei",transform=axes[row,0].transAxes,fontsize=8,va='top')
    fig.subplots_adjust(left=.005,right=.995,top=.87,bottom=.11,wspace=.04,hspace=.35)
    fig.savefig(HERE/'figure5_predictions.png',dpi=450);fig.savefig(HERE/'figure5_predictions.pdf');plt.close(fig)
    (HERE/'main_figure_selection.json').write_text(json.dumps({'source_manifest':'results/supplementary_external/qualitative_selection.json',
        'indices':[0,2],'image_ids':ids,'seed':42,'configuration':'controlled','cohort':'S-BSST265',
        'selection':'Existing nearest-count-quantile examples at 0.2 and 0.8, no selection by model performance.',
        'display':'Full images, no crops; per-panel colors are instance identifiers, not cross-panel correspondences.'},indent=2))


def table_style(table,size=7.5):
    table.autofit=False
    for row in table.rows:
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_after=Pt(2)
                for run in p.runs:run.font.size=Pt(size)
    for cell in table.rows[0].cells:
        for run in cell.paragraphs[0].runs:run.bold=True


def main():
    figures()
    doc=Document(SOURCE);original=Document(SOURCE)
    paragraphs=list(doc.paragraphs);changes=[]
    def replace(index,text):
        p=paragraphs[index]
        assert p.text and not p._p.xpath('.//w:drawing')
        changes.append({'paragraph':index,'before':p.text,'after':text})
        p.text=text
        if text.startswith(('TABLE ','Fig. ')):
            for run in p.runs:run.font.size=Pt(8.5)
            if text.startswith('TABLE '):p.paragraph_format.keep_with_next=True
    def insert_before(anchor,text,caption=False):
        node=OxmlElement('w:p');anchor._p.addprevious(node);p=Paragraph(node,anchor._parent)
        p.style='Normal';p.add_run(text)
        if caption:
            for run in p.runs:run.font.size=Pt(8.5)
        return p
    def image_before(anchor,path,caption):
        p=insert_before(anchor,'');p.paragraph_format.keep_with_next=True
        p.add_run().add_picture(str(path),width=Inches(3.45))
        insert_before(anchor,caption,True)

    replace(6,
        'Abstract. Nucleus segmentation supports cell counting, but pixel overlap alone does not describe missed, merged, or split nuclei. '
        'We compared compact U-Net with marker-controlled watershed and pretrained YOLOv8n-Seg, then added a controlled comparison using scratch initialization, 256 × 256 inputs, and common training settings. '
        'Both experiments used 536 training images, 67 validation images, and three seeds. '
        'On 106 Data Science Bowl stage-two images, U-Net had higher pooled instance F1 (0.599 versus 0.441). '
        'On 79 external fluorescence images, the original pretrained YOLO instead achieved the highest pooled F1 (0.821 versus 0.503 for original U-Net) and lowest count MAE (10.20 nuclei/image). '
        'Under controlled conditions, U-Net had slightly higher mean pooled F1 (0.523 ± 0.016 versus 0.491 ± 0.007), while YOLO had higher mean-image F1 and lower count MAE. '
        'Visualization-free external timing showed U-Net remained faster, with latency ratios of 1.82× under original configurations and 1.13× under controlled conditions. '
        'Higher nucleus counts were associated with higher false-negative rates and more merges. Watershed improved pooled F1 externally but reduced it on stage two. '
        'Pipeline suitability therefore depends on configuration, cohort, metric, and application-specific errors; changing several factors together does not isolate architecture or resolution.')
    replace(11,
        'We compare two practical approaches: compact U-Net with marker-controlled watershed and pretrained YOLOv8n-Seg. '
        'U-Net predicts a foreground mask that needs instance separation; YOLO predicts instance masks directly. '
        'Because the original pipelines differed in resolution, initialization, and training settings, we added controlled training and evaluated both sets of models on the same external images. '
        'This tests whether the original accuracy, speed, and error findings persist under common conditions. The comparison asks:')
    replace(16,
        'For RQ1, U-Net had higher pooled F1 on stage two, but original pretrained YOLO led external pooled F1 and counting accuracy; controlled-model rankings depended on the metric. '
        'For RQ2, visualization-free external timing favored U-Net by 1.82× under original configurations and 1.13× under controlled conditions. '
        'For RQ3, higher nucleus counts were associated with higher false-negative rates and more merges per image.')
    replace(28,
        'The external cohort comprised all 79 paired raw images and 7,764 annotated nuclei from BioStudies S-BSST265 [8], a fluorescence microscopy collection. '
        'None entered training, validation, or calibration. All model settings were fixed before its annotation rasters were decoded. '
        'Image checks found no exact or flagged near-duplicate overlap with previously used DSB images. Both original and controlled models were evaluated on this same cohort; these scores remain separate from stage two.')
    replace(45,
        'Controlled inputs used identical PIL RGB conversion, bilinear square resizing to 256 × 256, and scaling to [0, 1], including YOLO validation. '
        'Each model retained its native training-mask representation, loss, and decoder. Predictions were restored by nearest-neighbor interpolation and scored against native-resolution annotations.')
    replace(48,
        'Table II summarizes the original and controlled configurations. Original U-Net used AdamW with learning rate 0.001 and weight decay 0.01. '
        'ReduceLROnPlateau halved the learning rate after two non-improving validation epochs. '
        'Watershed calibration maximized validation pooled instance F1 over 45 combinations: thresholds {0.35, 0.45, 0.50, 0.55, 0.65}, marker distances {3, 4, 5}, and minimum areas {4, 6, 10}; peak threshold stayed 1.5.')
    replace(49,
        'Original YOLO used AdamW with initial learning rate 0.002, final-rate fraction 0.01, weight decay 0.0005, and three warmup epochs followed by a linear schedule. '
        'Augmentation included horizontal flips (0.5), HSV jitter (0.015, 0.7, 0.4), translation (0.1), scale variation (0.5), and mosaic, disabled for the last ten epochs. '
        'All original and controlled runs completed their stated budgets; original YOLO checkpoints used Ultralytics validation fitness.')
    replace(51,
        'Foreground Dice and IoU are averaged across images. Hungarian matching assigns instances one-to-one at IoU ≥ 0.50. '
        'Primary pooled instance F1 combines TP, FP, and FN across all images within each seed; mean-image F1 instead averages the individual image scores:')
    replace(53,
        'False-negative rate (FNR) is FN/(TP + FN). DSB mAP averages TP/(TP + FP + FN) over IoU thresholds 0.50–0.95 in steps of 0.05 and then over images; it differs from COCO AP and Ultralytics mask mAP. '
        'A merge occurs when one prediction covers at least half of two or more targets. A split occurs when two or more predictions each have at least half of their area within one target. '
        'Count MAE averages |predicted count − annotated count| across images.')
    replace(54,
        'Values are mean ± sample standard deviation across three training seeds (denominator n − 1). '
        'Batch-one timing used an NVIDIA GeForce RTX 3060, warmup, and CUDA synchronization. '
        'Comparable external timing included input loading, preprocessing, inference, and native instance output conversion, excluding model loading, annotations, scoring, visualization, and compression. '
        'Reported latency is the mean of three per-seed medians; speed ratios divide YOLO by U-Net latency. The earlier stage-two YOLO timer included heatmap rendering.')
    replace(55,
        'TABLE II. (a) Configuration overview. Original models were also evaluated externally. (b) Training wall time (s) for seeds 42–44, including epoch validation and excluding postprocessing calibration; YOLO also includes trainer setup.')
    config=doc.add_table(rows=1,cols=4)
    entries=[['Setting','Original U-Net','Original YOLO','Controlled: both'],
        ['Input','128² square','640 sizing; padding','256² square'],
        ['Initialization','Scratch','Pretrained','Scratch'],
        ['Epochs / batch','40 / 8','100 / 32','100 / 8'],
        ['Checkpoint','Best val. Dice','Best val. fitness','Final epoch 100'],
        ['Calibration','45 watershed settings','Fixed conf./NMS','45 settings each']]
    for cell,text in zip(config.rows[0].cells,entries[0]):cell.text=text
    for values in entries[1:]:
        for cell,text in zip(config.add_row().cells,values):cell.text=text
    for col in config.columns:col.width=Inches(3.45/4)
    table_style(config,8)
    for cell in config.rows[0].cells:
        shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E8E8E8');cell._tc.get_or_add_tcPr().append(shade)
    paragraphs[55]._p.addnext(config._tbl)
    old_training=doc.tables[2]  # config now follows data table and precedes old training table
    assert old_training.cell(0,0).text=='Seed'
    old_training.add_column(Inches(.69));old_training.add_column(Inches(.69))
    for cell,text in zip(old_training.rows[0].cells,['Seed','Orig. U-Net','Orig. YOLO','Ctrl. U-Net','Ctrl. YOLO']):cell.text=text
    for row,seed in zip(old_training.rows[1:],[42,43,44]):
        for col,model in [(3,'unet'),(4,'yolo')]:
            metadata=json.loads((ROOT/f'outputs/matched_resolution_256/{model}/seed_{seed}/run_metadata.json').read_text())
            row.cells[col].text=f"{metadata['training_seconds']:.2f}"
    for col in old_training.columns:col.width=Inches(.69)
    table_style(old_training,8)
    replace(57,
        'Controlled training used AdamW (learning rate 0.001, weight decay 0.01 on ordinary weights), a linear schedule, and independent horizontal/vertical flips at probability 0.5. '
        'Both used FP32, gradient clipping at 10, no EMA averaging, and epoch-100 checkpoints selected before training. '
        'Each pipeline calibrated 45 validation settings for pooled F1. YOLO tested confidence {0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.65} and NMS IoU {0.30, 0.40, 0.50, 0.60, 0.70}. '
        'Watershed used the original grid with distances doubled and areas quadrupled for 256-pixel inputs. Full settings and all-seed curves accompany the report.')
    replace(60,
        'The answer depends on the cohort and metric. On stage two, U-Net plus watershed had higher Dice (0.849 ± 0.008 versus 0.805 ± 0.011) and pooled F1 (0.599 ± 0.014 versus 0.441 ± 0.054). '
        'YOLO had higher recall (0.742 ± 0.010 versus 0.592 ± 0.022) and DSB mAP. Table III includes connected components.')
    replace(63,
        'False detections on several low-count images penalized YOLO pooled F1. For example, seed 43 predicted 981 instances on image 0682759f…c2f1, which had three targets and no match at IoU ≥ 0.50. '
        'Equal image weighting gave YOLO higher mean-image F1 (0.750 ± 0.018 versus 0.624 ± 0.012 for watershed U-Net). DSB mAP also weights images equally. '
        'All scored images were retained.')
    picture_p=paragraphs[64]
    assert picture_p._p.xpath('.//w:drawing')
    for child in list(picture_p._p):
        if child.tag!=qn('w:pPr'):picture_p._p.remove(child)
    picture_p.add_run().add_picture(str(HERE/'figure2_stage2.png'),width=Inches(3.45))
    replace(65,
        'Fig. 2. Original stage-two accuracy; error bars show sample SD across three seeds. Fig. 3 gives comparable timing; the original timing values are retained separately in RQ2.')
    replace(66,
        f"On the external cohort, original pretrained YOLO instead led pooled F1 ({stat('original_yolo','f1')} versus {stat('original_watershed','f1')} for original watershed U-Net) "
        f"and had the lowest count MAE of all pipelines ({stat('original_yolo','count_mae',2)} nuclei/image; Table V). "
        f"With controlled training, U-Net had slightly higher mean pooled F1 ({stat('controlled_watershed','f1')} versus {stat('controlled_yolo','f1')}). "
        f"Controlled YOLO had higher mean-image F1 ({stat('controlled_yolo','mean_image_f1')} versus {stat('controlled_watershed','mean_image_f1')}) "
        f"and lower count MAE ({stat('controlled_yolo','count_mae',2)} versus {stat('controlled_watershed','count_mae',2)}). "
        'These differences show why overlap, instance recovery, and counting accuracy should be assessed separately.')
    replace(68,
        'U-Net plus watershed remained faster under comparable external timing, although the advantage narrowed under controlled conditions (Fig. 3). '
        f"Original configurations took {stat('original_watershed','median_time_ms',2)} ms/image for U-Net and {stat('original_yolo','median_time_ms',2)} for YOLO, a latency ratio of 1.82×. "
        f"Controlled configurations took {stat('controlled_watershed','median_time_ms',2)} and {stat('controlled_yolo','median_time_ms',2)} ms/image, respectively, a ratio of 1.13×. "
        'Both comparisons use the same 79 external images. Several training and inference factors changed together, so the narrower difference cannot be attributed solely to resolution.')
    replace(69,
        'The original stage-two measurement was 6.94 ± 0.06 ms/image for watershed U-Net and 16.77 ± 0.38 for YOLO (2.42×). '
        'YOLO heatmap rendering was inside that timer. We retain these values for transparency and prioritize the visualization-free external measurements for the accuracy–speed comparison.')
    image_before(paragraphs[69],HERE/'figure4_external_latency.png',
        'Fig. 3. Shared external cohort, visualization-free batch-one timing. Points show mean per-seed median latency ± sample SD over three seeds. Ratios in the text use these means; they are descriptive.')
    replace(71,
        'High-count images had higher FNR and more merges per image in both pipelines. Stage-two images were divided at the median of 22.5 nuclei: 53 had at most 22 and 53 had at least 23 (Table IV; Fig. 4). '
        'Original YOLO had lower FNR and fewer merges/image in both groups. Nucleus count is the operational grouping for RQ3; it does not directly measure spatial crowding.')
    replace(75,
        'Fig. 4. Nucleus-count-stratified errors on stage two. Error bars show sample standard deviation across three seeds; groups use the same annotated counts for both models.')
    replace(76,
        'The external median was 38 nuclei (41 low-count and 38 high-count images). Controlled U-Net FNR rose from 0.154 ± 0.035 to 0.608 ± 0.007, and controlled YOLO from 0.124 ± 0.007 to 0.661 ± 0.010. '
        'Merges/image rose from 0.463 ± 0.049 to 24.553 ± 0.913 for U-Net and from 0.545 ± 0.075 to 18.877 ± 1.584 for YOLO. '
        'The same direction held for the original models on this cohort. These are associations with count, not evidence of a causal crowding effect.')
    replace(78,
        'On stage two, watershed reduced merges but lowered pooled F1 relative to connected components: 0.599 versus 0.619. '
        'Merges fell from 4.000 ± 0.134 to 2.541 ± 0.153 per image, while splits rose from 0.252 ± 0.054 to 3.899 ± 0.113. '
        'Recall increased, but precision fell from 0.744 ± 0.007 to 0.606 ± 0.006. Dice was unchanged because both methods used the same foreground masks. '
        'Watershed remains the primary U-Net method selected before test evaluation.')
    replace(79,
        'On the external cohort, watershed increased pooled F1 over connected components for both configurations while still reducing merges and increasing splits (Table V). '
        'Thus, the benefit of separating touching regions depended on the cohort. Fig. 5 shows saved controlled-model predictions; the accompanying supplementary figure includes both configurations, connected components, and labeled error diagnostics.')
    replace(80,
        'TABLE V. External cohort: 79 images, mean ± sample SD over three seeds. Original and controlled models use the same images. CC = connected components; WS = watershed. Count MAE is nuclei/image; latency is visualization-free. Higher Dice/F1 and lower MAE/latency are better.')
    image_before(paragraphs[81],HERE/'figure5_predictions.png',
        'Fig. 5. External images and saved predictions, controlled models, seed 42. Rows: (a) Neuroblastoma_12 (22 nuclei), (b) Ganglioneuroblastoma_9 (83). Selected at existing count quantiles 0.2 and 0.8 without model scores. Colors identify instances independently within each panel; they do not indicate matches.')
    replace(82,
        'Original pretrained YOLO was strongest externally for pooled F1 and count MAE; controlled U-Net led pooled F1 and Dice, whereas controlled YOLO led mean-image F1 and count MAE. '
        'Pooled F1 gives images unequal influence through their detection counts; mean-image F1 gives every image equal weight. Counting errors can also cancel, so count MAE complements instance matching rather than replacing it.')
    replace(83,
        'The original configurations differed in resolution, pretraining, optimization, and checkpoint selection. Controlled training changed several of these together; it cannot identify the effect of any one factor or establish universal architecture superiority. '
        'Matching input size also leaves native mask decoders and losses different.')
    replace(84,
        'Nucleus counts mix object abundance with field size and imaging conditions. Higher merges/image can also reflect more opportunities to merge. '
        'Patient or specimen independence is not established, and three seeds describe training variation rather than population uncertainty. Both test cohorts have been evaluated and must not guide further model selection.')
    replace(85,
        'Across all three controlled runs, U-Net validation Dice improved modestly late in training. YOLO training loss fell while validation segmentation loss rose and native mask AP largely plateaued, consistent with possible overfitting in its native loss. '
        'The predetermined epoch-100 checkpoints compare a fixed budget, not necessarily equal convergence or the best validation performance.')
    # These three paragraphs repeat evidence now integrated above; remove only the repetition.
    for index in [86,87,88]:
        changes.append({'paragraph':index,'before':paragraphs[index].text,'after':'Integrated into RQ1 and concise discussion.'})
        paragraphs[index]._element.getparent().remove(paragraphs[index]._element)
    replace(90,
        'The three research questions support application-specific pipeline choices. For RQ1, watershed U-Net led pooled F1 on stage two, but original pretrained YOLO led external pooled F1 (0.821 versus 0.503) and counting accuracy (MAE 10.20 nuclei/image). '
        'Controlled U-Net had slightly higher mean pooled F1 (0.523 versus 0.491), while controlled YOLO had higher mean-image F1 and lower count MAE. '
        'For RQ2, U-Net remained faster on the external cohort with comparable timing, but its latency advantage narrowed from 1.82× under original configurations to 1.13× under controlled conditions. '
        'For RQ3, higher counts were associated with higher FNR and more merges/image in both cohorts. Watershed reduced merges and increased splits, improving pooled F1 externally but reducing it on stage two. '
        'The preferred pipeline therefore depends on the cohort, configuration, metric, and errors that matter for the application.')
    replace(94,
        'Codex assisted with code, debugging, experiment audits, evidence checks, literature verification, and drafting and editing this report. '
        'Codex implemented and executed the supplementary training and evaluation workflow and prepared the final report revisions. ChatGPT assisted with code and writing. '
        'The authors are responsible for the report, its results, and all AI-assisted work.')
    replace(99,
        'Seeds: 42, 43, 44. Archived evaluation versions: Python 3.12.3, PyTorch 2.15.0, torchvision 0.29.2, Ultralytics 8.4.216, NumPy 2.5.5, SciPy 1.18.1, and scikit-image 0.26.0. '
        'Configurations and checkpoint identifiers accompany the result files.')
    replace(100,
        'Regenerate external tables without inference: python evaluate_supplementary_external.py --phase summarize. '
        'Protocol: experiments/MATCHED_RESOLUTION_PROTOCOL.txt. Curves, full metrics, calibration, and prediction records accompany results/matched_resolution_256/, results/supplementary_external/, and the corresponding outputs/ directories. '
        'All-seed curves and the full qualitative comparison: reports/supplementary_figures.pdf.')
    # Keep short result tables intact rather than splitting across columns/pages.
    for table in doc.tables:
        for row in table.rows[:-1]:
            for cell in row.cells:
                for p in cell.paragraphs:p.paragraph_format.keep_with_next=True
    # Keep the two-column paper compact without reducing the 10-point body text.
    # The supplied template uses 8-point references; use a readable 9-point list.
    for paragraph_index,p in enumerate(doc.paragraphs):
        if p.style.name=='Bibliography':
            p.paragraph_format.space_after=Pt(3)
            for run in p.runs:run.font.size=Pt(9)
        elif p.style.name=='Normal' and paragraph_index>=8:
            p.paragraph_format.space_after=Pt(4)
    # Existing result tables and authorship remain numerically and textually unchanged.
    assert doc.paragraphs[0].text==original.paragraphs[0].text
    assert [p.text for p in doc.paragraphs if p.text.startswith(('RQ1:','RQ2:','RQ3:'))]==[p.text for p in original.paragraphs if p.text.startswith(('RQ1:','RQ2:','RQ3:'))]
    assert [p.text for p in doc.paragraphs if p.style.name.startswith('Heading')]==[p.text for p in original.paragraphs if p.style.name.startswith('Heading')]
    assert doc.paragraphs[2].text==original.paragraphs[2].text
    assert paragraphs[92].text==original.paragraphs[92].text
    tables=lambda d:[[[c.text for c in r.cells] for r in t.rows] for t in d.tables]
    before=tables(original);after=tables(doc)
    assert after[0]==before[0] and after[3:]==before[2:]
    for i in range(1,4):assert after[2][i][:3]==before[1][i]
    assert len(doc.inline_shapes)==5
    assert len(doc.element.xpath('//m:oMathPara'))==3
    abstract=next(p.text for p in doc.paragraphs if p.text.startswith('Abstract.'))
    assert 150<=len(abstract.split())-1<=250
    doc.save(DEST)
    (HERE/'text_changes.json').write_text(json.dumps(changes,indent=2,ensure_ascii=False))
    (HERE/'document_checks.json').write_text(json.dumps({'original_title_preserved':True,'all_three_research_questions_exact':True,
        'heading_structure_preserved':True,'author_names_and_team_contributions_preserved':True,
        'original_result_tables_numerically_unchanged':True,'original_training_times_preserved':True,
        'new_training_times_from_metadata':True,'native_equations_preserved':3,'figures':5,'abstract_words':len(abstract.split())-1,
        'original_words':sum(len(p.text.split()) for p in original.paragraphs),
        'revised_words':sum(len(p.text.split()) for p in doc.paragraphs)},indent=2))
    # Render-only copy: LibreOffice on this host omits OMML; Word keeps native equations.
    preview=Document(DEST);ns={'m':'http://schemas.openxmlformats.org/officeDocument/2006/math'}
    for p in preview.paragraphs:
        for node in list(p._p.findall('m:oMathPara',ns)):
            text=''.join(n.text or '' for n in node.findall('.//m:t',ns));p._p.remove(node)
            run=p.add_run(text);run.font.name='Cambria Math';run.font.size=Pt(9)
    folder=Path('/tmp/kim-submission-preview');folder.mkdir(exist_ok=True)
    preview.save(folder/DEST.name)
    print('Saved',DEST,'abstract words',len(abstract.split())-1)


if __name__=='__main__':main()
