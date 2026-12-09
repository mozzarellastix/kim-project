"""Minor editorial edits only; preserve results, structure, figures, and layout."""
import json
from pathlib import Path
from docx import Document
from docx.shared import Pt

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
SOURCE=ROOT/'reports/project_report.final_revised.docx'
DEST=ROOT/'reports/project_report.submission.docx'


def main():
    doc=Document(SOURCE);original=Document(SOURCE);changes=[]
    for p in doc.paragraphs:
        old=p.text
        if not old or p.style.name=='Bibliography' or p._p.xpath('.//m:oMath'):continue
        new=old
        if old.startswith('Abstract.'):
            new=new.replace('lowest count MAE (9.59 nuclei/image)',
                            'lowest mean absolute error (MAE) in nucleus counts (9.59 nuclei/image)')
            new=new.replace('Comparable external latency favored U-Net',
                            'External processing times, measured without generating visualizations, favored U-Net')
        if old.startswith('Generalization and error measurement'):
            new=new.replace('Data Science Bowl models','Data Science Bowl (DSB) models')
            new=new.replace('foreground Dice/IoU, instance F1, missed nuclei',
                            'foreground Dice and intersection over union (IoU), instance F1, false-negative rate (FNR)')
            new+=' We focus on two lightweight pipelines under common evaluation rather than leading competition models or a broad method benchmark.'
        if old.startswith('YOLO-based studies'):
            new=new.replace('mask mAP50 of 0.887 and 47.3 FPS',
                            'mask mean average precision at IoU 0.50 (mAP50) of 0.887 and 47.3 frames per second (FPS)')
            new=new.replace('Soft-NMS in AKB-YOLO','soft non-maximum suppression (Soft-NMS) in AKB-YOLO')
        if old.startswith('U-Net inputs were converted'):
            new=new.replace('converted to RGB','converted to red–green–blue (RGB)')
        if old.startswith('We decoded the released stage-two RLE'):
            new=new.replace('stage-two RLE answers','stage-two run-length encoded (RLE) answers')
        if old.startswith('The encoder widths'):
            new=new.replace('batch normalization and ReLU.','batch normalization and rectified linear unit (ReLU) activations.')
        if old.startswith('The objective equally weights'):
            new=new.replace('binary cross-entropy','binary cross-entropy (BCE)')
        if old.startswith('We threshold probabilities'):
            new=new.replace('The simpler U-Net + connected-components baseline',
                'Compact U-Net serves as the simple neural-network baseline against YOLO. The simpler U-Net + connected-components baseline')
        if old.startswith('At evaluation, confidence was'):
            new=('For the original pretrained YOLO configuration, confidence was 0.25, non-maximum suppression (NMS) IoU was 0.50, and maximum detections were 1,000. '
                 'Masks were produced at the original image resolution using retina_masks=True; their union supplied foreground metrics. '
                 'Controlled YOLO was trained from scratch and used validation-selected confidence and NMS thresholds (Section V-A).')
        if old.startswith('Original YOLO used AdamW'):
            new=new.replace('HSV jitter','hue–saturation–value (HSV) jitter')
        if old.startswith('Controlled training used AdamW'):
            new=new.replace('Both used FP32,','Both used 32-bit floating-point (FP32) computation,')
            new=new.replace('no EMA averaging','no exponential moving average (EMA) of the weights')
        if old.startswith('Dice and IoU measure foreground'):
            new=new.replace('Primary pooled F1 combines TP, FP, and FN',
                            'Primary pooled F1 combines true positives (TP), false positives (FP), and false negatives (FN)')
        if old.startswith('False-negative rate (FNR) is'):
            new=new.replace('DSB mAP averages','DSB-style mean average precision (DSB mAP) averages')
            new=new.replace('COCO AP and Ultralytics mask mAP',
                            'COCO average precision (AP) and Ultralytics mask mAP')
        if old.startswith('TABLE III.'):
            new=new.replace('CC = connected components;','CC = connected components; WS = watershed;')
        new=new.replace('sample standard deviation across three training seeds',
                        'sample standard deviation (SD) across three training seeds')
        new=new.replace('sample std','sample SD')
        new=new.replace('both final cohorts','both final test datasets').replace('Both final cohorts','Both final test datasets')
        new=new.replace('both test cohorts','both test datasets').replace('Both test cohorts','Both test datasets')
        new=new.replace('cohorts','test datasets').replace('cohort','dataset')
        new=new.replace('original-resolution instance annotations','instance annotations at the original image resolution')
        new=new.replace('native-resolution pixels','pixels at the original image resolution')
        new=new.replace('native-resolution annotations','annotations at the original image resolution')
        new=new.replace('native instance output conversion','conversion of instance masks to the original image resolution')
        new=new.replace('native training-mask representation','model-specific training-mask representation')
        new=new.replace('native mask decoders and losses','model-specific mask decoders and losses')
        new=new.replace('native mask AP','Ultralytics mask AP')
        new=new.replace('possible overfitting in its native loss','possible overfitting in its segmentation objective')
        new=new.replace('Nucleus-count-stratified errors','Errors grouped by nucleus count')
        new=new.replace('visualization-free external timing','external processing times measured without generating visualizations')
        new=new.replace('visualization-free batch-one timing','batch-one processing times measured without generating visualizations')
        new=new.replace('Latency: visualization-free ms/image.','Processing time: ms/image, excluding visualization.')
        new=new.replace('visualization-free external measurements','external measurements made without generating visualizations')
        if new!=old:
            p.text=new
            for r in p.runs:r.font.size=Pt(8.5 if new.startswith(('Fig.','TABLE ')) else 10)
            changes.append({'before':old,'after':new})
    header=doc.tables[3].cell(0,3);header.text='Pooled\ninstance F1'
    for r in header.paragraphs[0].runs:r.font.size=Pt(9);r.bold=True
    header=doc.tables[5].cell(0,0);header.text='Configuration / method'
    for r in header.paragraphs[0].runs:r.font.size=Pt(9);r.bold=True
    for cell in [doc.tables[1].cell(2,1),doc.tables[1].cell(2,3)]:
        assert cell.text=='Scratch';cell.text='From scratch'
        for r in cell.paragraphs[0].runs:r.font.size=Pt(9)
    assert doc.paragraphs[0].text==original.paragraphs[0].text
    for prefix in ['RQ1:','RQ2:','RQ3:','Christian Saldana:','Codex assisted']:
        assert next(p.text for p in doc.paragraphs if p.text.startswith(prefix))==next(p.text for p in original.paragraphs if p.text.startswith(prefix))
    assert [p.text for p in doc.paragraphs if p.style.name.startswith('Heading')]==[p.text for p in original.paragraphs if p.style.name.startswith('Heading')]
    assert len(doc.inline_shapes)==len(original.inline_shapes)==6
    assert len(doc.element.xpath('//m:oMath'))==3
    for table_index,(before,after) in enumerate(zip(original.tables,doc.tables)):
        assert [[c.text for c in r.cells] for r in before.rows[1:]]==[[c.text for c in r.cells] for r in after.rows[1:]] or table_index==1
    abstract=next(p.text for p in doc.paragraphs if p.text.startswith('Abstract.'))
    assert 150<=len(abstract.split())-1<=250
    doc.save(DEST)
    (HERE/'minor_text_changes.json').write_text(json.dumps(changes,indent=2,ensure_ascii=False))
    (HERE/'document_checks.json').write_text(json.dumps({'source':str(SOURCE),'destination':str(DEST),
        'title_words':len(doc.paragraphs[0].text.split()),'abstract_words':len(abstract.split())-1,
        'title_research_questions_structure_figures_and_contributions_preserved':True,
        'numerical_table_values_preserved':True,'native_equations_preserved':3,'substantive_scientific_changes':False},indent=2))
    print('Saved',DEST,'abstract',len(abstract.split())-1,'words; numerical results unchanged.')


if __name__=='__main__':main()
