"""Add supplementary evidence to a copy; preserve title, RQs, structure and results."""
import hashlib
import json
from pathlib import Path
import statistics

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
SOURCE = REPORTS / 'project_report.original_study.docx'
DESTINATION = REPORTS / 'project_report.with_supplement.docx'
EXTERNAL = ROOT / 'results/supplementary_external'


def main():
    assert json.loads((EXTERNAL / 'test_access.json').read_text())['status'] == 'completed'
    results = json.loads((EXTERNAL / 'summary.json').read_text())
    stats = results['methods']
    doc = Document(SOURCE)
    original = Document(SOURCE)
    original_tables = [[[c.text for c in r.cells] for r in t.rows] for t in original.tables]
    original_title = original.paragraphs[0].text
    original_questions = [p.text for p in original.paragraphs if p.text.startswith(('RQ1:', 'RQ2:', 'RQ3:'))]
    original_headings = [p.text for p in original.paragraphs if p.style.name.startswith('Heading')]
    original_figures = len(original.inline_shapes)

    def before(anchor, text, style='Normal'):
        node = OxmlElement('w:p')
        anchor._p.addprevious(node)
        para = Paragraph(node, anchor._parent)
        para.style = style
        para.add_run(text)
        return para

    def heading(prefix):
        return next(p for p in doc.paragraphs if p.text.startswith(prefix) and p.style.name.startswith('Heading'))

    def stat(method, metric, digits=3):
        value = stats[method][metric]
        return f"{value['mean']:.{digits}f} ± {value['std']:.{digits}f}"

    # The external-source citation follows dataset [7], so later citations shift.
    for p in doc.paragraphs:
        for run in p.runs:
            updated = run.text.replace('[9]', '[10]').replace('[8]', '[9]')
            updated = updated.replace('The final comparison uses the same 106 stage-two test images',
                                      'The original comparison uses the same 106 stage-two test images')
            updated = updated.replace('It also processed images faster:',
                                      'Original implementation-level median latencies were:')
            updated = updated.replace('For RQ1, U-Net had higher Dice',
                                      'For RQ1 on the original stage-two cohort, U-Net had higher Dice')
            updated = updated.replace('U-Net achieved higher Dice and pooled instance F1,',
                                      'On the original stage-two cohort, U-Net achieved higher Dice and pooled instance F1,')
            updated = updated.replace('Every method used seeds 42, 43, and 44.',
                                      'In the original comparison, every method used seeds 42, 43, and 44.')
            updated = updated.replace('These findings cover one benchmark and three seeds.',
                                      'The original findings cover one benchmark and three seeds.')
            updated = updated.replace('U-Net gave stronger overlap and pooled F1 with lower latency.',
                                      'In the original stage-two comparison, U-Net gave stronger overlap and pooled F1 with lower latency.')
            updated = updated.replace('Data and released annotations: BBBC038v1 [7].',
                                      'Data and released annotations: BBBC038v1 [7] and BioStudies S-BSST265 [8].')
            updated = updated.replace('Our contribution is a controlled comparison of established implementations,',
                                      'Our contribution is a comparison of established implementations using shared partitions and metrics,')
            updated = updated.replace('this is not an equal-resolution architecture benchmark.',
                                      'this is not an equal-resolution architecture benchmark. The original YOLO timer also included heatmap rendering, so the 2.42 ratio describes the original implementations rather than comparable visualization-free inference.')
            updated = updated.replace('Matched-resolution experiments and confidence calibration on validation images could clarify the observed accuracy–speed and false-positive tradeoffs.',
                                      'The supplementary comparison addresses resolution and calibration on a separate external cohort, which is now also evaluated and must not guide further tuning under an unseen-test claim.')
            if updated != run.text:
                run.text = updated

    before(heading('IV. Method'),
           f"For the supplementary experiment, we reserved all {results['images']} paired raw images from BioStudies S-BSST265 [8], "
           f"containing {results['nuclei']:,} labeled nuclei, as a new external cohort. No images from this collection were used for training, validation, or calibration. "
           'An image-only audit found no exact RGB duplicates or flagged near-duplicate candidates against 841 previously used DSB images. '
           'We froze both the original and controlled models before decoding the external annotations. These scores are separate from the 106-image stage-two results in Table III.')
    before(heading('V. Experimental Setup'),
           'In the supplementary control, both architectures retained their native objectives and used identical base preprocessing: PIL RGB conversion, '
           'bilinear square resizing to 256 × 256, and scaling to [0, 1]. YOLO validation also used square inputs. '
           'Training masks retained each method’s native representation; evaluation used the same original-resolution instance annotations and nearest-neighbor restoration of predictions.')
    before(heading('VI. Results'),
           'Supplementary runs used scratch initialization, seeds 42–44, 100 epochs, batch 8, AdamW at learning rate 0.001, '
           'a shared linear schedule, and horizontal/vertical flips only. Both used FP32, gradient clipping at 10, no EMA averaging, '
           'and fixed final-epoch checkpoints. Weight decay was 0.01 on ordinary weights and zero on biases and normalization weights. '
           'Each pipeline received 45 validation-only postprocessing candidates maximizing pooled instance F1. '
           'YOLO confidence and NMS were calibrated; U-Net used the scaled watershed grid. '
           'Supplementary timing excluded visualization, scoring, and prediction compression for every original and controlled pipeline. '
           'All-seed curves, full configurations, and shared qualitative panels are supplied as supplementary artifacts.')

    gap_original = stats['original_watershed']['f1']['mean'] - stats['original_yolo']['f1']['mean']
    gap_controlled = stats['controlled_watershed']['f1']['mean'] - stats['controlled_yolo']['f1']['mean']
    persistence = 'persisted' if gap_original * gap_controlled > 0 else 'changed'
    before(heading('B. RQ2'),
           f"On the shared external cohort, original U-Net plus watershed and YOLO reached pooled F1 of {stat('original_watershed','f1')} "
           f"and {stat('original_yolo','f1')}; the controlled models reached {stat('controlled_watershed','f1')} and {stat('controlled_yolo','f1')}, respectively. "
           f"The ordering of mean pooled F1 {persistence} under the standardized recipe (Table V). "
           f"Controlled mean-image F1 was {stat('controlled_watershed','mean_image_f1')} for watershed U-Net and {stat('controlled_yolo','mean_image_f1')} for YOLO, illustrating the effect of image weighting. "
           'These are descriptive comparisons on the external cohort, not changes measured on the original stage-two images.')
    speed_persistence = ('persisted' if (stats['original_watershed']['median_time_ms']['mean']-stats['original_yolo']['median_time_ms']['mean']) *
                         (stats['controlled_watershed']['median_time_ms']['mean']-stats['controlled_yolo']['median_time_ms']['mean']) > 0 else 'changed')
    before(heading('C. RQ3'),
           f"On the same external images, original watershed U-Net and YOLO had median latencies of {stat('original_watershed','median_time_ms',2)} "
           f"and {stat('original_yolo','median_time_ms',2)} ms/image; the controlled pipelines had {stat('controlled_watershed','median_time_ms',2)} "
           f"and {stat('controlled_yolo','median_time_ms',2)} ms/image. The mean latency ordering {speed_persistence} between recipes on this cohort. "
           'These use common visualization-free timing boundaries and are separate from the original implementation-level timing results.')

    def group_values(model, group, key, recipe='controlled'):
        values = []
        for seed in [42,43,44]:
            path = ROOT / f'outputs/supplementary_external/{recipe}/{model}/seed_{seed}/metrics.json'
            record = json.loads(path.read_text())
            values.append(record['nuclei_count_groups'][group][key])
        return values

    def group_stat(model, group, key):
        values = group_values(model, group, key)
        return f'{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}'

    group_directions = {}
    count_differences = []
    for model in ['unet', 'yolo']:
        retained = []
        for key, label in [('global_fnr', 'FNR'), ('mean_merge_errors', 'merges/image')]:
            differences = [statistics.mean(group_values(model,'high',key,recipe)) -
                           statistics.mean(group_values(model,'low',key,recipe)) for recipe in ['original','controlled']]
            count_differences.extend(differences)
            retained.append(f"{label} {'persisted' if differences[0]*differences[1]>0 else 'changed'}")
        group_directions[model] = ' and '.join(retained)
    count_interpretation = ('Higher counts were associated with higher FNR and more merges/image for both architectures under both recipes on this cohort. '
                            if all(value>0 for value in count_differences) else
                            f"For the direction of high-versus-low differences between recipes on this cohort, {group_directions['unet']} for U-Net, while {group_directions['yolo']} for YOLO. ")

    grouping = json.loads((ROOT/'outputs/supplementary_external/controlled/unet/seed_42/metrics.json').read_text())
    before(heading('D. Ablation'),
           f"The same count-median grouping rule was applied to the external cohort (median {grouping['nuclei_count_median']:g} nuclei; "
           f"{grouping['nuclei_count_groups']['low']['images']} low-count and {grouping['nuclei_count_groups']['high']['images']} high-count images). For controlled U-Net plus watershed, "
           f"FNR was {group_stat('unet','low','global_fnr')} in low-count images and {group_stat('unet','high','global_fnr')} in high-count images; "
           f"YOLO had {group_stat('yolo','low','global_fnr')} and {group_stat('yolo','high','global_fnr')}, respectively. "
           f"Merges/image changed from {group_stat('unet','low','mean_merge_errors')} to {group_stat('unet','high','mean_merge_errors')} for U-Net, "
           f"and from {group_stat('yolo','low','mean_merge_errors')} to {group_stat('yolo','high','mean_merge_errors')} for YOLO. "
           + count_interpretation +
           'Image areas and nuclei per million pixels are supplied alongside the count groups. This remains an operational count-based analysis, not a causal measurement of spatial crowding.')

    anchor = heading('VII. Discussion')
    before(anchor, 'The supplementary comparison retains connected components and watershed for both U-Net recipes. '
           'Table V reports all methods on the same new external images; complete precision, recall, mean-image F1, DSB mAP, and merge/split results are supplied with the report. '
           'On this external cohort, watershed increased pooled F1 over connected components for both recipes while still reducing merges and increasing splits. The ablation outcome therefore depends on the cohort.')
    caption = before(anchor, f"TABLE V. Supplementary external results on {results['images']} images: mean ± sample std over three seeds. "
                     'Original denotes the frozen original models, newly scored on this cohort. CC = connected components; WS = watershed. '
                     'Higher Dice/F1 and lower count MAE/latency are better. Original Table III results are unchanged.')
    caption.paragraph_format.keep_with_next = True
    for run in caption.runs: run.font.size = Pt(9)
    table = doc.add_table(rows=1, cols=5)
    table.autofit = False
    for column in table.columns: column.width = Inches(.70)
    for cell, text in zip(table.rows[0].cells, ['Recipe / method', 'Dice', 'Pooled F1', 'Count MAE', 'Median ms/image']):
        cell.text = text
    methods = [('original_connected_components','Original U-Net + CC'), ('original_watershed','Original U-Net + WS'),
               ('original_yolo','Original YOLO'), ('controlled_connected_components','Control U-Net + CC'),
               ('controlled_watershed','Control U-Net + WS'), ('controlled_yolo','Control YOLO')]
    metrics = ['mean_fg_dice', 'f1', 'count_mae', 'median_time_ms']
    for method, label in methods:
        cells = table.add_row().cells
        for cell, text in zip(cells, [label, *[stat(method, k, 2 if k in ['count_mae','median_time_ms'] else 3) for k in metrics]]):
            cell.text = text
    for row_index, row in enumerate(table.rows):
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        for cell in row.cells:
            for para in cell.paragraphs:
                para.paragraph_format.space_after = Pt(3)
                for run in para.runs:
                    run.font.size = Pt(8)
                    run.bold = row_index == 0
    for column_index, metric in enumerate(metrics, 1):
        values = [stats[method][metric]['mean'] for method, _ in methods]
        optimum = max(values) if metric in ['mean_fg_dice', 'f1'] else min(values)
        for row_index, value in enumerate(values, 1):
            if abs(value-optimum) < 1e-12:
                for run in table.rows[row_index].cells[column_index].paragraphs[0].runs:
                    run.bold = True
    table.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    anchor._p.addprevious(table._tbl)

    before(heading('VIII. Conclusion'),
           'The supplement standardizes several factors together, so it checks persistence under shared conditions without isolating any one factor. '
           'A shared recipe can favor one architecture and does not estimate either model’s best achievable tuned performance. External cohort shift and specimen dependence remain limitations, '
           'and three seeds describe training variability rather than population-level uncertainty. '
           'YOLO retains its native lower-resolution mask prototypes; matching input grids does not make the decoders or objectives identical. '
           'Both pooled and image-averaged F1 and direct count errors are retained to avoid choosing a favorable metric after testing.')
    before(heading('VIII. Conclusion'),
           f"The original stage-two pooled-F1 ranking did not transfer to this fluorescence cohort: frozen pretrained YOLO reached {stat('original_yolo','f1')}, "
           f"versus {stat('original_watershed','f1')} for original watershed U-Net. This also exceeded both controlled scratch-trained pipelines. "
           'The controls therefore strengthen the conditional comparison without supporting a universal architecture ranking or attributing the differences to resolution alone.')
    before(heading('VIII. Conclusion'),
           'Supplementary curves show modest late U-Net validation Dice gains. YOLO training loss continued falling while validation segmentation loss rose and native mask AP largely plateaued, consistent with overfitting in the native loss. '
           'The fixed epoch-100 comparison standardizes training exposure; it does not demonstrate equal convergence or compare the best validation checkpoints. Further training is not indicated by these curves.')
    old_image_f1 = {}
    for model in ['unet', 'yolo']:
        values = []
        for seed in [42,43,44]:
            name = 'watershed_metrics.json' if model == 'unet' else 'yoloseg_metrics.json'
            path = ROOT / 'outputs/pristine_stage2' / model / f'seed_{seed}/external_test' / name
            values.append(json.loads(path.read_text())['mean_image_f1'])
        old_image_f1[model] = f'{statistics.mean(values):.4f} ± {statistics.stdev(values):.4f}'
    before(heading('VIII. Conclusion'),
           f"As a secondary descriptive summary of the original stage-two results, mean-image F1 was {old_image_f1['unet']} for watershed U-Net "
           f"and {old_image_f1['yolo']} for YOLO. Equal image weighting changes their ranking; the prespecified pooled F1 remains primary.")
    conclusion_heading = heading('VIII. Conclusion')
    following = conclusion_heading._p.getnext()
    assert following.tag == qn('w:p')
    conclusion = Paragraph(following, conclusion_heading._parent)
    conclusion.add_run(f' On the independent external cohort, the supplementary standardized recipe {"retained" if persistence == "persisted" else "changed"} '
                       'the original-model ordering of mean pooled F1 on that same external cohort, reinforcing the need to state the training conditions and evaluation cohort alongside a pipeline comparison.')
    abstract = next(p for p in doc.paragraphs if p.text.startswith('Abstract.'))
    insertion = (f" A supplementary shared-condition experiment evaluated scratch-trained 256 × 256 models on {results['images']} external images, "
                 f"yielding pooled F1 of {stat('controlled_watershed','f1')} for U-Net plus watershed and {stat('controlled_yolo','f1')} for YOLO; "
                 f"frozen original YOLO reached {stats['original_yolo']['f1']['mean']:.3f} on this cohort.")
    abstract.add_run(insertion)
    assert len(abstract.text.split()) - 1 <= 250
    ai = next(p for p in doc.paragraphs if p.text.startswith('Codex assisted'))
    ai.add_run(' Codex also implemented and executed the supplementary training and evaluation workflow and integrated its results; author responsibility is unchanged.')
    before(heading('References'),
           'Supplementary reproducibility: run_matched_resolution.py trains the standardized models and calibrates on validation only. '
           'The separate sealed external evaluation is documented in experiments/MATCHED_RESOLUTION_PROTOCOL.txt. '
           'Saved external tables can be regenerated without inference using python evaluate_supplementary_external.py --phase summarize. '
           'Training curves, calibration tables, predictions, and qualitative-selection manifests accompany results/matched_resolution_256/ and results/supplementary_external/.')
    reference9 = next(p for p in doc.paragraphs if p.text.startswith('[9] scikit-image'))
    before(reference9, '[8] F. Kromp et al., “An annotated fluorescence image dataset for training nuclear segmentation methods,” '
           'Scientific Data, vol. 7, article 262, 2020, doi: 10.1038/s41597-020-00608-w. '
           'BioStudies S-BSST265, CC0.', 'Bibliography')

    assert doc.paragraphs[0].text == original_title
    assert doc.paragraphs[2].text == original.paragraphs[2].text
    contributions = next(p.text for p in original.paragraphs if p.text.startswith('Christian Saldana:'))
    assert contributions in [p.text for p in doc.paragraphs]
    assert [p.text for p in doc.paragraphs if p.text.startswith(('RQ1:', 'RQ2:', 'RQ3:'))] == original_questions
    assert [p.text for p in doc.paragraphs if p.style.name.startswith('Heading')] == original_headings
    assert [[[c.text for c in r.cells] for r in t.rows] for t in doc.tables[:4]] == original_tables
    assert len(doc.inline_shapes) == original_figures
    doc.save(DESTINATION)
    (REPORTS / 'supplement_integration_check.json').write_text(json.dumps({
        'source': str(SOURCE.relative_to(ROOT)), 'destination': str(DESTINATION.relative_to(ROOT)),
        'original_title_preserved': True, 'original_questions_preserved': True,
        'original_heading_structure_preserved': True, 'original_result_tables_preserved': True,
        'original_figures_preserved': True, 'original_source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'author_names_and_contributions_preserved': True,
        'abstract_words': len(abstract.text.split())-1}, indent=2))
    # Render-only copy for hosts whose LibreOffice does not render OMML.
    preview = Document(DESTINATION)
    ns = {'m':'http://schemas.openxmlformats.org/officeDocument/2006/math'}
    for p in preview.paragraphs:
        for node in list(p._p.findall('m:oMathPara',ns)):
            text = ''.join(n.text or '' for n in node.findall('.//m:t',ns))
            p._p.remove(node)
            run = p.add_run(text); run.font.name='Cambria Math'; run.font.size=Pt(9)
    folder = Path('/tmp/kim-supplement-report-preview'); folder.mkdir(exist_ok=True)
    preview.save(folder / DESTINATION.name)
    print('Saved minimally revised copy:', DESTINATION)


if __name__ == '__main__': main()
