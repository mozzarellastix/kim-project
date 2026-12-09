"""Read Git status and local reproduction dependencies; never stage or upload."""
import csv
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent


def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT).decode().strip()


def main():
    tracked=set(git('ls-files','-z').split('\0'))
    modified=set(git('diff','--name-only','-z','HEAD').split('\0'))
    required={}
    def add(path,category):
        p=ROOT/path
        if p.is_file():required[path]=category
    for path in ['CSCI6379_Final_Report_Template.docx','requirements.txt','requirements-dev.txt',
                 'evaluate_pristine_stage2.py','prepare_pristine_stage2.py','prepare_external_test.py',
                 'evaluate_yoloseg.py','evaluate_unet.py','run_matched_resolution.py',
                 'prepare_supplementary_external.py','evaluate_supplementary_external.py','build_supplementary_figures.py']:
        add(path,'code / dependencies')
    for p in (ROOT/'src').rglob('*.py'):add(str(p.relative_to(ROOT)),'code / dependencies')
    for path in ['experiments/shared_split.json','experiments/pristine_stage2_split.json',
                 'experiments/pristine_stage2_source.json','experiments/pristine_stage2_test_access.json',
                 'experiments/PRISTINE_STAGE2_PROTOCOL.txt','experiments/MATCHED_RESOLUTION_PROTOCOL.txt',
                 'experiments/UNET_IMPROVEMENT_REPRODUCTION.txt','experiments/ORIGINAL_STUDY_PRESERVATION.json']:
        add(path,'split / protocol / provenance')
    for folder in ['results/pristine_stage2','results/matched_resolution_256','results/supplementary_external',
                   'reports/final_revision','reports/submission_verification']:
        for p in (ROOT/folder).rglob('*'):
            if p.is_file() and '__pycache__' not in str(p):
                category='corrected evidence / report generation' if 'final_revision' in folder else 'verification / submission' if 'submission_verification' in folder else 'original evidence' if 'pristine_stage2' in folder else 'controlled development evidence' if 'matched_resolution' in folder else 'precorrection external evidence / selection provenance'
                add(str(p.relative_to(ROOT)),category)
    for path in ['reports/project_report.revised.docx','reports/project_report.final_revised.docx',
                 'reports/project_report.submission.docx','reports/project_report.submission.pdf',
                 'reports/supplementary_figures.final_revised.pdf']:
        add(path,'report source / deliverable')
    records=[]
    for path,category in sorted(required.items()):
        ignored=subprocess.run(['git','check-ignore','-q',path],cwd=ROOT).returncode==0
        status='tracked modified: synchronize changes' if path in modified else 'tracked clean' if path in tracked else 'ignored: supply separately' if ignored else 'untracked: add/synchronize intentionally'
        records.append({'path':path,'category':category,'status':status})
    with (HERE/'repository_file_inventory.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['path','category','status']);w.writeheader();w.writerows(records)
    data={'remote_url':git('remote','get-url','origin'),'local_HEAD':git('rev-parse','HEAD'),
          'required_local_files_listed':len(records),'tracked_clean':sum(r['status']=='tracked clean' for r in records),
          'tracked_modified':[r['path'] for r in records if r['path'] in modified],
          'untracked_to_synchronize':[r['path'] for r in records if r['status'].startswith('untracked')],
          'missing_required_files':[], 'commit_push_upload_performed':False}
    for path in ['experiments/shared_split.json','reports/final_revision/corrected_external_results/summary.json',
                 'reports/final_revision/corrected_external_results/correction_provenance.json','reports/supplementary_figures.final_revised.pdf']:
        if not (ROOT/path).exists():data['missing_required_files'].append(path)
    (HERE/'repository_inventory.json').write_text(json.dumps(data,indent=2))
    text='''REPOSITORY SYNCHRONIZATION / SEPARATE ARTIFACTS

Configured repository: https://github.com/mozzarellastix/kim-project
Remote HEAD was reachable through git ls-remote during this review. This is not a
claim that the complete current supplementary package is publicly available.

Exact per-file status and category: repository_file_inventory.csv.
Machine-readable counts/status: repository_inventory.json.
Nothing was staged, committed, pushed, published, or uploaded.

1. SYNCHRONIZE MODIFIED TRACKED CODE
evaluate_yoloseg.py
src/unet/evaluate_watershed.py
src/unet/train.py
src/yoloseg/data.py
src/yoloseg/evaluate.py
src/yoloseg/train.py
These support the recorded controlled/common-input workflow. The exact CSV records
their current status. Python bytecode/cache modifications are not reproduction code.

2. SYNCHRONIZE NEW SUPPLEMENTARY CODE / PROTOCOL
run_matched_resolution.py
src/controlled_training.py
src/controlled_evaluation.py
prepare_supplementary_external.py
evaluate_supplementary_external.py
build_supplementary_figures.py
experiments/MATCHED_RESOLUTION_PROTOCOL.txt
experiments/ORIGINAL_STUDY_PRESERVATION.json
The original external materializer is preserved for provenance. Final external
numbers require the documented reused-label correction, not its earlier label-ID
counts. Do not describe the old uncorrected external summary as the final scores.

3. SYNCHRONIZE FINAL CORRECTED EVIDENCE AND REPORT SOURCES
reports/final_revision/ (scripts, corrected_external_results/, correction provenance,
  corrected annotations, foreground statistics, figure-selection records and assets)
reports/submission_verification/ (minor revision script, final audit and handoff)
reports/project_report.revised.docx (input used by build_final_report.py)
reports/project_report.final_revised.docx (input used by build_submission.py)
reports/project_report.submission.docx and .pdf
reports/supplementary_figures.final_revised.pdf
results/matched_resolution_256/ (configuration/provenance, validation summaries,
  original/controlled all-seed curve PDFs/PNGs)
results/supplementary_external/ (source audit, original selection/access records,
  and explicitly PRECORRECTION tables retained for traceability)
The exact inventory lists all files presently in these directories. Lightweight
records should accompany the submission; do not substitute the earlier 7,764-target
summary for corrected_external_results/summary.json.

4. TRACKED FOUNDATIONS ALREADY PRESENT — RETAIN / VERIFY SYNC
experiments/shared_split.json
experiments/pristine_stage2_{split,source,test_access}.json
experiments/PRISTINE_STAGE2_PROTOCOL.txt
experiments/UNET_IMPROVEMENT_REPRODUCTION.txt
results/pristine_stage2/ (original numerical evidence and selection seal)
evaluate_pristine_stage2.py; prepare_pristine_stage2.py; prepare_external_test.py
src/ modules and requirements*.txt
The CSV distinguishes clean tracked files from any local changes. A clean tracked
file alone is not proof that a separate public reader has every required artifact.

5. SUPPLY SEPARATELY OR RECREATE FROM DOCUMENTED OFFICIAL SOURCES
Data (Git-ignored):
  data/stage1_train/ and its original masks
  data/pristine_stage2/ and data/stage2_raw/stage2_solution_final.csv
  data/independent_external_raw/dataset.zip and source metadata/readme
  data/supplementary_external/ (lossless RGB images and corresponding masks)
  The two corrected target-label NPZs are in corrected_external_results/.
Models / predictions / per-run metadata (Git-ignored):
  outputs/pristine_stage2/{unet,yolo}/seed_{42,43,44}/
  outputs/matched_resolution_256/{unet,yolo}/seed_{42,43,44}/
  outputs/supplementary_external/{original,controlled}/{unet,yolo}/seed_*/
    (saved masks and original per-image records; used for audits/full figures)
Original curve-builder inputs:
  outputs/unet_improvements/epochs40/seed_*/history.csv
  outputs/three_seed/yolo/seed_*/train_run/results.csv
Controlled curves use outputs/matched_resolution_256 histories/results.csv.
Include checkpoint hashes, actual run metadata/configurations, and calibration
selections. Raw data can be redownloaded from the documented CC0 sources; exact
frozen predictions/checkpoints need separate distribution if exact-score replay
or independent mask-level verification is promised.

TABLE REGENERATION VERIFIED (no training/model inference; fresh output paths)
Original tables:
  .venv/bin/python -B evaluate_pristine_stage2.py --summarize-only \\
    --results-dir /tmp/kim-submission-stage2-check
Corrected external tables:
  .venv/bin/python -B reports/final_revision/regenerate_tables.py \\
    --output-dir /tmp/kim-submission-external-check
Use fresh destination names for future runs; the corrected command deliberately
refuses to overwrite an existing output directory. The commands above were run
once here and reproduced the archived means/sample standard deviations.

FIGURE / WORD GENERATION (scripts inspected; existing assets retained)
  build_supplementary_figures.py: original/control all-seed curves and old figures.
  reports/final_revision/build_corrected_supplement.py: final corrected external
    chart and full qualitative panel from existing saved predictions.
  reports/final_revision/build_final_report.py: complete pipeline, split diagnostic,
    and the preserved final-revised Word source.
  reports/submission_verification/build_submission.py: submission Word copy with
    only minor editorial edits; reads final_revised.docx and retains embedded figures.
The companion PDF combines the two curve PDFs with the corrected comparison and
qualitative PDFs. PDF export requires Word or a LibreOffice installation with its
equation-rendering component; native equations must not be silently omitted.

Sharing remains an author action. Do not claim public reproducibility until the
required code, corrected records, data-access instructions, and necessary separate
archives are actually accessible.
'''
    (HERE/'repository_sync.txt').write_text(text)
    print('Inventoried',len(records),'reproduction files;',len(data['untracked_to_synchronize']),'untracked;',len(data['tracked_modified']),'tracked modifications.')


if __name__=='__main__':main()
