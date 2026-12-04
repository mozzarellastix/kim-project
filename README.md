# Nuclei Segmentation — U-Net + Watershed and YOLOv8n-Seg

Team 10's comparison of two nuclei-instance-segmentation pipelines on the 2018 Data Science Bowl dataset:

- semantic U-Net models followed by marker-controlled watershed; and
- YOLOv8n-Seg, which predicts instance masks directly.

Both pipelines share fixed training/validation IDs and final test images, with common foreground, instance, DSB mAP, crowding, and merge/split-error definitions. The three-seed workflow below also aligns their timing procedures.

The earliest results used one training seed per model. Completed experiments now use three independent seeds, mean and sample standard deviation, and common timing boundaries. See `REPORT_TEMPLATE_AUDIT.txt` for the original audit and the qualifications about earlier test-image exposure.

## Final stage-two evaluation

The final comparison uses the **existing selected classic U-Net and YOLOv8n-Seg checkpoints for seeds 42, 43, 44**, with no retraining or further tuning. Training and validation remain the same **536 / 67 images**. The final test contains **106 officially scored stage-two images and 3,716 annotated nuclei** from the same Data Science Bowl dataset. The official `Private` rows contain released RLE answers; the 2,913 `Ignored` images are excluded.

Stage-two images were already downloaded in the older project. An audit found no recorded stage-two evaluation and no image-ID or exact RGB duplicate among the 735 previously used stage-one images. Checkpoint and watershed settings were sealed before decoding these labels and scoring. Stage two includes additional experimental conditions, so this measures generalization to a different cohort. It does not establish patient or specimen independence.

The separate output location is `results/pristine_stage2/`; earlier results remain intact. The protocol is `experiments/PRISTINE_STAGE2_PROTOCOL.txt`, and `experiments/pristine_stage2_test_access.json` records test access. This test becomes previously evaluated after the final round and must not be reused to tune models while claiming an untouched test.

All six evaluations completed. Values below are mean ± sample std across three training seeds. Foreground Dice averages images; instance F1 pools instance counts across images within each seed at IoU ≥ 0.50.

| Pipeline | Foreground Dice | Instance F1 |
|---|---:|---:|
| U-Net + connected components | 0.8489 ± 0.0076 | 0.6194 ± 0.0093 |
| U-Net + watershed | 0.8489 ± 0.0076 | 0.5988 ± 0.0141 |
| YOLOv8n-Seg | 0.8050 ± 0.0109 | 0.4414 ± 0.0544 |

YOLO generated hundreds of false detections on some images containing very few nuclei, lowering its pooled F1. It retained higher DSB mAP (0.4788 ± 0.0127 versus watershed 0.2960 ± 0.0047) and instance recall. Watershed reduced merges but lowered overall F1 relative to connected components on this cohort. Report these tradeoffs without selecting a new model or changing settings using these test results. See `results/pristine_stage2/interpretation.txt` for metric definitions and limitations.

Regenerate the saved stage-two tables and figures without running inference again:

```bash
python evaluate_pristine_stage2.py --summarize-only
```

## Completed U-Net improvement study

The selected classic U-Net uses **20 base channels (3,034,141 parameters), 128-pixel input, 40 epochs, batch 8, AdamW at LR 0.001 with weight decay 0.01, flips, and validation-selected scikit-image watershed**. Seeds are 42, 43, 44. On the 65 official test images, foreground Dice improved from **0.7608 ± 0.0345 to 0.8065 ± 0.0104**, and instance F1 from **0.4238 ± 0.0308 to 0.5157 ± 0.0100**.

The study also evaluated a U-Net with a small [torchvision MobileNetV3 encoder](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html), with random and ImageNet-pretrained initialization under matched settings. The pretrained recipe improved validation Dice but did not outperform the selected classic recipe on the official test. Higher resolution, rotations, reduced weight decay, and rejected postprocessing changes are retained in the study records.

Use `results/unet_improvement_summary/comparison.txt` and `official_test_comparison.png` for the combined results, `results/unet_final_comparison/selected_model.json` for the selected classic checkpoints/settings, and `experiments/UNET_IMPROVEMENT_REPRODUCTION.txt` for the full sequence. The alternative pretrained results are in `results/unet_pretrained_final_comparison/`.

Regenerate the earlier stage-one improvement tables and figures without retraining or new test inference:

```bash
python summarize_unet_improvement_studies.py
```

All development choices used the 67-image validation set. Both final candidates were frozen before the last official-test round. This official set had already been evaluated for the original baseline; the repeated analysis is disclosed. Different resolutions, initialization sources and training budgets mean these are practical pipeline comparisons.

## Boundary-weighted U-Net follow-up

`run_unet_boundary_experiment.py` compares the selected classic model with two training-loss variants (boundary weights 5 and 10, distance sigma 2 input pixels), each trained from scratch with seeds 42, 43, 44. Architecture, resolution, optimizer, augmentation, 40-epoch budget, and the baseline's per-seed watershed settings are held fixed. Background pixels between nearby distinct nuclei receive extra BCE weight; the Dice term and semantic targets are unchanged.

This follow-up uses **only 536 training and 67 validation images**. It never evaluates a test partition. Existing final-test artifacts are preserved and checked for changes. The procedure, limits, and validation selection rule are specified in `experiments/UNET_BOUNDARY_PROTOCOL.txt`; separate study artifacts go to `results/unet_boundary_study/`. These are exploratory validation results and do not replace the frozen final-test comparison.

The completed comparison found no qualifying improvement. Validation instance F1 was **0.6252 ± 0.0034** for the baseline, **0.6268 ± 0.0016** with weight 5, and **0.6258 ± 0.0022** with weight 10. Both weightings reduced merges but increased splits; neither reached the predeclared minimum mean F1 gain of 0.005. The baseline is retained. See `results/unet_boundary_study/comparison.txt`, `seed_summary.csv`, and `comparison.png`. Six new 40-epoch runs completed; 72 prior evidence files were verified unchanged, and all 40 automated tests pass.

## Reproduce the three-seed experiments

```bash
python run_experiments.py --data-dir data/stage1_train --device 1
```

Use a physical CUDA index (`0` or `1`), or `--device cpu`. The runner uses seeds **42, 43, 44**, preserves the **536 training / 67 validation** IDs in `experiments/shared_split.json`, and writes each independent training run under `outputs/three_seed/`. It trains the five-epoch compact U-Net and 100-epoch pretrained YOLO baseline; watershed selection uses validation only. Connected components provide the U-Net postprocessing ablation for each seed.

By default, this older runner evaluates **65 separate official stage-one test images with 4,152 annotated nuclei**, supplied by [Broad Institute (BBBC038v1, CC0)](https://bbbc.broadinstitute.org/BBBC038). The runner downloads and prepares them if needed. Their IDs, checksums, and lack of overlap or exact RGB duplicates with the original 670 images are recorded in `experiments/external_test_source.json`. These images were subsequently scored for multiple developed candidates; use the separate stage-two evaluation above for the final comparison.

The runner records seeds separately from the data-split seed, configuration, library versions, hardware, checkpoint identity, and training duration. It rejects overlapping partitions and incompatible results. Inference uses batch size 1, warmup, GPU synchronization, and image loading through postprocessing; ground-truth loading and scoring are excluded from timing.

The report artifacts are written to `results/three_seed/`: `main_results.txt`, `main_table.csv`, `seed_summary.csv`, `seed_summary.json`, `main_results.png`, `density_results.png`, data counts, and full run provenance. Standard deviations use the sample convention (`ddof=1`) across training seeds. Preserve those artifacts with the report; historical presentation tables remain single-seed references.

For separate stages, use `--phase train`, `--phase evaluate`, and `--phase summarize`. Completed training is reused after provenance checks; incomplete runs stop for inspection. Evaluation refreshes inference instead of borrowing another checkpoint's cache. To use a different configuration, use a separate output directory.

**Historical test-set status:** the original 67 test IDs remain separate from the current training and validation partitions, but appeared in earlier U-Net validation experiments. This runner's tables use the previously evaluated 65-image official test set. To evaluate the exposed internal subset separately, use `--evaluation-set internal --results-dir results/three_seed_internal`.

## Environment

Create a project-local virtual environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` instead. Development and test dependencies are available through `requirements-dev.txt`.

The dataset is expected at `data/stage1_train/<image-id>/{images,masks}`. Data, model checkpoints, and generated output directories are intentionally ignored by Git.

## Compact U-Net + watershed

The first controlled improvement experiment increases only the training budget from 5 to 20 epochs, using seeds 42, 43, 44 and the existing watershed parameters for each seed. On the 67 validation images, mean Dice improved from 0.7684 to 0.8066 and instance F1 from 0.5358 to 0.5586. These are validation results; neither test subset was evaluated again. See `results/unet_step1_epochs20/comparison.txt` and `experiments/UNET_STEP1_PROTOCOL.txt` for the full comparison and protocol. Reproduce with `python run_unet_duration_experiment.py`.

Run a small end-to-end training check:

```bash
python -m src.unet.train --epochs 1 --limit 20 --base-channels 16 --batch-size 4
```

Train the 128-pixel baseline used by the project:

```bash
python -m src.unet.train \
  --epochs 5 --image-size 128 --base-channels 8 --batch-size 8 \
  --output-dir outputs/unet_baseline_128
```

To reuse an explicit train/validation/test split, add `--split-file path/to/split.json` to the training command. Training preserves all split keys and uses only the `train` and `val` IDs.

For a higher-capacity experiment, use `--epochs 15 --image-size 256 --base-channels 32 --batch-size 4 --output-dir outputs/unet_256`. Reduce `--batch-size` if memory is limited.

Evaluate connected components and marker-controlled watershed:

```bash
python evaluate_unet.py --output-dir outputs/unet_baseline_128 --tune
```

The equivalent module command is `python -m src.unet.evaluate_watershed`. Evaluation records foreground Dice/IoU, instance precision/recall/F1 at IoU 0.50 and 0.30, DSB mAP, FNR, merge/split errors, density-stratified results, and inference/postprocessing time. Use `--refresh-cache` to re-run and re-time U-Net inference instead of using cached probability maps.

### View a saved prediction in a notebook

```python
import json
from pathlib import Path

from src.unet.data import NucleiDataset
from src.unet.predict import load_model, plot_prediction

output_dir = Path("outputs/unet_baseline_128")
split = json.loads((output_dir / "split.json").read_text())
validation_data = NucleiDataset(Path("data/stage1_train"), split["val"], image_size=128)

model, checkpoint = load_model(output_dir / "best.pt")
image, mask = validation_data[0]
plot_prediction(model, image, mask, threshold=checkpoint["threshold"])
```

## YOLOv8n-Seg

Train on the shared seed-42 split:

```bash
python -m src.yoloseg.train \
  --data-dir data/stage1_train --epochs 100 --imgsz 640 --batch 32
```

Evaluate on the 67-image test split:

```bash
python evaluate_yoloseg.py \
  --weights outputs/yolov8n_seg/train_run/weights/best.pt \
  --eval-split test \
  --unet-metrics outputs/final_test/unet/test/watershed_metrics.json
```

Use `--eval-split unet_val_134` with matching U-Net metrics for the earlier 134-image comparison. The CLI requires measured U-Net results and checks the evaluation subset; it does not substitute historical reference numbers. Use `run_experiments.py` above for the report's three-seed results.

## Important files

- `src/unet/` — U-Net data, model, training, prediction, watershed, and evaluation code.
- `src/yoloseg/` — YOLO data conversion, training, metrics, and evaluation code.
- `evaluate_unet.py` and `evaluate_yoloseg.py` — top-level evaluation entry points.
- `UNET_IMPLEMENTATION_NOTES.txt` — implementation and verification handoff.
- `MODEL_COMPARISON_RESULTS.txt` — historical shared-data comparison and limitations.
- `FINAL_TEST_COMPARISON_RESULTS.txt` — historical 67-image comparison (earlier validation exposure).
- `results/pristine_stage2/` — final stage-two comparison using the frozen three-seed models.
- `UNET_PRESENTATION_NOTES.md` and `PRESENTATION_NOTES.md` — model-specific presentation notes.
- `results/` — checked-in reference figures; new run outputs are written beneath `outputs/`.
