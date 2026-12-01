# Nuclei Segmentation — U-Net + Watershed and YOLOv8n-Seg

Team 10's comparison of two nuclei-instance-segmentation pipelines on the 2018 Data Science Bowl dataset:

- a compact semantic U-Net followed by marker-controlled watershed; and
- YOLOv8n-Seg, which predicts instance masks directly.

Both evaluators use the same seed-42 split and the same foreground, instance, DSB mAP, crowding, merge/split-error, and timing definitions.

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

Evaluate connected components and marker-controlled watershed:

```bash
python evaluate_unet.py --output-dir outputs/unet_baseline_128 --tune
```

The equivalent module command is `python -m src.unet.evaluate_watershed`. Evaluation records foreground Dice/IoU, instance precision/recall/F1 at IoU 0.50 and 0.30, DSB mAP, FNR, merge/split errors, density-stratified results, and inference/postprocessing time. Use `--refresh-cache` to re-run and re-time U-Net inference instead of using cached probability maps.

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
  --unet-metrics outputs/unet_baseline_128/watershed_metrics.json
```

Use `--eval-split unet_val_134` for the full held-out set used by the U-Net. When the specified U-Net metrics file exists, the comparison figure uses those measured results; otherwise it falls back to the checked-in reference values.

## Important files

- `src/unet/` — U-Net data, model, training, prediction, watershed, and evaluation code.
- `src/yoloseg/` — YOLO data conversion, training, metrics, and evaluation code.
- `evaluate_unet.py` and `evaluate_yoloseg.py` — top-level evaluation entry points.
- `UNET_IMPLEMENTATION_NOTES.txt` — implementation and verification handoff.
- `MODEL_COMPARISON_RESULTS.txt` — final shared-data comparison and limitations.
- `FINAL_TEST_COMPARISON_RESULTS.txt` — untouched 67-image final-test comparison.
- `UNET_PRESENTATION_NOTES.md` and `PRESENTATION_NOTES.md` — model-specific presentation notes.
- `results/` — checked-in reference figures; new run outputs are written beneath `outputs/`.
# Nuclei segmentation

This project compares segmentation approaches on the 2018 Data Science Bowl nuclei dataset.

## U-Net baseline

Create and activate a virtual environment, then install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run a small end-to-end test first:

```powershell
python -m src.unet.train --epochs 1 --limit 20 --base-channels 16 --batch-size 4
```

Train a fast CPU baseline on all 670 images:

```powershell
python -m src.unet.train --epochs 5 --image-size 128 --base-channels 8 --batch-size 8 --output-dir outputs/unet_baseline_128
```

For a higher-capacity, higher-resolution experiment:

```powershell
python -m src.unet.train --epochs 15 --image-size 256 --base-channels 32 --batch-size 4 --output-dir outputs/unet_256
```

Training writes the shared split, best checkpoint, and epoch metrics to the selected output
directory. Use the same IDs from `split.json` when evaluating another model.

If training runs out of GPU or system memory, reduce `--batch-size`. CPU training works but will
be considerably slower.

## View a saved prediction in a notebook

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

## Separate and evaluate nucleus instances

The U-Net predicts one semantic foreground mask. Marker-controlled watershed can split that
foreground into separately labeled nucleus instances and evaluate them against the original
per-nucleus masks:

```powershell
python -m src.unet.evaluate_watershed --output-dir outputs/unet_baseline_128 --tune
```

This writes instance precision, recall, F1, Data Science Bowl-style mean average precision,
per-image results, density-stratified metrics, and presentation figures to the output directory.
