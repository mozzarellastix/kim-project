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
