# Nuclei Segmentation — Lightweight YOLOv8n-Seg Pipeline (Team 10)

This repository implements the **YOLOv8n-Seg** pipeline for **Team 10 (Christian Saldana & Silvia Flores-Osuna)** on the 2018 Data Science Bowl (`DSB2018`) dataset, structured to mirror [`kim-project-unet`](file:///c:/Users/casal/Downloads/kim-project-unet) for a direct, reproducible comparison against the compact **U-Net + Marker-Controlled Watershed** baseline.

## Research Questions Addressed

1. **RQ1 — Segmentation Accuracy**: Compares YOLOv8n-Seg vs. U-Net + Watershed using **Foreground Pixel Dice**, **Foreground Pixel IoU**, **Instance Precision / Recall / F1** (at $\text{IoU} \ge 0.50$ and $\text{IoU} \ge 0.30$), and **DSB2018 mAP** ($\text{IoU } 0.50:0.95:0.05$).
2. **RQ2 — Accuracy–Speed Tradeoff**: Measures end-to-end processing time in **milliseconds per image** (broken down into **preprocessing**, **inference**, and **postprocessing**, with `torch.cuda.synchronize()`), reporting both **median ms/image** and **FPS** alongside Dice and Instance F1.
3. **RQ3 — Nucleus Crowding & Error Analysis**: Evaluates **False Negative Rate ($\text{FNR} = 1 - \text{Recall}$)** (missed nuclei), **Merge Errors** (single prediction covering $\ge 50\%$ of $\ge 2$ ground-truth nuclei), and **Split Errors** across both:
   - **2-Way Median Split** (`Low-Density` vs. `High-Density`)
   - **3-Way Tertile Split** (`Low`, `Medium`, `High` — matching `kim-project-unet`)

## Project Structure (Mirrors `kim-project-unet`)

- `YoloSeg.ipynb` — Complete, self-contained Google Colab / Jupyter notebook for end-to-end data extraction, polygon conversion, YOLOv8n-Seg training, timing/accuracy evaluation, and publication figure generation.
- `src/yoloseg/data.py` — Reproducible dataset splitting (`shared_unet` seed-42 split and `legacy_numpy` split) and binary PNG mask $\to$ YOLO polygon conversion.
- `src/yoloseg/metrics.py` — Pixel Dice/IoU, Hungarian instance matching (`match_instances`), DSB mAP, FNR, merge/split error quantification, and micro/macro aggregation.
- `src/yoloseg/train.py` — CLI entry point for dataset conversion and `yolov8n-seg.pt` fine-tuning.
- `src/yoloseg/evaluate.py` — Timed evaluation pipeline and publication-ready figure generators matching Silvia's U-Net visualizations.
- `evaluate_yoloseg.py` — Top-level evaluation script (mirrors `evaluate_watershed.py`).

## Quick Start (CLI)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 1. Train YOLOv8n-Seg on the shared seed-42 split
python -m src.yoloseg.train --data-dir data/stage1_train --epochs 100 --imgsz 640 --batch 32

# 2. Evaluate on the 67-image test split (or --eval-split unet_val_134 for all 134 held-out images)
python evaluate_yoloseg.py --weights outputs/yolov8n_seg/train_run/weights/best.pt --eval-split test
```

## Output Files & Figures Generated

- `yoloseg_metrics.json` — Complete JSON summary (matches `watershed_metrics.json` + timing, Dice/IoU, FNR, and merge errors).
- `yoloseg_per_image.csv` — Per-image metrics table (matches `watershed_per_image.csv` + `fg_dice`, `fg_iou`, `fnr`, `merge_errors`, `time_ms`, and density labels).
- `results/training_curves.png` — Training & validation segmentation loss, mask precision/recall, and mAP curves.
- `results/yoloseg_pipeline.png` — 6-panel visual workflow from microscopy input to predicted instances and boundary overlay.
- `results/yoloseg_examples.png` — 3x4 visual comparison across Low, Medium, and High nuclear density.
- `results/yoloseg_density_metrics.png` — Density-stratified bar charts (3-way tertiles and 2-way median split with FNR and merge errors).
- `results/yoloseg_vs_unet_comparison.png` — Direct head-to-head comparison of YOLOv8n-Seg vs. Silvia's U-Net + Watershed across RQ1, RQ2, and RQ3.
