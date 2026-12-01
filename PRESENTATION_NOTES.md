# YOLOv8n-Seg vs. Compact U-Net + Watershed — Presentation Notes (Team 10)

## 1. Shared Experimental Protocol

- **Dataset**: 2018 Data Science Bowl (`DSB2018`), 670 microscopy images (~29,442 annotated nuclei).
- **Shared Seed-42 Split**:
  - **536 Training images (80%)** — Identical training set across both pipelines (`random.Random(42)`).
  - **134 Held-Out images (20%)** — Used as the 134-image validation set in `kim-project-unet`, and further partitioned into **67 Validation (10%)** and **67 Test (10%)** in `kim-project-yoloseg` per the proposal's 80/10/10 protocol.
  - Our notebook and evaluation script report YOLOv8n-Seg metrics on **both** the **67-image Test split** and the **full 134-image Held-Out split** so every table and chart is 100% directly comparable to Silvia's U-Net + Watershed numbers.

## 2. Reference Baseline: Compact U-Net + Marker-Controlled Watershed (Silvia)

From `watershed_metrics.json` and `PRESENTATION_NOTES.md` (134 validation images, $\text{IoU} \ge 0.50$):

| Pipeline Stage / Metric | U-Net Connected Components | U-Net + Watershed |
|---|---:|---:|
| **Trainable Parameters** | 486,553 | 486,553 |
| **Foreground Pixel Dice** | 0.829 | 0.829 |
| **Foreground Pixel IoU** | 0.741 | 0.741 |
| **Instance Precision ($\text{IoU} \ge 0.50$)** | 0.805 | 0.679 |
| **Instance Recall ($\text{IoU} \ge 0.50$)** | 0.473 | 0.557 |
| **Instance F1 (Aggregate / Mean Image)** | 0.596 / 0.693 | 0.612 / 0.656 |
| **False Negative Rate ($\text{FNR} = 1 - \text{Recall}$)** | 0.527 | 0.443 |
| **DSB2018 mAP ($\text{IoU } 0.50:0.95$)** | 0.367 | 0.296 |
| **Processing Time (ms / image)** | 36.67 ms (U-Net only) | 52.67 ms (36.67 ms U-Net + 16.00 ms Watershed) |

### U-Net + Watershed by Density Group (Tertiles, $\text{IoU} \ge 0.50$)

| Density Group | Images | Precision | Recall | Instance F1 | FNR (Missed Nuclei) |
|---|---:|---:|---:|---:|---:|
| **Low** | 45 | 0.629 | 0.780 | 0.696 | 0.220 |
| **Medium** | 44 | 0.684 | 0.731 | 0.707 | 0.269 |
| **High** | 45 | 0.687 | 0.481 | 0.566 | 0.519 |

## 3. How YOLOv8n-Seg Compares Across Our Three Research Questions

- **RQ1 (Segmentation Accuracy)**:
  - YOLOv8n-Seg predicts instance masks directly in a single stage via prototype masks and per-instance coefficients, eliminating the post-hoc distance-transform watershed step while simultaneously providing combined foreground masks (`fg_dice`, `fg_iou`) and individual instances (`f1`, `precision`, `recall`, `map`).
- **RQ2 (Accuracy–Speed Tradeoff)**:
  - End-to-end latency per image is timed with `torch.cuda.synchronize()` across **preprocessing** (image read + tensor formatting), **inference** (backbone + FPN + segmentation head + NMS), and **postprocessing** (mask upsampling to native resolution + foreground aggregation).
  - Unlike U-Net + Watershed (which spends ~16.0 ms/image in CPU priority-flood watershed postprocessing alone), YOLOv8n-Seg performs instance separation directly on the GPU.
- **RQ3 (Crowding, Missed Nuclei / FNR, and Merge Errors)**:
  - We report **False Negative Rate ($\text{FNR}$)** and **Merge Errors** (single predicted instance overlapping $\ge 50\%$ of $\ge 2$ ground-truth nuclei) across both the **2-way median split** (`Low-Density` vs. `High-Density`) and Silvia's **3-way tertile split** (`Low`, `Medium`, `High`).

## 4. Recommended Presentation Figures

1. `training_curves.png` — YOLOv8n-Seg training & validation loss, precision/recall, and mAP curves.
2. `yoloseg_pipeline.png` — 6-panel end-to-end visual workflow (matches `watershed_pipeline.png`).
3. `yoloseg_examples.png` — 3x4 qualitative grid across Low, Medium, and High nuclear density (matches `watershed_examples.png`).
4. `yoloseg_density_metrics.png` — Tertile and median density stratification with Precision, Recall, F1, FNR, and Merge Errors (matches `watershed_density_metrics.png`).
5. `yoloseg_vs_unet_comparison.png` — Unified 3-panel head-to-head comparison chart answering RQ1, RQ2, and RQ3 side by side.
# U-Net + watershed presentation notes

## Semantic U-Net result

- Compact U-Net with 486,553 trainable parameters
- 128 x 128 RGB input
- Fixed seed-42 split: 536 training and 134 validation images
- Five training epochs; best checkpoint at epoch 5
- Mean validation pixel Dice: 0.829
- Mean validation pixel IoU: 0.741

Suggested wording:

> On a fixed 80/20 split of all 670 images, the compact U-Net reached a mean
> pixel-level validation Dice of 0.829 and IoU of 0.741 after five epochs.

## Instance separation result

Marker-controlled watershed was tuned on the validation split with:

- Semantic threshold: 0.55
- Minimum marker distance: 4 pixels
- Minimum foreground component: 6 pixels
- Minimum distance-transform peak: 1.5 pixels

At an instance-match threshold of IoU >= 0.50:

| Method | Precision | Recall | F1 |
|---|---:|---:|---:|
| Connected semantic components | 0.805 | 0.473 | 0.596 |
| Marker-controlled watershed | 0.679 | 0.557 | 0.612 |

Watershed increased recall by 0.084 and F1 by 0.016, while reducing precision
by 0.126. It recovered more touching nuclei but also introduced over-splitting.

Suggested wording:

> Watershed converted the binary semantic output into separately labeled
> nucleus instances. It improved instance recall from 0.473 to 0.557 and F1
> from 0.596 to 0.612, at the cost of lower precision from over-segmentation.

## Density result

| Density group | Images | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Low | 45 | 0.629 | 0.780 | 0.696 |
| Medium | 44 | 0.684 | 0.731 | 0.707 |
| High | 45 | 0.687 | 0.481 | 0.566 |

The recall decline in high-density images indicates that crowded and touching
nuclei remain the main failure mode.

## Recommended figures

1. `training_curves.png` — semantic training behavior.
2. `watershed_pipeline.png` — semantic-to-instance workflow. This is an
   illustrative validation example, not the aggregate result.
3. `watershed_comparison.png` — measured effect of watershed.
4. `watershed_density_metrics.png` — crowding-related error analysis.
5. `watershed_examples.png` — additional illustrative validation examples.

## Qualification

The watershed parameters and reported instance metrics use the same validation
set, so these are preliminary validation results rather than an independent
test-set estimate. Pixel Dice/IoU and instance F1 answer different questions
and should not be compared as if they were the same metric.
