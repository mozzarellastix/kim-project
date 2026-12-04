# U-Net + watershed presentation notes

These are historical single-seed validation notes. Use `results/unet_improvement_summary/comparison.txt` for the completed three-seed model-improvement and official-test results; the experiments below use different splits and configurations.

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
