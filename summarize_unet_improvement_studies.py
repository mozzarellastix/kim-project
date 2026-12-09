"""Package the completed development studies and frozen test comparisons."""

import csv
import json
from pathlib import Path

from src.report_results import summarize_experiment


def main():
    split = json.loads(Path("experiments/external_test_split.json").read_text())
    for outputs, results, labels in (
        ("outputs/unet_final_comparison", "results/unet_final_comparison", None),
        ("outputs/unet_pretrained_final_comparison", "results/unet_pretrained_final_comparison",
         {"connected_components": "MobileNetV3-U-Net + CC", "watershed": "MobileNetV3-U-Net + watershed", "yolo": "YOLOv8n-Seg"}),
    ):
        results = Path(results)
        summarize_experiment(Path(outputs), results, [42, 43, 44], split, "external_test", method_labels=labels)
        freeze = json.loads((results / "frozen_selection.json").read_text())
        summary_path = results / "seed_summary.json"
        summary = json.loads(summary_path.read_text())
        summary["test_exposure_history"] = freeze["test_history"]
        summary_path.write_text(json.dumps(summary, indent=2))
        table = results / "main_results.txt"
        table.write_text("TEST HISTORY: " + freeze["test_history"] + "\n\n" + table.read_text())
    original = json.loads(Path("results/three_seed/seed_summary.json").read_text())
    classic = json.loads(Path("results/unet_final_comparison/seed_summary.json").read_text())
    mobile = json.loads(Path("results/unet_pretrained_final_comparison/seed_summary.json").read_text())
    candidates = {
        "Original compact U-Net + watershed": original["methods"]["watershed"],
        "Improved classic U-Net + watershed": classic["methods"]["watershed"],
        "Pretrained MobileNetV3-U-Net + watershed": mobile["methods"]["watershed"],
        "YOLOv8n-Seg": classic["methods"]["yolo"],
    }
    destination = Path("results/unet_improvement_summary")
    destination.mkdir(exist_ok=True)
    report = {"seeds": [42, 43, 44], "n_seeds": 3, "std_ddof": 1, "test_images": 65,
              "test_nuclei": 4152, "methods": candidates,
              "primary_selection": "Classic U-Net selected by validation F1 before final testing",
              "secondary_selection": "Pretrained alternative selected by validation Dice, with mean F1 within 0.005 of the primary",
              "test_history": classic["test_exposure_history"]}
    (destination / "official_test_comparison.json").write_text(json.dumps(report, indent=2))
    metric_keys = ("mean_fg_dice", "mean_fg_iou", "f1", "precision", "recall", "global_fnr", "mean_average_precision", "median_time_ms")
    with (destination / "official_test_comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "metric", "mean", "sample_std", "seed_42", "seed_43", "seed_44"])
        for method, metrics in candidates.items():
            for key in metric_keys:
                value = metrics[key]
                writer.writerow([method, key, value["mean"], value["std"], *value["values"]])
    lines = ["COMPLETED U-NET IMPROVEMENT STUDY", "Official test: 65 images, 4,152 nuclei; mean +/- sample std over seeds 42,43,44.",
             "Configurations were frozen using validation results before this final round.",
             "The official test had previously been evaluated for the original baseline; this repeated analysis is disclosed.", "",
             f"{'Method':<43}{'Foreground Dice':>23}{'Instance F1':>23}{'Median ms/image':>23}"]
    for method, metrics in candidates.items():
        lines.append(f"{method:<43}" + "".join(f"{metrics[key]['mean']:.4f} +/- {metrics[key]['std']:.4f}".rjust(23)
                                              for key in ("mean_fg_dice", "f1", "median_time_ms")))
    delta_f1 = candidates["Improved classic U-Net + watershed"]["f1"]["mean"] - candidates["Original compact U-Net + watershed"]["f1"]["mean"]
    delta_dice = candidates["Improved classic U-Net + watershed"]["mean_fg_dice"]["mean"] - candidates["Original compact U-Net + watershed"]["mean_fg_dice"]["mean"]
    lines += ["", f"Classic U-Net improvement: F1 +{delta_f1:.4f}; foreground Dice +{delta_dice:.4f} absolute.",
              "Primary model: scratch classic U-Net, base_channels=20, 3,034,141 parameters, input 128, 40 epochs, batch 8,",
              "AdamW LR=0.001, weight_decay=0.01, flips, validation-selected watershed with scikit-image backend.",
              f"Alternative: MobileNetV3-small encoder with ImageNet initialization, {mobile['parameter_counts']['watershed'][0]:,} parameters, input 256, 40 epochs.",
              "YOLO retains pretrained initialization, input 640, and 100 epochs. This compares practical pipelines.",
              "YOLO still leads instance F1. Pretraining improved validation Dice but did not beat classic U-Net on this test.",
              "Watershed decreases merge errors but can increase split errors and reduce DSB mAP; retain the ablation results.",
              "No configuration was changed after these official-test results were observed."]
    (destination / "comparison.txt").write_text("\n".join(lines) + "\n")
    with (destination / "watershed_ablation.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["recipe", "postprocessing", "metric", "mean", "sample_std"])
        for name, summary in (("classic", classic), ("pretrained", mobile)):
            for method in ("connected_components", "watershed"):
                for metric in ("f1", "mean_average_precision", "mean_merge_errors", "mean_split_errors"):
                    value = summary["methods"][method][metric]
                    writer.writerow([name, method, metric, value["mean"], value["std"]])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["Original\nU-Net + WS", "Improved classic\nU-Net + WS", "Pretrained\nU-Net + WS", "YOLOv8n-Seg"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, metric, title in zip(axes, ("mean_fg_dice", "f1"), ("Foreground Dice", "Instance F1 at IoU 0.50")):
        values = [metrics[metric] for metrics in candidates.values()]
        axis.bar(labels, [v["mean"] for v in values], yerr=[v["std"] for v in values], capsize=5)
        axis.set_ylabel(title)
        axis.set_ylim(0, 1)
        axis.tick_params(axis="x", labelsize=9)
    fig.suptitle("Official test: 65 images; mean +/- sample std across 3 training seeds")
    fig.tight_layout()
    fig.savefig(destination / "official_test_comparison.png", dpi=180)
    plt.close(fig)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
