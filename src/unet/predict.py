"""Helpers for loading a trained U-Net and visualizing a validation prediction."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .model import build_model


def load_model(checkpoint_path: Path, device: str | torch.device = "cpu") -> tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = build_model(checkpoint.get("architecture", "classic"), checkpoint["base_channels"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, checkpoint


@torch.no_grad()
def plot_prediction(
    model: UNet,
    image: torch.Tensor,
    target: torch.Tensor,
    device: str | torch.device = "cpu",
    threshold: float = 0.5,
) -> None:
    probability = torch.sigmoid(model(image.unsqueeze(0).to(device)))[0, 0].cpu().numpy()
    display_image = image.permute(1, 2, 0).numpy()
    display_target = target[0].numpy()
    prediction = probability >= threshold

    _, axes = plt.subplots(1, 4, figsize=(16, 4))
    panels = (
        (display_image, "Image", None),
        (display_target, "True mask", "gray"),
        (probability, "Predicted probability", "viridis"),
        (prediction, f"Prediction (>{threshold})", "gray"),
    )
    for axis, (panel, title, color_map) in zip(axes, panels):
        axis.imshow(np.clip(panel, 0, 1), cmap=color_map)
        axis.set_title(title)
        axis.axis("off")
    plt.tight_layout()
