"""Losses and metrics for binary segmentation."""

from __future__ import annotations

import torch
from torch import nn


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    probabilities = torch.sigmoid(logits)
    dimensions = (1, 2, 3)
    intersection = (probabilities * targets).sum(dim=dimensions)
    denominator = probabilities.sum(dim=dimensions) + targets.sum(dim=dimensions)
    dice = (2 * intersection + epsilon) / (denominator + epsilon)
    return 1 - dice.mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight: float = 0.5) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor,
                weights: torch.Tensor | None = None) -> torch.Tensor:
        if weights is None:
            bce = self.bce(logits, targets)
        else:
            if weights.shape != targets.shape or torch.any(weights <= 0):
                raise ValueError("BCE weights must match targets and be positive")
            pixels = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            bce = (pixels * weights).sum() / weights.sum()
        return self.bce_weight * bce + (1 - self.bce_weight) * soft_dice_loss(
            logits, targets
        )


@torch.no_grad()
def segmentation_scores(
    logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, epsilon: float = 1e-6
) -> tuple[float, float]:
    predictions = torch.sigmoid(logits) >= threshold
    truth = targets >= 0.5
    dimensions = (1, 2, 3)
    intersection = (predictions & truth).sum(dim=dimensions).float()
    pred_total = predictions.sum(dim=dimensions).float()
    truth_total = truth.sum(dim=dimensions).float()
    union = (predictions | truth).sum(dim=dimensions).float()
    dice = ((2 * intersection + epsilon) / (pred_total + truth_total + epsilon)).mean()
    iou = ((intersection + epsilon) / (union + epsilon)).mean()
    return dice.item(), iou.item()
