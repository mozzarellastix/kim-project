"""Compatibility imports for the watershed implementation in src.unet."""

from src.unet.watershed import (
    connected_component_instances,
    instance_iou_matrix,
    match_instances,
    mean_average_precision,
    watershed_instances,
)

__all__ = [
    "connected_component_instances",
    "instance_iou_matrix",
    "match_instances",
    "mean_average_precision",
    "watershed_instances",
]
