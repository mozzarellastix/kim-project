"""Marker-controlled watershed and instance-level evaluation utilities."""

from __future__ import annotations

import heapq
from collections.abc import Sequence

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment


def _remove_small_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    components, count = ndi.label(mask)
    if count == 0:
        return mask
    sizes = np.bincount(components.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[components]


def _ensure_component_markers(markers: np.ndarray, mask: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Give every foreground component at least one marker."""
    components, count = ndi.label(mask)
    next_marker = int(markers.max()) + 1
    for component_id in range(1, count + 1):
        component = components == component_id
        if np.any(markers[component] > 0):
            continue
        component_distance = np.where(component, distance, -1)
        row, column = np.unravel_index(np.argmax(component_distance), distance.shape)
        markers[row, column] = next_marker
        next_marker += 1
    return markers


def _priority_watershed(distance: np.ndarray, markers: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Flood foreground pixels from markers in descending distance order."""
    labels = markers.astype(np.int32, copy=True)
    queue: list[tuple[float, int, int, int]] = []
    rows, columns = np.nonzero(markers)
    for row, column in zip(rows.tolist(), columns.tolist()):
        heapq.heappush(queue, (-float(distance[row, column]), row, column, int(markers[row, column])))

    height, width = mask.shape
    neighbors = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    while queue:
        _, row, column, label = heapq.heappop(queue)
        for row_offset, column_offset in neighbors:
            next_row = row + row_offset
            next_column = column + column_offset
            if not (0 <= next_row < height and 0 <= next_column < width):
                continue
            if not mask[next_row, next_column] or labels[next_row, next_column] != 0:
                continue
            labels[next_row, next_column] = label
            heapq.heappush(
                queue,
                (-float(distance[next_row, next_column]), next_row, next_column, label),
            )
    return labels


def watershed_instances(
    probability: np.ndarray,
    threshold: float = 0.5,
    min_distance: int = 3,
    min_size: int = 8,
    peak_threshold: float = 1.5,
    backend: str = "python",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a semantic probability map into labeled nucleus instances.

    Returns ``(instances, distance, markers)``. Label zero is background and
    each positive integer denotes one predicted nucleus.
    """
    if probability.ndim != 2:
        raise ValueError("probability must be a two-dimensional array")
    if min_distance < 1 or min_size < 1:
        raise ValueError("min_distance and min_size must be positive")
    if backend not in ("python", "skimage"):
        raise ValueError("Unknown watershed backend")

    mask = probability >= threshold
    mask = ndi.binary_fill_holes(mask)
    mask = _remove_small_components(mask, min_size)
    distance = ndi.distance_transform_edt(mask)

    window = 2 * min_distance + 1
    local_maximum = distance == ndi.maximum_filter(distance, size=window, mode="constant")
    peaks = local_maximum & mask & (distance >= peak_threshold)
    markers, _ = ndi.label(peaks)
    markers = _ensure_component_markers(markers, mask, distance)
    if backend == "skimage":
        from skimage.segmentation import watershed
        instances = watershed(-distance, markers, mask=mask, connectivity=np.ones((3, 3), dtype=bool))
    else:
        instances = _priority_watershed(distance, markers, mask)
    return instances, distance, markers


def connected_component_instances(
    probability: np.ndarray, threshold: float = 0.5, min_size: int = 8
) -> np.ndarray:
    """Create one instance per disconnected semantic foreground component."""
    mask = ndi.binary_fill_holes(probability >= threshold)
    mask = _remove_small_components(mask, min_size)
    labels, _ = ndi.label(mask)
    return labels.astype(np.int32)


def instance_iou_matrix(prediction: np.ndarray, targets: Sequence[np.ndarray]) -> np.ndarray:
    """Return pairwise IoU for predicted labels and binary target masks."""
    prediction_count = int(prediction.max())
    target_count = len(targets)
    matrix = np.zeros((prediction_count, target_count), dtype=np.float32)
    if prediction_count == 0 or target_count == 0:
        return matrix

    prediction_areas = np.bincount(prediction.ravel(), minlength=prediction_count + 1)[1:]
    for target_index, target in enumerate(targets):
        target = np.asarray(target, dtype=bool)
        target_area = int(target.sum())
        overlaps = np.bincount(prediction[target].ravel(), minlength=prediction_count + 1)[1:]
        unions = prediction_areas + target_area - overlaps
        valid = unions > 0
        matrix[valid, target_index] = overlaps[valid] / unions[valid]
    return matrix


def match_instances(iou: np.ndarray, threshold: float = 0.5) -> dict[str, float | int]:
    """Perform one-to-one matching and calculate precision, recall, and F1."""
    prediction_count, target_count = iou.shape
    if prediction_count and target_count:
        rewards = (iou >= threshold).astype(np.float32) + iou / 1000
        prediction_indices, target_indices = linear_sum_assignment(rewards, maximize=True)
        true_positives = int(np.sum(iou[prediction_indices, target_indices] >= threshold))
    else:
        true_positives = 0

    false_positives = prediction_count - true_positives
    false_negatives = target_count - true_positives
    precision = true_positives / prediction_count if prediction_count else float(target_count == 0)
    recall = true_positives / target_count if target_count else float(prediction_count == 0)
    denominator = 2 * true_positives + false_positives + false_negatives
    f1 = 2 * true_positives / denominator if denominator else 1.0
    return {
        "tp": true_positives,
        "fp": false_positives,
        "fn": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def mean_average_precision(
    iou: np.ndarray, thresholds: Sequence[float] = tuple(np.arange(0.5, 1.0, 0.05))
) -> float:
    """Data Science Bowl-style mean precision across IoU thresholds."""
    scores = []
    for threshold in thresholds:
        match = match_instances(iou, float(threshold))
        denominator = int(match["tp"]) + int(match["fp"]) + int(match["fn"])
        scores.append(int(match["tp"]) / denominator if denominator else 1.0)
    return float(np.mean(scores))
