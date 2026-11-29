"""Image- and pixel-level metrics for anomaly localization experiments."""
from __future__ import annotations

import numpy as np


def binary_auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Compute AUROC using the rank-sum method; return None for one-class labels."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=bool).ravel()
    if scores.shape != labels.shape:
        raise ValueError("scores and labels must have the same number of elements")
    if not np.isfinite(scores).all():
        raise ValueError("scores contain NaN or infinite values")
    positives = int(labels.sum())
    negatives = int(labels.size - positives)
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    start = 0
    while start < scores.size:
        end = start + 1
        while end < scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    rank_sum = ranks[labels].sum()
    return float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def binary_metrics(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, float | int | None]:
    """Return thresholded precision/recall/F1 and AUROC."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=bool).ravel()
    if scores.shape != labels.shape:
        raise ValueError("scores and labels must have the same number of elements")
    predicted = scores >= threshold
    tp = int(np.logical_and(predicted, labels).sum())
    fp = int(np.logical_and(predicted, ~labels).sum())
    fn = int(np.logical_and(~predicted, labels).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold), "precision": float(precision),
        "recall": float(recall), "f1": float(f1),
        "auroc": binary_auroc(scores, labels), "support": int(labels.size),
    }


def evaluate_image_and_pixel(
    image_scores: list[float], image_labels: list[bool],
    anomaly_maps: list[np.ndarray] | None = None,
    ground_truth_masks: list[np.ndarray] | None = None,
    pixel_threshold: float = 0.5,
) -> dict:
    """Evaluate image-level AUROC and optional pixel-level localization metrics."""
    image_result = {"image_auroc": binary_auroc(np.asarray(image_scores), np.asarray(image_labels))}
    image_result["image_count"] = len(image_scores)
    if anomaly_maps is None or ground_truth_masks is None:
        image_result["pixel_metrics"] = None
        return image_result
    if len(anomaly_maps) != len(ground_truth_masks):
        raise ValueError("anomaly_maps and ground_truth_masks must have equal lengths")
    score_parts, label_parts = [], []
    for anomaly_map, mask in zip(anomaly_maps, ground_truth_masks):
        score = np.asarray(anomaly_map, dtype=np.float32).squeeze()
        truth = np.asarray(mask).squeeze() > 0
        if score.ndim != 2 or truth.ndim != 2:
            raise ValueError("each anomaly map and ground-truth mask must be 2D")
        if score.shape != truth.shape:
            raise ValueError("anomaly map and ground-truth mask shapes must match")
        score_parts.append(score.ravel())
        label_parts.append(truth.ravel())
    all_scores = np.concatenate(score_parts)
    all_labels = np.concatenate(label_parts)
    image_result["pixel_metrics"] = binary_metrics(all_scores, all_labels, pixel_threshold)
    return image_result
