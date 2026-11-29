"""Utilities for rendering anomaly maps without depending on Anomalib."""
from __future__ import annotations

import cv2
import numpy as np


def normalize_anomaly_map(anomaly_map: np.ndarray) -> np.ndarray:
    """Convert a 2D anomaly map to uint8 [0, 255], safely handling constants."""
    values = np.asarray(anomaly_map, dtype=np.float32).squeeze()
    if values.ndim != 2:
        raise ValueError("anomaly_map must resolve to a 2D array")
    if not np.isfinite(values).all():
        raise ValueError("anomaly_map contains NaN or infinite values")
    low, high = float(values.min()), float(values.max())
    if high - low < 1e-12:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.clip((values - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)


def overlay_anomaly_map(image: np.ndarray, anomaly_map: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a JET heatmap over a BGR image."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a valid 3-channel BGR image")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    heat = cv2.applyColorMap(normalize_anomaly_map(anomaly_map), cv2.COLORMAP_JET)
    heat = cv2.resize(heat, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(image, 1.0 - alpha, heat, alpha, 0)
