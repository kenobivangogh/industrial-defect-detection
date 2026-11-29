from pathlib import Path

import numpy as np
import pytest

from defect_detection.anomaly.dataset import DatasetLayout
from defect_detection.anomaly.visualization import normalize_anomaly_map, overlay_anomaly_map


def test_dataset_layout_counts_images(tmp_path: Path):
    root = tmp_path / "metal_nut"
    (root / "train" / "good").mkdir(parents=True)
    (root / "test" / "good").mkdir(parents=True)
    (root / "train" / "good" / "a.png").write_bytes(b"x")
    (root / "test" / "good" / "b.png").write_bytes(b"x")
    assert DatasetLayout(tmp_path, "metal_nut").validate() == {"train_good": 1, "test": 1}


def test_dataset_layout_missing_folder_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        DatasetLayout(tmp_path, "metal_nut").validate()


def test_normalize_map_constant_and_range():
    assert np.all(normalize_anomaly_map(np.ones((4, 4))) == 0)
    result = normalize_anomaly_map(np.array([[0.0, 1.0], [2.0, 3.0]]))
    assert result.dtype == np.uint8
    assert result.min() == 0 and result.max() == 255


def test_overlay_returns_same_shape():
    image = np.zeros((16, 20, 3), dtype=np.uint8)
    anomaly = np.zeros((4, 5), dtype=np.float32)
    assert overlay_anomaly_map(image, anomaly).shape == image.shape


def test_overlay_rejects_bad_alpha():
    with pytest.raises(ValueError):
        overlay_anomaly_map(np.zeros((4, 4, 3), dtype=np.uint8), np.zeros((4, 4)), 1.5)
