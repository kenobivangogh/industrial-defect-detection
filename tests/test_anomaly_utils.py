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


def test_binary_auroc_perfect_and_ties():
    from defect_detection.anomaly.metrics import binary_auroc
    assert binary_auroc(np.array([0.1, 0.9]), np.array([0, 1])) == 1.0
    assert binary_auroc(np.array([0.5, 0.5]), np.array([0, 1])) == 0.5
    assert binary_auroc(np.array([0.1, 0.2]), np.array([1, 1])) is None


def test_binary_metrics_counts():
    from defect_detection.anomaly.metrics import binary_metrics
    result = binary_metrics(np.array([0.1, 0.8, 0.9]), np.array([0, 1, 0]), 0.5)
    assert result["precision"] == 0.5
    assert result["recall"] == 1.0
    assert result["f1"] == 2 / 3


def test_image_and_pixel_metrics():
    from defect_detection.anomaly.metrics import evaluate_image_and_pixel
    result = evaluate_image_and_pixel(
        [0.1, 0.9], [False, True],
        [np.array([[0.0, 0.1], [0.2, 0.9]]), np.array([[0.0, 0.8], [0.9, 1.0]])],
        [np.zeros((2, 2)), np.array([[0, 1], [1, 1]])],
    )
    assert result["image_auroc"] == 1.0
    assert result["pixel_metrics"]["auroc"] is not None


def test_prediction_artifact_export(tmp_path: Path):
    from defect_detection.anomaly.artifacts import export_prediction_batches
    batch = {
        "anomaly_map": np.array([[[0.0, 0.2], [0.8, 1.0]]], dtype=np.float32),
        "pred_score": np.array([0.9]), "gt_label": np.array([1]),
        "gt_mask": np.array([[[0, 0], [1, 1]]]), "image_path": np.array(["missing.png"]),
    }
    result = export_prediction_batches([batch], tmp_path / "out")
    assert result["prediction_count"] == 1
    assert (tmp_path / "out" / "predictions.csv").is_file()
    assert (tmp_path / "out" / "anomaly_maps" / "00000.npy").is_file()
    assert (tmp_path / "out" / "ground_truth_masks" / "00000.png").is_file()


def test_onnx_runtime_benchmark_with_fake_session(tmp_path: Path):
    from defect_detection.anomaly.runtime_benchmark import benchmark_session

    class Input:
        name = "input"

    class FakeSession:
        def get_inputs(self):
            return [Input()]

        def run(self, _outputs, feed):
            assert feed["input"].shape == (1, 3, 16, 16)
            return [np.zeros((1, 1, 16, 16), dtype=np.float32)]

    image_path = tmp_path / "sample.png"
    import cv2
    cv2.imwrite(str(image_path), np.zeros((20, 20, 3), dtype=np.uint8))
    report = benchmark_session(FakeSession(), [image_path], (16, 16), warmup=1, repeats=2)
    assert report["runs"] == 2
    assert report["latency_ms_mean"] >= 0
    assert report["throughput_fps_from_mean"] is not None


def test_onnx_runtime_benchmark_rejects_empty_images():
    from defect_detection.anomaly.runtime_benchmark import benchmark_session
    with pytest.raises(ValueError):
        benchmark_session(object(), [])


def test_dataset_audit_validates_images_and_masks(tmp_path: Path):
    import cv2

    category = tmp_path / "metal_nut"
    train = category / "train" / "good"
    test_good = category / "test" / "good"
    test_defect = category / "test" / "bent"
    masks = category / "ground_truth" / "bent"
    for folder in (train, test_good, test_defect, masks):
        folder.mkdir(parents=True)
    image = np.zeros((12, 14, 3), dtype=np.uint8)
    cv2.imwrite(str(train / "train.png"), image)
    cv2.imwrite(str(test_good / "good.png"), np.full((12, 14, 3), 1, dtype=np.uint8))
    cv2.imwrite(str(test_defect / "defect.png"), np.full((12, 14, 3), 2, dtype=np.uint8))
    cv2.imwrite(str(masks / "defect.png"), np.zeros((12, 14), dtype=np.uint8))

    report = DatasetLayout(tmp_path, "metal_nut").audit()
    assert report["valid"] is True
    assert report["counts"]["test_defective"] == 1
    assert report["integrity"]["missing_masks"] == []


def test_dataset_audit_reports_missing_mask_and_corrupt_image(tmp_path: Path):
    import cv2

    category = tmp_path / "metal_nut"
    train = category / "train" / "good"
    test_good = category / "test" / "good"
    test_defect = category / "test" / "scratch"
    for folder in (train, test_good, test_defect):
        folder.mkdir(parents=True)
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    cv2.imwrite(str(train / "train.png"), image)
    cv2.imwrite(str(test_good / "good.png"), image)
    (test_defect / "broken.png").write_bytes(b"not an image")

    report = DatasetLayout(tmp_path, "metal_nut").audit(check_hashes=False)
    assert report["valid"] is False
    assert len(report["integrity"]["unreadable_images"]) == 1
    assert len(report["integrity"]["missing_masks"]) == 1
