import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_anomaly import parse_args, run_experiment


def _make_tiny_mvtec(root: Path) -> None:
    category = root / "metal_nut"
    train = category / "train" / "good"
    test_good = category / "test" / "good"
    test_defect = category / "test" / "bent"
    masks = category / "ground_truth" / "bent"
    for folder in (train, test_good, test_defect, masks):
        folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(train / "train.png"), np.zeros((12, 12, 3), dtype=np.uint8))
    cv2.imwrite(str(test_good / "good.png"), np.full((12, 12, 3), 40, dtype=np.uint8))
    cv2.imwrite(str(test_defect / "defect.png"), np.full((12, 12, 3), 180, dtype=np.uint8))
    mask = np.zeros((12, 12), dtype=np.uint8)
    mask[3:8, 3:8] = 255
    cv2.imwrite(str(masks / "defect.png"), mask)


def test_validate_only_audits_and_writes_manifest_without_anomalib(tmp_path: Path):
    data_root = tmp_path / "dataset"
    _make_tiny_mvtec(data_root)
    output = tmp_path / "run"
    args = parse_args([
        "--data-root", str(data_root), "--category", "metal_nut",
        "--output", str(output), "--validate-only",
    ])
    manifest = run_experiment(args)
    assert manifest["status"] == "validated"
    assert manifest["dataset_counts"]["train_good"] == 1
    assert json.loads((output / "run_manifest.json").read_text())["status"] == "validated"
    assert json.loads((output / "metal_nut_dataset_audit.json").read_text())["valid"] is True


def test_training_refuses_dataset_with_missing_defect_mask(tmp_path: Path):
    data_root = tmp_path / "dataset"
    _make_tiny_mvtec(data_root)
    (data_root / "metal_nut" / "ground_truth" / "bent" / "defect.png").unlink()
    args = parse_args(["--data-root", str(data_root), "--output", str(tmp_path / "run"), "--validate-only"])
    with pytest.raises(ValueError, match="integrity audit failed"):
        run_experiment(args)


def test_invalid_training_parameters_are_rejected(tmp_path: Path):
    data_root = tmp_path / "dataset"
    _make_tiny_mvtec(data_root)
    args = parse_args(["--data-root", str(data_root), "--output", str(tmp_path / "run"), "--epochs", "0"])
    with pytest.raises(ValueError, match="epochs"):
        run_experiment(args)
