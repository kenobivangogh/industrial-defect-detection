from pathlib import Path
import cv2
import numpy as np
import pytest
from defect_detection.classical.flange_inspection import inspect_flange

SAMPLES = Path(__file__).parents[1] / "data" / "samples"


def test_empty_image_rejected():
    with pytest.raises(ValueError):
        inspect_flange(np.array([]))


def test_invalid_radius_rejected():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        inspect_flange(image, min_radius=20, max_radius=10)


@pytest.mark.parametrize(
    ("filename", "expected_pass", "expected_count"),
    [
        ("flange_pass.png", True, 8),
        ("flange_fail1.png", False, 7),
        ("flange_fail2.png", False, 7),
    ],
)
def test_supplied_flange_cases(filename, expected_pass, expected_count):
    image = cv2.imread(str(SAMPLES / filename))
    assert image is not None
    result, _ = inspect_flange(image)
    assert result.passed is expected_pass
    assert result.detected_holes == expected_count
