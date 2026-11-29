import numpy as np
import pytest
from defect_detection.classical.flange_inspection import inspect_flange


def test_empty_image_rejected():
    with pytest.raises(ValueError):
        inspect_flange(np.array([]))


def test_invalid_radius_rejected():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        inspect_flange(image, min_radius=20, max_radius=10)
