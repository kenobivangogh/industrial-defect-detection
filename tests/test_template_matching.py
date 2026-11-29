import numpy as np
import pytest
from defect_detection.classical.template_matching import match_template


def test_template_larger_than_image_rejected():
    image = np.zeros((10, 10), dtype=np.uint8)
    template = np.zeros((20, 20), dtype=np.uint8)
    with pytest.raises(ValueError):
        match_template(image, template)
