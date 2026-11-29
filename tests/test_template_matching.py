import numpy as np
import pytest
from defect_detection.classical.template_matching import match_template


def test_template_larger_than_image_rejected():
    image = np.zeros((10, 10), dtype=np.uint8)
    template = np.zeros((20, 20), dtype=np.uint8)
    with pytest.raises(ValueError):
        match_template(image, template)


def test_supplied_fastener_sample_counts():
    from pathlib import Path
    from defect_detection.classical.template_matching import inspect_fasteners

    samples = Path(__file__).parents[1] / "data" / "samples"
    result, _ = inspect_fasteners(
        str(samples / "bolts_nuts.jpg"),
        str(samples / "bolt_template.jpg"),
        str(samples / "nut_template.jpg"),
    )
    # Ground truth manually counted from the bundled sample: 6 bolts, 8 nuts.
    assert result["bolt_count"] == 6
    assert result["nut_count"] == 8
