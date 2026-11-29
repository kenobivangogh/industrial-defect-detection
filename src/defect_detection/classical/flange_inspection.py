"""Configurable circular-hole inspection based on the original flange exercise."""
from dataclasses import dataclass, asdict
import cv2
import numpy as np
from defect_detection.preprocessing.filters import read_image

@dataclass
class FlangeResult:
    detected_holes: int
    expected_holes: int
    passed: bool
    circles: list[tuple[int, int, int]]

    def to_dict(self) -> dict:
        return asdict(self)


def inspect_flange(image: np.ndarray, expected_holes: int = 8,
                   min_radius: int = 8, max_radius: int = 60,
                   dp: float = 1.2, min_dist: float = 20,
                   param1: float = 100, param2: float = 30) -> tuple[FlangeResult, np.ndarray]:
    if image is None or image.size == 0:
        raise ValueError("Input image is empty")
    if expected_holes < 1 or min_radius < 1 or max_radius < min_radius:
        raise ValueError("Invalid inspection configuration")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    raw = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=dp, minDist=min_dist,
                           param1=param1, param2=param2,
                           minRadius=min_radius, maxRadius=max_radius)
    circles = [] if raw is None else [tuple(map(int, c)) for c in np.round(raw[0]).astype(int)]
    passed = len(circles) == expected_holes
    result = FlangeResult(len(circles), expected_holes, passed, circles)
    annotated = image.copy()
    for x, y, r in circles:
        cv2.circle(annotated, (x, y), r, (0, 200, 0) if passed else (0, 140, 255), 2)
        cv2.circle(annotated, (x, y), 2, (255, 0, 0), 2)
    label = f"{'PASS' if passed else 'FAIL'} | holes: {len(circles)}/{expected_holes}"
    cv2.putText(annotated, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 160, 0) if passed else (0, 0, 220), 2, cv2.LINE_AA)
    return result, annotated


def inspect_flange_file(path: str, **kwargs):
    return inspect_flange(read_image(path), **kwargs)
