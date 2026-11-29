"""Configurable flange-hole inspection using Hough Circle Transform.

The default radius range is calibrated to the supplied coursework samples.
For a new camera/part, calibrate these values before relying on PASS/FAIL.
"""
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
    issues: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def inspect_flange(
    image: np.ndarray,
    expected_holes: int = 8,
    min_radius: int = 14,
    max_radius: int = 28,
    dp: float = 1.2,
    min_dist: float = 20,
    param1: float = 100,
    param2: float = 30,
) -> tuple[FlangeResult, np.ndarray]:
    """Detect flange holes and compare the count with the expected count.

    The tighter default radius range rejects the small false-positive circle
    present in ``flange_fail2.png``. Parameters remain configurable because
    radius and lighting depend on the camera and physical part.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image is empty")
    if expected_holes < 1 or min_radius < 1 or max_radius < min_radius:
        raise ValueError("Invalid inspection configuration")
    if image.ndim not in (2, 3):
        raise ValueError("Image must be grayscale or color")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    raw = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT, dp=dp, minDist=min_dist,
        param1=param1, param2=param2,
        minRadius=min_radius, maxRadius=max_radius,
    )
    circles = [] if raw is None else [tuple(map(int, c)) for c in np.round(raw[0]).astype(int)]

    issues: list[str] = []
    if len(circles) != expected_holes:
        issues.append(f"Expected {expected_holes} holes, detected {len(circles)}")
    passed = not issues
    result = FlangeResult(len(circles), expected_holes, passed, circles, issues)

    annotated = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    color = (0, 170, 0) if passed else (0, 0, 220)
    for x, y, radius in circles:
        cv2.circle(annotated, (x, y), radius, color, 2)
        cv2.circle(annotated, (x, y), 2, (255, 0, 0), 2)
    label = f"{'PASS' if passed else 'FAIL'} | holes: {len(circles)}/{expected_holes}"
    cv2.putText(annotated, label, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                color, 2, cv2.LINE_AA)
    return result, annotated


def inspect_flange_file(path: str, **kwargs):
    return inspect_flange(read_image(path), **kwargs)
