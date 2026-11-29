"""Multi-instance template matching with non-maximum suppression."""
import cv2
import numpy as np
from defect_detection.preprocessing.filters import read_image


def match_template(image: np.ndarray, template: np.ndarray, threshold: float = 0.75,
                   nms_threshold: float = 0.3) -> list[tuple[int, int, int, int, float]]:
    if image is None or template is None or image.size == 0 or template.size == 0:
        raise ValueError("Image and template must be non-empty")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    templ = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY) if template.ndim == 3 else template
    th, tw = templ.shape[:2]
    if th > gray.shape[0] or tw > gray.shape[1]:
        raise ValueError("Template must not be larger than the source image")
    scores = cv2.matchTemplate(gray, templ, cv2.TM_CCOEFF_NORMED)
    ys, xs = np.where(scores >= threshold)
    boxes = [[int(x), int(y), int(tw), int(th)] for x, y in zip(xs, ys)]
    confidences = [float(scores[y, x]) for x, y in zip(xs, ys)]
    if not boxes:
        return []
    indices = cv2.dnn.NMSBoxes(boxes, confidences, threshold, nms_threshold)
    if len(indices) == 0:
        return []
    return [(boxes[int(i)][0], boxes[int(i)][1], tw, th, confidences[int(i)])
            for i in np.array(indices).flatten()]


def inspect_fasteners(image_path: str, bolt_template_path: str, nut_template_path: str,
                      threshold: float = 0.50) -> tuple[dict, np.ndarray]:
    image = read_image(image_path)
    bolt = cv2.imread(str(bolt_template_path), cv2.IMREAD_GRAYSCALE)
    nut = cv2.imread(str(nut_template_path), cv2.IMREAD_GRAYSCALE)
    if bolt is None or nut is None:
        raise FileNotFoundError("Could not read bolt or nut template")
    bolts = match_template(image, bolt, threshold)
    nuts = match_template(image, nut, threshold)
    annotated = image.copy()
    for x, y, w, h, score in bolts:
        cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 220, 0), 2)
        cv2.putText(annotated, f"bolt {score:.2f}", (x, max(15, y-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)
    for x, y, w, h, score in nuts:
        cv2.rectangle(annotated, (x, y), (x+w, y+h), (255, 120, 0), 2)
        cv2.putText(annotated, f"nut {score:.2f}", (x, max(15, y-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 120, 0), 1)
    return {"bolt_count": len(bolts), "nut_count": len(nuts),
            "bolts": bolts, "nuts": nuts}, annotated
