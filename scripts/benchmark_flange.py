"""Small deterministic benchmark for the bundled flange sample images."""
from pathlib import Path
import json
import cv2
from defect_detection.classical.flange_inspection import inspect_flange

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "flange_pass.png": True,
    "flange_fail1.png": False,
    "flange_fail2.png": False,
}


def main() -> None:
    rows = []
    for filename, expected_pass in CASES.items():
        path = ROOT / "data" / "samples" / filename
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        result, _ = inspect_flange(image)
        rows.append({
            "image": filename,
            "expected_pass": expected_pass,
            "predicted_pass": result.passed,
            "detected_holes": result.detected_holes,
            "expected_holes": result.expected_holes,
            "correct": result.passed == expected_pass,
        })
    accuracy = sum(row["correct"] for row in rows) / len(rows)
    print(json.dumps({"sample_count": len(rows), "accuracy": accuracy, "cases": rows}, indent=2))


if __name__ == "__main__":
    main()
