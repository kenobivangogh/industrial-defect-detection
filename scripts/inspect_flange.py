import argparse
import cv2
from defect_detection.classical.flange_inspection import inspect_flange_file
from defect_detection.reporting.report import save_report

p = argparse.ArgumentParser(description="Inspect circular holes on a flange image")
p.add_argument("image")
p.add_argument("--expected-holes", type=int, default=8)
p.add_argument("--min-radius", type=int, default=8)
p.add_argument("--max-radius", type=int, default=60)
p.add_argument("--output", default="outputs/flange_annotated.png")
p.add_argument("--report", default="outputs/flange_report.json")
a = p.parse_args()
result, annotated = inspect_flange_file(a.image, expected_holes=a.expected_holes,
                                        min_radius=a.min_radius, max_radius=a.max_radius)
cv2.imwrite(a.output, annotated)
save_report({"inspection": result.to_dict(), "source_image": a.image}, a.report)
print(f"{'PASS' if result.passed else 'FAIL'}: {result.detected_holes}/{result.expected_holes} holes")
print(f"Annotated image: {a.output}\nReport: {a.report}")
