import csv
import io
import json

from defect_detection.reporting.demo_report import build_demo_report, csv_bytes, json_bytes


def test_report_preserves_unavailable_metrics_as_empty():
    report = build_demo_report(project_version="0.8.0", source="upload.png", model="classical",
        category="flange", metrics=None, prediction_count=1)
    assert report["metrics"] == {}
    assert "Not a production" in report["interpretation"]


def test_json_report_is_valid_and_contains_selected_record():
    report = build_demo_report(project_version="0.8.0", source="run", model="PatchCore",
        category="metal_nut", metrics={"image_auroc": 0.9}, prediction_count=10,
        selected_prediction={"id": "00001"})
    decoded = json.loads(json_bytes(report))
    assert decoded["selected_prediction"]["id"] == "00001"


def test_csv_report_has_metadata_and_metrics():
    report = build_demo_report(project_version="0.8.0", source="run", model="PatchCore",
        category="metal_nut", metrics={"image_auroc": 0.9}, prediction_count=10)
    rows = list(csv.reader(io.StringIO(csv_bytes(report).decode("utf-8-sig"))))
    assert ["metrics.image_auroc", "0.9"] in rows


def test_pdf_report_is_generated_when_reportlab_is_available():
    try:
        from defect_detection.reporting.demo_report import pdf_bytes
        payload = pdf_bytes(build_demo_report(project_version="0.8.0", source="demo", model="classical",
            category="flange", metrics={"passed": True}, prediction_count=1))
    except RuntimeError as exc:
        if "reportlab" in str(exc):
            return
        raise
    assert payload.startswith(b"%PDF")
