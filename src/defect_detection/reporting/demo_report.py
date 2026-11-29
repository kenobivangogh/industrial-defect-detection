"""Portable JSON/CSV/PDF report helpers for demo inspection results."""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from typing import Any


def build_demo_report(*, project_version: str, source: str, model: str,
                      category: str | None, metrics: dict[str, Any] | None,
                      prediction_count: int, selected_prediction: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build a timestamped report without inventing unavailable metrics."""
    return {
        "report_type": "industrial_defect_detection_demo",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "project_version": project_version,
        "source": source,
        "model": model,
        "category": category,
        "prediction_count": int(prediction_count),
        "metrics": metrics or {},
        "selected_prediction": selected_prediction or {},
        "interpretation": (
            "Experimental results for the selected local dataset/run only. "
            "Not a production acceptance result or a guarantee of defect detection."
        ),
    }


def json_bytes(report: dict[str, Any]) -> bytes:
    return (json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n").encode("utf-8")


def csv_bytes(report: dict[str, Any]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["field", "value"])
    for key in ("generated_at", "project_version", "source", "model", "category", "prediction_count"):
        writer.writerow([key, report.get(key, "")])
    for key, value in (report.get("metrics") or {}).items():
        writer.writerow([f"metrics.{key}", json.dumps(value, ensure_ascii=False, default=str)])
    for key, value in (report.get("selected_prediction") or {}).items():
        writer.writerow([f"selected_prediction.{key}", json.dumps(value, ensure_ascii=False, default=str)])
    writer.writerow(["interpretation", report.get("interpretation", "")])
    return stream.getvalue().encode("utf-8-sig")


def pdf_bytes(report: dict[str, Any]) -> bytes:
    """Render a compact PDF report; reportlab is an optional app dependency."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
        from reportlab.lib import colors
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise RuntimeError("PDF export requires reportlab; install the app dependencies") from exc

    output = io.BytesIO()
    doc = SimpleDocTemplate(output, pagesize=A4, rightMargin=42, leftMargin=42, topMargin=42, bottomMargin=42)
    styles = getSampleStyleSheet()
    story = [Paragraph("Industrial Defect Detection — Demo Report", styles["Title"]), Spacer(1, 12)]
    rows = [["Field", "Value"]]
    for key in ("generated_at", "project_version", "source", "model", "category", "prediction_count"):
        rows.append([key.replace("_", " ").title(), str(report.get(key, "—"))])
    for key, value in (report.get("metrics") or {}).items():
        rows.append([f"Metric: {key}", str(value)])
    table = Table(rows, colWidths=[150, 330], repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263445")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C7CDD4")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F4F7")]),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.extend([table, Spacer(1, 14), Paragraph(report.get("interpretation", ""), styles["BodyText"])])
    doc.build(story)
    return output.getvalue()
