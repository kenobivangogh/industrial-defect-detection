"""Demo dashboard for classical inspection and trained anomaly result review."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from defect_detection.classical.flange_inspection import inspect_flange
from defect_detection.reporting.demo_report import build_demo_report, csv_bytes, json_bytes, pdf_bytes

PROJECT_VERSION = "0.8.0"
st.set_page_config(page_title="Industrial Defect Detection", page_icon="🔎", layout="wide")
st.title("Industrial Defect Detection")
st.caption("Computer vision inspection · anomaly localization · experiment reporting")
st.markdown("Upload a part image for classical inspection, or explore predictions exported by a trained anomaly model.")


def _safe_metric(value):
    if value is None:
        return "N/A"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    return "N/A" if not np.isfinite(value) else f"{value:.4f}"


classical_tab, deep_tab, about_tab = st.tabs(["Image inspection", "Anomaly results", "About & limitations"])
with classical_tab:
    st.subheader("Classical flange inspection")
    upload = st.file_uploader("Upload a flange image", type=["png", "jpg", "jpeg"], key="flange_upload")
    a, b, c = st.columns(3)
    expected = a.number_input("Expected holes", min_value=1, max_value=100, value=8)
    min_r = b.number_input("Minimum radius (px)", min_value=1, max_value=300, value=8)
    max_r = c.number_input("Maximum radius (px)", min_value=2, max_value=500, value=60)
    if max_r <= min_r:
        st.error("Maximum radius must be greater than minimum radius.")
    elif upload:
        raw = np.frombuffer(upload.getvalue(), dtype=np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if image is None:
            st.error("The uploaded file could not be decoded as an image.")
        else:
            result, annotated = inspect_flange(image, int(expected), int(min_r), int(max_r))
            left, right = st.columns(2)
            left.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Input image", use_container_width=True)
            right.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Annotated inspection", use_container_width=True)
            m1, m2 = st.columns(2)
            m1.metric("Detected holes", f"{result.detected_holes} / {result.expected_holes}")
            m2.metric("Inspection", "PASS" if result.passed else "FAIL")
            st.json(result.to_dict())
            report = build_demo_report(project_version=PROJECT_VERSION, source=upload.name,
                model="Classical Hough-circle inspection", category="flange", metrics=result.to_dict(),
                prediction_count=1, selected_prediction=result.to_dict())
            st.download_button("Download inspection JSON", json_bytes(report), "flange_inspection_report.json", "application/json")
            st.download_button("Download inspection CSV", csv_bytes(report), "flange_inspection_report.csv", "text/csv")
            try:
                st.download_button("Download inspection PDF", pdf_bytes(report), "flange_inspection_report.pdf", "application/pdf")
            except RuntimeError:
                st.caption("PDF export is unavailable. Install the optional app dependencies to enable it.")
    else:
        st.info("Upload a flange image to run the classical inspection demo.")

with deep_tab:
    st.subheader("Trained anomaly model results")
    st.info("This view reads exported predictions from a completed local Anomalib run. It does not create predictions from an untrained model.")
    results_dir_text = st.text_input("Prediction artifacts directory", "results/anomaly/predictions")
    results_dir = Path(results_dir_text).expanduser()
    csv_path = results_dir / "predictions.csv"
    if not csv_path.is_file():
        st.warning(f"Prediction index not found: {csv_path}. Complete a local training/prediction run first.")
    else:
        try:
            frame = pd.read_csv(csv_path)
            required = {"id", "image_path", "pred_score", "gt_label"}
            missing = required - set(frame.columns)
            if missing:
                st.error(f"Prediction index is missing columns: {', '.join(sorted(missing))}")
            elif frame.empty:
                st.warning("The prediction index is empty.")
            else:
                summary_path = results_dir / "artifact_summary.json"
                summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
                metrics = summary.get("metrics") or {}
                st.caption(f"Loaded {len(frame)} prediction records")
                c1, c2, c3 = st.columns(3)
                c1.metric("Image AUROC", _safe_metric(metrics.get("image_auroc")))
                pixel = metrics.get("pixel_metrics") or {}
                c2.metric("Pixel F1", _safe_metric(pixel.get("f1")))
                c3.metric("Prediction count", str(summary.get("prediction_count", len(frame))))
                selected = st.selectbox("Select prediction", frame["id"].astype(str).tolist())
                record = frame.loc[frame["id"].astype(str) == selected].iloc[0]
                record_dict = record.where(pd.notna(record), None).to_dict()
                st.write({"image_path": record_dict.get("image_path"), "anomaly_score": record_dict.get("pred_score"), "ground_truth_label": record_dict.get("gt_label")})
                image_cols = st.columns(3)
                source_path = Path(str(record_dict.get("image_path") or ""))
                if source_path.is_file():
                    image_cols[0].image(str(source_path), caption="Original image", use_container_width=True)
                map_path = results_dir / "anomaly_maps" / f"{selected}.png"
                overlay_path = results_dir / "overlays" / f"{selected}.png"
                mask_path = results_dir / "ground_truth_masks" / f"{selected}.png"
                if map_path.is_file():
                    image_cols[1].image(str(map_path), caption="Anomaly heatmap", use_container_width=True)
                if overlay_path.is_file():
                    image_cols[2].image(str(overlay_path), caption="Heatmap overlay", use_container_width=True)
                if mask_path.is_file():
                    st.image(str(mask_path), caption="Ground-truth mask", width=320)
                report = build_demo_report(project_version=PROJECT_VERSION, source=str(results_dir),
                    model="Anomalib exported predictions", category=None, metrics=metrics,
                    prediction_count=len(frame), selected_prediction=record_dict)
                d1, d2, d3 = st.columns(3)
                d1.download_button("Download JSON report", json_bytes(report), "anomaly_demo_report.json", "application/json")
                d2.download_button("Download CSV report", csv_bytes(report), "anomaly_demo_report.csv", "text/csv")
                try:
                    d3.download_button("Download PDF report", pdf_bytes(report), "anomaly_demo_report.pdf", "application/pdf")
                except RuntimeError:
                    d3.caption("PDF: install app dependencies")
                with st.expander("Prediction index"):
                    st.dataframe(frame, use_container_width=True)
        except (OSError, ValueError, json.JSONDecodeError, pd.errors.ParserError) as exc:
            st.error(f"Could not read prediction artifacts: {exc}")

with about_tab:
    st.subheader("What this demo does — and does not — establish")
    st.markdown("""
    - Classical flange inspection runs on the uploaded image using the configured geometric detector.
    - Deep-learning heatmaps and metrics are displayed only when exported by a completed local model run.
    - AUROC and pixel metrics describe the selected dataset split/category; they are not universal production guarantees.
    - A heatmap is a localization aid, not proof that a highlighted region is defective.
    - Production use still requires representative line data, camera/lighting calibration, acceptance thresholds, latency tests and monitoring.
    - MVTec AD is not bundled and its CC BY-NC-SA 4.0 terms exclude commercial use.
    """)
