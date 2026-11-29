"""Streamlit dashboard for classical inspection and deep anomaly results."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from defect_detection.classical.flange_inspection import inspect_flange

st.set_page_config(page_title="Industrial Defect Detection", layout="wide")
st.title("Industrial Defect Detection")
st.caption("Classical inspection + deep-learning anomaly experiment explorer")

classical_tab, deep_tab = st.tabs(["Classical CV · Flange", "Deep Learning · Anomaly Results"])
with classical_tab:
    st.subheader("Flange hole inspection")
    upload = st.file_uploader("Upload a part image", type=["png", "jpg", "jpeg"], key="flange_upload")
    c1, c2 = st.columns(2)
    expected = c1.number_input("Expected number of holes", min_value=1, max_value=100, value=8)
    min_r = c2.number_input("Minimum hole radius (px)", min_value=1, max_value=300, value=8)
    max_r = st.number_input("Maximum hole radius (px)", min_value=1, max_value=500, value=60)
    if upload:
        raw = np.frombuffer(upload.getvalue(), dtype=np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        result, annotated = inspect_flange(image, int(expected), int(min_r), int(max_r))
        left, right = st.columns(2)
        left.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Input image", use_container_width=True)
        right.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Inspection result", use_container_width=True)
        st.metric("Detected holes", f"{result.detected_holes} / {result.expected_holes}")
        st.success("PASS") if result.passed else st.error("FAIL")
        st.json(result.to_dict())

with deep_tab:
    st.subheader("Trained model prediction explorer")
    st.info("Train PatchCore or EfficientAD first. This tab reads the exported predictions folder; it does not claim to run an untrained model.")
    results_dir = Path(st.text_input("Prediction artifacts directory", "results/anomaly/predictions")).expanduser()
    csv_path = results_dir / "predictions.csv"
    if csv_path.is_file():
        frame = pd.read_csv(csv_path)
        summary_path = results_dir / "artifact_summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            st.metric("Exported predictions", summary.get("prediction_count", len(frame)))
            st.json(summary.get("metrics", {}))
        if not frame.empty:
            selected = st.selectbox("Select prediction", frame["id"].astype(str).tolist())
            record = frame.loc[frame["id"].astype(str) == selected].iloc[0]
            st.write({"image_path": record.get("image_path", ""), "pred_score": record.get("pred_score"), "ground_truth_label": record.get("gt_label")})
            map_path = results_dir / "anomaly_maps" / f"{selected}.png"
            overlay_path = results_dir / "overlays" / f"{selected}.png"
            mask_path = results_dir / "ground_truth_masks" / f"{selected}.png"
            columns = st.columns(3)
            source_path = str(record.get("image_path", ""))
            if source_path and Path(source_path).is_file():
                columns[0].image(source_path, caption="Original", use_container_width=True)
            if map_path.is_file():
                columns[1].image(str(map_path), caption="Anomaly map", use_container_width=True)
            if overlay_path.is_file():
                columns[2].image(str(overlay_path), caption="Overlay", use_container_width=True)
            if mask_path.is_file():
                st.image(str(mask_path), caption="Ground-truth mask", width=320)
        with st.expander("Prediction index"):
            st.dataframe(frame, use_container_width=True)
    else:
        st.warning(f"Prediction index not found: {csv_path}. Run scripts/train_anomaly.py first.")
