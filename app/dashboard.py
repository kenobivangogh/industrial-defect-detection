"""Optional Streamlit UI for the classical inspection MVP."""
import cv2
import streamlit as st
from defect_detection.classical.flange_inspection import inspect_flange

st.set_page_config(page_title="Industrial Inspection", layout="wide")
st.title("Industrial Part Inspection")
st.caption("MVP: configurable circular-hole inspection using OpenCV")
upload = st.file_uploader("Upload a part image", type=["png", "jpg", "jpeg"])
expected = st.number_input("Expected number of holes", min_value=1, max_value=100, value=8)
min_r = st.number_input("Minimum hole radius (px)", min_value=1, max_value=300, value=8)
max_r = st.number_input("Maximum hole radius (px)", min_value=1, max_value=500, value=60)
if upload:
    import numpy as np
    raw = np.frombuffer(upload.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    result, annotated = inspect_flange(image, int(expected), int(min_r), int(max_r))
    left, right = st.columns(2)
    left.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Input image", use_container_width=True)
    right.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Inspection result", use_container_width=True)
    st.metric("Detected holes", f"{result.detected_holes} / {result.expected_holes}")
    st.success("PASS") if result.passed else st.error("FAIL")
    st.json(result.to_dict())
