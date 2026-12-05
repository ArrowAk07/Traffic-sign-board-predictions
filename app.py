"""Interactive dashboard for local traffic-sign image review."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import streamlit as st

from signsense.inference import predict_image

st.set_page_config(page_title="SignSense", page_icon="🚦", layout="wide")
st.title("🚦 SignSense")
st.caption("Local traffic-sign review. Images are processed by the model on this machine.")

with st.sidebar:
    st.header("Model settings")
    weights = st.text_input("Weights path", value="runs/traffic-sign/weights/best.pt")
    confidence = st.slider("Minimum confidence", 0.05, 0.95, 0.40, 0.05)
    st.info("For best results, use weights trained on your traffic-sign dataset.")

upload = st.file_uploader("Upload a road image", type=["jpg", "jpeg", "png", "webp"])
if upload:
    suffix = Path(upload.name).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
        temp.write(upload.getbuffer())
        image_path = temp.name
    try:
        frame, report = predict_image(weights, image_path, confidence)
        left, right = st.columns([2, 1])
        with left:
            st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption="Annotated result", use_container_width=True)
        with right:
            st.metric("Detections", len(report.predictions))
            if report.cues:
                for cue in report.cues:
                    getattr(st, cue.level if cue.level in {"info", "warning", "error"} else "info")(f"**{cue.title}** — {cue.detail}")
            else:
                st.info("No detections above the selected confidence threshold.")
            st.json(report.to_dict())
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        st.error(f"Inference could not run: {error}")
    finally:
        Path(image_path).unlink(missing_ok=True)
else:
    st.markdown("Upload an image to begin. The dashboard will show bounding boxes, confidences, and explainable review cues.")
