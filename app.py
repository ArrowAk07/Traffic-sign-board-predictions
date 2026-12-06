"""SignSense image review dashboard."""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import replace
from pathlib import Path

import cv2
import streamlit as st

from signsense.inference import predict_image

st.set_page_config(page_title="SignSense | Traffic sign detection", page_icon="🚦", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background: #f6f8fc; color: #1b2942; }
    .block-container { max-width: 1120px; padding-top: 2rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] { background: #fff; border-right: 1px solid #e4eaf4; }
    .brand { color: #2463dc; font-size: .82rem; font-weight: 800; letter-spacing: .13em; text-transform: uppercase; }
    .hero-title { color: #10213d; font-size: clamp(2.2rem, 5vw, 3.6rem); line-height: 1.05; font-weight: 800; letter-spacing: -.045em; margin: .55rem 0 .8rem; }
    .hero-copy { color: #50627e; font-size: 1.08rem; line-height: 1.6; max-width: 670px; margin: 0; }
    .hero-tag { display: inline-block; color: #2463dc; background: #eaf1ff; border: 1px solid #d8e5ff; border-radius: 100px; padding: .3rem .8rem; font-size: .75rem; font-weight: 700; }
    .section-kicker { color: #3468c6; font-size: .73rem; font-weight: 800; letter-spacing: .12em; text-transform: uppercase; margin-top: 1.8rem; }
    .section-title { color: #152641; font-size: 1.55rem; font-weight: 750; letter-spacing: -.02em; margin: .25rem 0 .3rem; }
    .section-copy { color: #61718a; font-size: .93rem; margin: 0 0 1rem; }
    .examples { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .85rem; }
    .example { background: white; border: 1px solid #e3e9f3; border-radius: 18px; padding: 1.15rem; min-height: 190px; }
    .example-icon { height: 76px; display: flex; align-items: center; }
    .speed-sign { width: 58px; height: 58px; border: 7px solid #e74448; background: white; color: #152641; border-radius: 50%; display: grid; place-items: center; font-size: 21px; font-weight: 850; }
    .stop-sign { width: 61px; height: 61px; display: grid; place-items: center; background: #df4148; color: white; clip-path: polygon(30% 0,70% 0,100% 30%,100% 70%,70% 100%,30% 100%,0 70%,0 30%); font-size: 14px; font-weight: 850; }
    .signal { background: #26344d; width: 30px; padding: 5px; border-radius: 9px; display: grid; gap: 4px; }
    .signal span { display: block; width: 20px; height: 20px; border-radius: 50%; background: #697487; }
    .signal span:first-child { background: #ec5258; }
    .signal span:last-child { background: #4acb91; }
    .example strong { display: block; color: #1b2b46; font-size: .98rem; margin: .55rem 0 .25rem; }
    .example p { color: #667892; font-size: .84rem; line-height: 1.45; margin: 0; }
    .examples-note { color: #78869a; font-size: .76rem; margin-top: .65rem; }
    .tip { background: #eef4ff; border: 1px solid #dce8ff; padding: 1rem 1.15rem; border-radius: 14px; color: #365174; line-height: 1.55; }
    div.stButton > button { border-radius: 10px; font-weight: 700; }
    @media (max-width: 680px) { .examples { grid-template-columns: 1fr; } .example { min-height: 0; } }
    </style>
    <div class="brand">● &nbsp; SignSense</div>
    <div style="height: 1.4rem"></div>
    <span class="hero-tag">COMPUTER VISION DEMO</span>
    <div class="hero-title">See the signs.<br>Explore the results.</div>
    <p class="hero-copy">Upload a road image to see what this traffic sign model can find, with bounding boxes and confidence scores.</p>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Detection settings")
    confidence = st.slider(
        "Minimum confidence", 0.05, 0.95, 0.40, 0.05,
        help="Lower values may show more detections, including incorrect ones.",
    )
    st.caption("Lowering the threshold may find more signs, but can also increase mistakes.")
    st.divider()
    st.markdown("**About this model**")
    st.caption("A small experimental detector trained on selected traffic-light and road-sign images.")
    st.caption("This is a demo, not a driving or safety system. Predictions can be wrong or missing.")

st.markdown(
    """
    <div class="section-kicker">01 / Before you start</div>
    <div class="section-title">What can it recognize?</div>
    <p class="section-copy">Try a clear, front-facing image containing one of these supported sign types.</p>
    <div class="examples">
      <div class="example"><div class="example-icon"><div class="speed-sign">30</div></div><strong>Speed limits</strong><p>Circular signs with 10–120 in steps of 10, such as 30 or 50 km/h.</p></div>
      <div class="example"><div class="example-icon"><div class="stop-sign">STOP</div></div><strong>STOP signs</strong><p>Red, octagonal STOP signs visible in the scene.</p></div>
      <div class="example"><div class="example-icon"><div class="signal"><span></span><span></span><span></span></div></div><strong>Traffic lights</strong><p>Traffic lights showing a red or green signal.</p></div>
    </div>
    <p class="examples-note">Illustrations show supported categories, not example photos or guaranteed results.</p>
    """,
    unsafe_allow_html=True,
)
st.info("Not supported: direction arrows, most warning signs, or speed values outside the listed classes (for example, 35 mph). The model may still assign an incorrect label to them.")

st.markdown(
    """
    <div class="section-kicker">02 / Give it a try</div>
    <div class="section-title">Analyze an image</div>
    <p class="section-copy">JPG, PNG or WebP · clear daylight photos work best as a starting point</p>
    """,
    unsafe_allow_html=True,
)
left, right = st.columns([1.6, 1], gap="large")
with left:
    upload = st.file_uploader("Choose a road image", type=["jpg", "jpeg", "png", "webp"])
    analyze = st.button("Analyze image  →", type="primary", disabled=upload is None, use_container_width=True)
with right:
    st.markdown(
        """<div class="tip"><strong>For a useful test</strong><br>
        Keep the sign in focus, reasonably large and unobstructed. Avoid heavy blur or glare.
        <br><br>A missed detection does not mean there is no sign in the image.</div>""",
        unsafe_allow_html=True,
    )

if upload:
    image_bytes = upload.getvalue()
    image_key = (hashlib.sha256(image_bytes).hexdigest(), confidence)
    if analyze:
        suffix = Path(upload.name).suffix.lower() or ".jpg"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
            temp.write(image_bytes)
            image_path = temp.name
        try:
            with st.spinner("Looking for signs…"):
                frame, report = predict_image("models/best.pt", image_path, confidence)
            report = replace(report, source=Path(upload.name).name)
            ok, encoded = cv2.imencode(".jpg", frame)
            if not ok:
                raise ValueError("Could not encode the result image.")
            st.session_state["signsense_result"] = (image_key, encoded.tobytes(), report.to_dict())
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
            st.session_state.pop("signsense_result", None)
            st.error(f"Could not analyze this image: {error}")
        finally:
            Path(image_path).unlink(missing_ok=True)

    result = st.session_state.get("signsense_result")
    if result and result[0] == image_key:
        _, annotated, report_data = result
        st.markdown('<div class="section-kicker">03 / Results</div><div class="section-title">Detection results</div>', unsafe_allow_html=True)
        picture, details = st.columns([1.6, 1], gap="large")
        with picture:
            st.image(annotated, caption="Predictions shown as bounding boxes", use_container_width=True)
            st.download_button("Download annotated image", annotated, "signsense-result.jpg", "image/jpeg")
        with details:
            predictions = report_data["predictions"]
            st.metric("Signs detected", len(predictions))
            if predictions:
                for prediction in predictions:
                    st.markdown(f"**{prediction['label']}**  ·  {prediction['confidence']:.0%} confidence")
                st.caption("Confidence is a model score, not a guarantee that a label is correct.")
            else:
                st.info("No supported signs were detected above this threshold. Try a clearer image or adjust the threshold.")
            st.download_button("Download JSON report", json.dumps(report_data, indent=2), "signsense-report.json", "application/json")
elif "signsense_result" in st.session_state:
    st.session_state.pop("signsense_result")

st.divider()
st.caption("SignSense is an experimental image-review project. Do not rely on it for driving or safety decisions.")
