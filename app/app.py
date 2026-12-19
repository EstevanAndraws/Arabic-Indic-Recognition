"""Streamlit app: upload a photo (or use the camera) of a handwritten Arabic-Indic number.
Run:  streamlit run app/app.py"""
import os, sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from models import MODEL_TITLES
from pipeline import Recognizer
from preprocess import SegParams

st.set_page_config(page_title="Arabic-Indic Number Recognition", page_icon="🔢", layout="wide")
st.title("🔢 Arabic-Indic Handwritten Number Recognition  ٠١٢٣٤٥٦٧٨٩")

default_w = os.environ.get("WEIGHTS_DIR", str(ROOT / "weights"))
weights_dir = st.sidebar.text_input("Weights folder", default_w)


@st.cache_resource
def get_rec(path):
    return Recognizer(path)


try:
    rec = get_rec(weights_dir)
except Exception as e:
    st.error(f"Could not load models: {e}")
    st.stop()

model = st.sidebar.selectbox("Model", rec.choices, format_func=lambda k: MODEL_TITLES[k],
                             index=len(rec.choices) - 1)
_d = SegParams()      # defaults come from src/preprocess.py (same as the notebook)
with st.sidebar.expander("Segmentation settings"):
    noise_k = st.slider("Sensitivity (lower = detects fainter pen)", 3.0, 12.0, float(_d.noise_k), 0.5)
    min_area = st.slider("Min blob area (×1e-5 of image)", 1, 500, max(1, int(round(_d.min_area_frac * 1e5))))
    min_h = st.slider("Min digit height (% of median)", 3, 60, int(round(_d.min_h_ratio * 100)))
    merge = st.slider("Merge overlap (%)", 20, 90, int(round(_d.merge_overlap * 100)))
    line_tol = st.slider("Line grouping tolerance (× digit height)", 0.2, 2.0, float(_d.line_tol), 0.05)
params = SegParams(noise_k=noise_k, min_area_frac=min_area * 1e-5, min_h_ratio=min_h / 100,
                   merge_overlap=merge / 100, line_tol=line_tol)

tab_up, tab_cam = st.tabs(["📁 Upload image", "📷 Camera"])
img = None
with tab_up:
    f = st.file_uploader("Image of a handwritten number", type=["png", "jpg", "jpeg", "bmp", "webp"])
    if f is not None:
        img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
with tab_cam:
    c = st.camera_input("Take a picture of the number")
    if c is not None:
        img = cv2.imdecode(np.frombuffer(c.getvalue(), np.uint8), cv2.IMREAD_COLOR)

if img is not None:
    res = rec.recognize(img, model, params)
    if not res.digits:
        st.warning("No digits found. Use a clear photo (dark ink, plain paper) or lower the min-area slider.")
    else:
        for la, l in zip(res.lines_ar, res.lines):
            st.markdown(f"<h1 style='text-align:center;font-size:72px;margin:0'>{la}</h1>"
                        f"<p style='text-align:center;font-size:22px;color:gray'>{l}</p>",
                        unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    c1.image(cv2.cvtColor(res.seg.base_bgr, cv2.COLOR_BGR2RGB), caption="Input", use_container_width=True)
    c2.image(res.seg.mask, caption="Processed (binary) image", use_container_width=True)
    c3.image(cv2.cvtColor(res.overlay, cv2.COLOR_BGR2RGB), caption="Detected digits (lines top→bottom, each left→right)",
             use_container_width=True)
    if res.digits:
        st.subheader("Digit crops (what the network sees, 28×28)")
        cols = st.columns(min(10, len(res.digits)))
        for i, d in enumerate(res.digits):
            col = cols[i % len(cols)]
            col.image((res.seg.digits[i] * 255).astype(np.uint8), width=90,
                      caption=f"{'٠١٢٣٤٥٦٧٨٩'[d]}  {res.confidences[i] * 100:.0f}%")
            if res.confidences[i] < 0.8:
                col.caption("⚠ low confidence")
