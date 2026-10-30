import base64
import os

import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="OncoScan AI", page_icon="🧠", layout="wide")
st.title("OncoScan AI")
st.warning("Research use only. Not a medical diagnosis.")

scan = st.selectbox("Scan type", ["brain", "breast"])
f = st.file_uploader("Upload scan", type=["png", "jpg", "jpeg"])

if f and st.button("Analyze"):
    with st.spinner("Analyzing..."):
        resp = requests.post(f"{API}/predict/{scan}",
                             files={"file": (f.name, f.getvalue(), f.type)}, timeout=60)
    if resp.status_code != 200:
        st.error(resp.json().get("detail", "Request failed"))
    else:
        r = resp.json()
        c1, c2 = st.columns(2)
        c1.image(f, caption="Original", use_container_width=True)
        c2.image(base64.b64decode(r["gradcam_png_b64"]),
                 caption="Grad-CAM (regions driving the prediction)", use_container_width=True)
        st.metric(r["prediction"], f"{r['confidence']:.1%}")
        if r["needs_review"]:
            st.warning("Low confidence: needs clinician review.")
        st.bar_chart(r["probabilities"])
