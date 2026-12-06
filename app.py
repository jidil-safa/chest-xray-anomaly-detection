"""Streamlit demo: upload a chest X-ray and get a NORMAL / ANOMALY decision.

Run locally:   streamlit run app.py
Custom model:  MODEL_PATH=/path/to/model.keras streamlit run app.py
"""
import json
import os
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

HERE = Path(__file__).parent
MODEL_PATH = os.environ.get("MODEL_PATH", str(HERE / "models" / "chest_xray_autoencoder_v3.keras"))
CONFIG_PATH = HERE / "models" / "model_config.json"

IMG_SIZE = 128
THRESHOLD = 0.0042410344  # fallback if the config file is missing
if CONFIG_PATH.exists():
    THRESHOLD = json.loads(CONFIG_PATH.read_text()).get("threshold", THRESHOLD)


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


st.title("Chest X-Ray Anomaly Detector")
st.write("Upload a chest X-ray image to check if it looks normal or shows signs of anomaly.")
st.caption("Educational prototype - not a medical device and not for diagnosis.")

if not Path(MODEL_PATH).exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

model = load_model()
uploaded = st.file_uploader("Upload X-ray", type=["jpg", "png", "jpeg"])

if uploaded:
    img = Image.open(uploaded).convert("L").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img) / 255.0
    arr_input = arr.reshape(1, IMG_SIZE, IMG_SIZE, 1)

    recon = model.predict(arr_input, verbose=0)
    error = float(np.mean((arr_input - recon) ** 2))

    st.image(img, caption="Uploaded X-ray", width=300)
    st.write(f"Reconstruction error: {error:.6f}")

    # NOTE: the rule is inverted - pneumonia images reconstruct with LOWER error.
    if error < THRESHOLD:
        st.error("Flagged as ANOMALY (pneumonia-like pattern) - recommend radiologist review")
    else:
        st.success("Looks NORMAL")
