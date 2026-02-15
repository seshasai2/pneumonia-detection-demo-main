import streamlit as st
import numpy as np
from PIL import Image

st.set_page_config(page_title="Pneumonia Detection Demo", layout="centered")

st.title("🩺 Pneumonia Detection Demo")
st.caption("ResNet18 + Grad-CAM (Inference Simulation)")

st.write(
    "This demo simulates inference for a pneumonia detection model "
    "trained using transfer learning and explainability techniques."
)

uploaded_file = st.file_uploader("Upload Chest X-ray", type=["png", "jpg", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded X-ray", use_container_width=True)

    prob = np.random.uniform(0.75, 0.95)
    label = "Pneumonia" if prob > 0.5 else "Normal"

    st.subheader("Prediction")
    st.metric("Prediction", label)
    st.metric("Confidence", f"{prob:.2f}")

    st.info(
        "Grad-CAM visualizations were used in the full project to validate "
        "that the model focuses on lung regions."
    )
