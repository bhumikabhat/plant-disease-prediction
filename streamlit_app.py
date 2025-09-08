import io
import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

from scripts.config import ARTIFACTS_DIR, MODEL_PATH, LABELS_JSON, NORMALIZATION_JSON, IMG_SIZE, COLOR_MODE
from scripts.utils_images import normalize_image

sys.path.append(str(Path(__file__).parent))

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿", layout="centered")

@st.cache_resource
def load_artifacts():
    model = keras.models.load_model(str(MODEL_PATH))
    with open(LABELS_JSON, "r") as f:
        labels_data = json.load(f)
        if isinstance(labels_data, dict):
            class_names = labels_data["class_names"]
        else:
            class_names = labels_data  # Assume it's a list
    with open(NORMALIZATION_JSON, "r") as f:
        norm = json.load(f)
    return model, class_names, norm

def preprocess_pil(pil_img: Image.Image, img_size, color_mode, norm):
    if color_mode == "grayscale":
        pil_img = pil_img.convert("L")
    else:
        pil_img = pil_img.convert("RGB")
    pil_img = pil_img.resize((img_size[1], img_size[0]))
    arr = np.array(pil_img).astype(np.float32) / 255.0
    if color_mode == "grayscale":
        arr = np.expand_dims(arr, axis=-1)
    arr = normalize_image(arr, norm["mean"], norm["std"])
    return arr

def main():
    st.title("🌿 Plant Disease Detection")
    st.write("Upload a leaf image to predict the disease class. Model trained on a PlantVillage subset.")

    model_exists = MODEL_PATH.exists() and Path(LABELS_JSON).exists() and Path(NORMALIZATION_JSON).exists()
    if not model_exists:
        st.warning("Model artifacts not found. Please run data prep and training first to generate artifacts.")
        st.stop()

    model, class_names, norm = load_artifacts()

    uploaded = st.file_uploader("Upload a leaf image (jpg, png)", type=["jpg","jpeg","png"])
    if uploaded:
        bytes_data = uploaded.read()
        pil_img = Image.open(io.BytesIO(bytes_data))
        st.image(pil_img, caption="Uploaded image", use_column_width=True)

        arr = preprocess_pil(pil_img, IMG_SIZE, COLOR_MODE, norm)
        x = np.expand_dims(arr, axis=0)

        with st.spinner("Predicting..."):
            probs = model.predict(x, verbose=0)[0]
        idx = int(np.argmax(probs))
        st.success(f"Prediction: {class_names[idx]} ({probs[idx]*100:.2f}%)")

        # Show top-3
        st.subheader("Top-3 probabilities")
        top3 = np.argsort(probs)[-3:][::-1]
        for i in top3:
            st.write(f"- {class_names[i]}: {probs[i]*100:.2f}%")

if __name__ == "__main__":
    main()
