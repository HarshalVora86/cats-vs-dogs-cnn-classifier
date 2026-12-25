from pathlib import Path

import numpy as np
import streamlit as st
import tf_keras
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "keras_model.h5"
LABELS_PATH = BASE_DIR / "model" / "labels.txt"

st.set_page_config(page_title="Cats vs Dogs Classifier", page_icon="🐾")


@st.cache_resource
def load_model_and_labels():
    model = tf_keras.models.load_model(MODEL_PATH, compile=False)
    # Each line looks like "0 Dog"; keep only the name
    lines = LABELS_PATH.read_text(encoding="utf-8").splitlines()
    labels = [line.split(maxsplit=1)[1] for line in lines if line.strip()]
    return model, labels


def preprocess(image):
    # Same steps Teachable Machine uses: centre-crop to 224x224, scale to [-1, 1]
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32) / 127.5 - 1
    return array[np.newaxis, ...]


st.title("🐾 Cats vs Dogs Classifier")
st.write("Upload a photo of a cat or a dog and the model will tell you which it is.")

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded:
    model, labels = load_model_and_labels()
    image = Image.open(uploaded)
    scores = model.predict(preprocess(image), verbose=0)[0]
    best = int(np.argmax(scores))

    st.image(ImageOps.exif_transpose(image), width="stretch")
    st.success(f"Prediction: **{labels[best]}** ({scores[best]:.1%} confidence)")

    for label, score in zip(labels, scores):
        st.progress(float(score), text=f"{label}: {score:.1%}")
