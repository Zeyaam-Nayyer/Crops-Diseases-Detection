import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

IMG_SIZE = 224
LOW_CONFIDENCE = 0.60

INFO = {
    "Bacterial_spot": "Bacterial disease causing small dark spots on leaves and fruit.",
    "Early_blight": "Fungal disease with dark spots that have ring-like patterns, usually on older leaves first.",
    "Late_blight": "Fast-spreading disease with dark, water-soaked patches on leaves; spreads quickly in cool, wet weather.",
    "Leaf_Mold": "Fungal disease with yellow patches on the upper leaf surface and mold on the underside.",
    "Septoria_leaf_spot": "Fungal disease with many small circular spots that have dark borders.",
    "Spider_mites": "Tiny pests that cause speckling and yellowing of leaves.",
    "Target_Spot": "Fungal disease with brown spots that have concentric rings.",
    "YellowLeaf__Curl_Virus": "Virus spread by whiteflies, causing curled, yellowed leaves and stunted growth.",
    "mosaic_virus": "Virus causing mottled light and dark green patterns on leaves.",
    "healthy": "The leaf looks healthy.",
}


def pretty(name):
    return name.replace("___", " - ").replace("__", " - ").replace("_", " ")


def describe(name):
    for key, text in INFO.items():
        if key.lower() in name.lower():
            return text
    return ""


@st.cache_resource
def load():
    model = tf.keras.models.load_model("mobilenetv2_crop.keras")
    with open("class_names.json") as f:
        names = json.load(f)
    return model, names


st.set_page_config(page_title="Crop Disease Detector", page_icon="\U0001F33F")
st.title("Crop Disease Detector")
st.caption("Tomato, Potato and Pepper leaves. This tool gives a first diagnosis only, "
           "please consult an agriculture expert before treatment.")

model, class_names = load()
file = st.file_uploader("Upload a clear photo of a single leaf", type=["jpg", "jpeg", "png"])

if file is not None:
    image = Image.open(file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    arr = np.array(image.resize((IMG_SIZE, IMG_SIZE)), dtype="float32")
    probs = model.predict(np.expand_dims(arr, 0), verbose=0)[0]
    top3 = probs.argsort()[::-1][:3]
    best = top3[0]

    st.subheader(pretty(class_names[best]))
    st.metric("Confidence", f"{probs[best] * 100:.1f}%")
    text = describe(class_names[best])
    if text:
        st.write(text)
    if probs[best] < LOW_CONFIDENCE:
        st.warning("Low confidence. Try a clearer, closer photo or consult an expert.")
    else:
        st.info("For treatment advice, please consult an agriculture expert.")

    st.write("Top 3 predictions")
    for i in top3:
        st.progress(float(probs[i]), text=f"{pretty(class_names[i])}: {probs[i] * 100:.1f}%")
