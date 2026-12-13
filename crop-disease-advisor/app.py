import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(page_title="Crop Leaf Disease Advisor", page_icon="🌿", layout="centered")

@st.cache_resource
def load_assets():
    # Load model with compile=False since we only need inference
    model = tf.keras.models.load_model("custom_leaf_cnn.keras", compile=False)
    with open("class_names.json", "r", encoding="utf-8") as f:
        class_names = json.load(f)
    with open("treatments.json", "r", encoding="utf-8") as f:
        treatments = json.load(f)
    return model, class_names, treatments

model, class_names, treatments = load_assets()

st.title("🌿 Crop Leaf Disease & Treatment Advisor")
st.write("Upload a clear photo of a Pepper, Potato, or Tomato leaf to detect diseases and get treatment steps.")

uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf", width="stretch")

    # Preprocess to match custom CNN input size (128x128)
    img_resized = ImageOps.fit(image, (128, 128), Image.Resampling.LANCZOS)
    img_array = np.array(img_resized, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)

    with st.spinner("Analyzing leaf..."):
        preds = model.predict(img_batch, verbose=0)[0]
        pred_idx = int(np.argmax(preds))
        pred_class = class_names[pred_idx]
        confidence = float(preds[pred_idx]) * 100

    st.divider()
    if confidence < 60.0:
        st.warning(f"Low confidence ({confidence:.1f}%). Please upload a clearer, closer photo of a single leaf.")
    else:
        st.success(f"**Prediction:** {pred_class.replace('_', ' ')}")
        st.progress(int(confidence), text=f"Confidence: {confidence:.2f}%")

        info = treatments.get(pred_class)
        if info:
            st.subheader("Diagnosis & Treatment")
            st.markdown(f"**Symptoms:** {info['symptoms']}")
            st.markdown(f"**Organic Remedy:** {info['organic']}")
            st.markdown(f"**Chemical Option:** {info['chemical']}")
            st.markdown(f"**Prevention:** {info['prevention']}")
        else:
            st.info("No treatment entry found for this class in `treatments.json`.")
