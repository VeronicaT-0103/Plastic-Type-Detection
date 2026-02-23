import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# -----------------------------
# CONFIG
# -----------------------------
IMAGE_SIZE = (224, 224)
MODEL_PATH = "plastic_mobilenetv2_model.h5"

# IMPORTANT: same order as training
CLASS_NAMES = [
    "HPDE_PET",
    "LDPE",
    "PP",
    "pvc pipe",
    "under water"
]

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# -----------------------------
# UI
# -----------------------------
st.set_page_config(page_title="Plastic Type Detection", layout="centered")

st.markdown(
    "<h1 style='text-align: center;'>♻️ Plastic Type Detection System</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align: center;'>Upload a plastic image to identify its type</p>",
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload Plastic Image",
    type=["jpg", "jpeg", "png"]
)

# -----------------------------
# PREDICTION
# -----------------------------
if uploaded_file is not None:
    img = load_img(uploaded_file, target_size=IMAGE_SIZE)
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    st.image(img, caption="Uploaded Image", use_column_width=True)

    if st.button("🔍 Predict Plastic Type"):
        prediction = model.predict(img_array)
        idx = np.argmax(prediction)
        confidence = prediction[0][idx] * 100

        st.success(f"♻️ Plastic Type: **{CLASS_NAMES[idx]}**")
        st.info(f"📊 Confidence: **{confidence:.2f}%**")

        st.subheader("Prediction Confidence")
        st.bar_chart(
            {CLASS_NAMES[i]: float(prediction[0][i]) for i in range(len(CLASS_NAMES))}
        )

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.markdown(
    "<p style='text-align: center;'>Plastic Type Detection using MobileNetV2 & Streamlit</p>",
    unsafe_allow_html=True
)
