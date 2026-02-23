import streamlit as st
import numpy as np
import tensorflow as tf
import cv2
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# -----------------------------
# CONFIG
# -----------------------------
IMAGE_SIZE = (224, 224)
MODEL_PATH = "plastic_mobilenetv2_model.h5"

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
# STREAMLIT UI
# -----------------------------
st.set_page_config(page_title="Plastic Type Detection", layout="centered")

st.markdown(
    "<h1 style='text-align: center;'>♻️ Plastic Type Detection System</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align: center;'>Upload an image or use webcam for real-time detection</p>",
    unsafe_allow_html=True
)

mode = st.radio(
    "Select Input Mode",
    ["Upload Image", "Use Webcam"]
)

# =========================================================
# IMAGE UPLOAD MODE
# =========================================================
if mode == "Upload Image":
    uploaded_file = st.file_uploader(
        "Upload Plastic Image",
        type=["jpg", "jpeg", "png"]
    )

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

            st.bar_chart(
                {CLASS_NAMES[i]: float(prediction[0][i]) for i in range(len(CLASS_NAMES))}
            )

# =========================================================
# WEBCAM MODE
# =========================================================
else:
    st.warning("📷 Webcam will start when you click 'Start Webcam'")

    start = st.button("▶️ Start Webcam")
    stop = st.button("⏹️ Stop Webcam")

    FRAME_WINDOW = st.image([])
    cap = None

    if start:
        cap = cv2.VideoCapture(0)

        while cap.isOpened():
            if stop:
                break

            ret, frame = cap.read()
            if not ret:
                st.error("Failed to access webcam")
                break

            # Convert BGR → RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Resize for model
            img_resized = cv2.resize(frame_rgb, IMAGE_SIZE)
            img_array = img_resized / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            # Predict
            prediction = model.predict(img_array, verbose=0)
            idx = np.argmax(prediction)
            confidence = prediction[0][idx] * 100
            label = f"{CLASS_NAMES[idx]} ({confidence:.1f}%)"

            # Display label on frame
            cv2.putText(
                frame_rgb,
                label,
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            FRAME_WINDOW.image(frame_rgb)

        cap.release()
        cv2.destroyAllWindows()
