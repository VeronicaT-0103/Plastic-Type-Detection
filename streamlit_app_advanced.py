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

PLASTIC_INFO = {
    "HPDE_PET": "Common plastic bottles. Widely recyclable.",
    "LDPE": "Plastic bags and films. Limited recyclability.",
    "PP": "Food containers and caps. Recyclable in some regions.",
    "pvc pipe": "Pipes and construction materials. Difficult to recycle.",
    "under water": "Plastic waste found in aquatic environments."
}

RECYCLING_TIPS = {
    "HPDE_PET": "Rinse and crush bottles before recycling.",
    "LDPE": "Collect separately and avoid contamination.",
    "PP": "Check local recycling guidelines.",
    "pvc pipe": "Dispose via specialized recycling centers.",
    "under water": "Requires cleaning before recycling."
}

CONF_THRESHOLD = 60  # %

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
    "<p style='text-align: center;'>Upload image or use webcam to identify plastic type</p>",
    unsafe_allow_html=True
)

mode = st.radio("Select Input Mode", ["Upload Image", "Use Webcam"])

# =========================================================
# IMAGE UPLOAD MODE
# =========================================================
if mode == "Upload Image":
    uploaded_file = st.file_uploader("Upload Plastic Image", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        img = load_img(uploaded_file, target_size=IMAGE_SIZE)
        img_array = img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        st.image(img, caption="Uploaded Image", use_column_width=True)

        if st.button("🔍 Predict Plastic Type"):
            prediction = model.predict(img_array)
            probs = prediction[0]

            top3_idx = probs.argsort()[-3:][::-1]

            top_class = CLASS_NAMES[top3_idx[0]]
            confidence = probs[top3_idx[0]] * 100

            # Main result
            st.success(f"♻️ Predicted Plastic Type: **{top_class}**")
            st.info(f"📊 Confidence: **{confidence:.2f}%**")

            if confidence < CONF_THRESHOLD:
                st.warning("⚠️ Low confidence prediction. Image may be unclear.")

            # Plastic info
            st.subheader("🧪 Plastic Information")
            st.write(PLASTIC_INFO[top_class])

            st.subheader("♻️ Recycling Advice")
            st.write(RECYCLING_TIPS[top_class])

            # Top-3 predictions
            st.subheader("🔍 Top 3 Predictions")
            for i in top3_idx:
                st.write(f"{CLASS_NAMES[i]} : {probs[i]*100:.2f}%")

            # Probability chart
            st.subheader("📈 Prediction Probabilities")
            st.bar_chart(
                {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}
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
                st.error("Webcam not accessible")
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(frame_rgb, IMAGE_SIZE)
            img_array = img_resized / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            prediction = model.predict(img_array, verbose=0)
            idx = np.argmax(prediction)
            confidence = prediction[0][idx] * 100

            label = f"{CLASS_NAMES[idx]} ({confidence:.1f}%)"
            color = (0, 255, 0) if confidence > CONF_THRESHOLD else (255, 0, 0)

            cv2.putText(
                frame_rgb,
                label,
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                color,
                2
            )

            FRAME_WINDOW.image(frame_rgb)

        cap.release()
        cv2.destroyAllWindows()
