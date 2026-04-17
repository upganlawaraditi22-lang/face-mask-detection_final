# ============================================================
#  Face Mask Detection — Streamlit Web App
#  Deploy on Streamlit Cloud
# ============================================================

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Face Mask Detector",
    page_icon="😷",
    layout="centered"
)

# ── Load Model (cached so it loads only once) ────────────────
@st.cache_resource
def load_mask_model():
    return load_model("mask_detector.h5")

@st.cache_resource
def load_face_cascade():
    return cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

# ── Detection Function ───────────────────────────────────────
def detect_masks(image_bgr, model, face_cascade):
    gray  = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    results = []

    for (x, y, w, h) in faces:
        face = image_bgr[y:y+h, x:x+w]
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, (224, 224))
        face = img_to_array(face)
        face = preprocess_input(face)
        face = np.expand_dims(face, axis=0)

        pred      = model.predict(face, verbose=0)[0][0]
        mask      = pred > 0.5
        label     = "Mask ✅" if mask else "No Mask ❌"
        confidence = pred if mask else 1 - pred
        color     = (0, 200, 0) if mask else (0, 0, 220)

        # Draw on image
        cv2.rectangle(image_bgr, (x, y), (x+w, y+h), color, 2)
        label_text = f"{label}: {confidence*100:.1f}%"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(image_bgr, (x, y - th - 12), (x + tw + 8, y), color, -1)
        cv2.putText(image_bgr, label_text, (x + 4, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        results.append({"label": label, "confidence": f"{confidence*100:.1f}%"})

    return image_bgr, results, len(faces)

# ── UI ───────────────────────────────────────────────────────
st.title("😷 Face Mask Detector")
st.markdown("Upload a photo to detect whether people are wearing face masks.")
st.divider()

# Load model
try:
    model        = load_mask_model()
    face_cascade = load_face_cascade()
    st.success("Model loaded successfully!", icon="✅")
except Exception as e:
    st.error(f"Could not load model: {e}\n\nMake sure `mask_detector.h5` is in the repo.")
    st.stop()

# Upload
uploaded_file = st.file_uploader(
    "Upload an image (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # Convert to OpenCV format
    pil_image = Image.open(uploaded_file).convert("RGB")
    image_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    st.subheader("📷 Original Image")
    st.image(pil_image, use_column_width=True)

    with st.spinner("Detecting faces and masks..."):
        result_image, results, face_count = detect_masks(image_bgr, model, face_cascade)

    result_rgb = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)

    st.subheader("🔍 Detection Result")
    st.image(result_rgb, use_column_width=True)

    st.divider()

    if face_count == 0:
        st.warning("⚠️ No faces detected in the image. Try a clearer, front-facing photo.")
    else:
        st.subheader(f"📊 Summary — {face_count} face(s) detected")
        for i, r in enumerate(results):
            st.markdown(f"**Face {i+1}:** {r['label']} — Confidence: `{r['confidence']}`")

st.divider()
st.caption("Built with TensorFlow, OpenCV & Streamlit · MobileNetV2 Transfer Learning")
