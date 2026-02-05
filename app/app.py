import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
from gradcam import make_gradcam_heatmap

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="Malaria Parasite Detection",
    page_icon="🦠",
    layout="centered"
)

# ------------------ CUSTOM CSS ------------------
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}
.title {
    text-align: center;
    font-size: 36px;
    font-weight: bold;
    color: #4dd0e1;
}
.subtitle {
    text-align: center;
    font-size: 17px;
    color: #e0f7fa;
    margin-bottom: 20px;
}
.result-positive {
    background: linear-gradient(135deg, #ff416c, #ff4b2b);
    padding: 12px;
    border-radius: 10px;
    color: white;
    text-align: center;
    font-size: 20px;
}
.result-negative {
    background: linear-gradient(135deg, #00b09b, #96c93d);
    padding: 12px;
    border-radius: 10px;
    color: white;
    text-align: center;
    font-size: 20px;
}
.footer {
    text-align: center;
    margin-top: 30px;
    color: #b2ebf2;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

# ------------------ TITLE ------------------
st.markdown('<div class="title">🦠 Malaria Parasite Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload a blood cell image to detect malaria infection</div>', unsafe_allow_html=True)

# ------------------ LOAD MODEL ------------------
model = tf.keras.models.load_model("models/malaria_model.h5")
IMG_SIZE = 64

# ------------------ FILE UPLOAD ------------------
uploaded_file = st.file_uploader("📤 Upload Blood Cell Image", type=["jpg", "jpeg", "png"])

# ------------------ PREDICTION ------------------
if uploaded_file:

    img = Image.open(uploaded_file).convert("RGB")

    # Display uploaded image
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original Image")
        st.image(img, width=320)

    # Preprocess image
    img_resized = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        confidence = float(prediction)
        st.markdown(
            f'<div class="result-positive">🦠 MALARIA DETECTED<br>Confidence: {confidence:.2f}</div>',
            unsafe_allow_html=True
        )
    else:
        confidence = float(1 - prediction)
        st.markdown(
            f'<div class="result-negative">✅ HEALTHY CELL<br>Confidence: {confidence:.2f}</div>',
            unsafe_allow_html=True
        )

    st.progress(confidence)

    # ------------------ GRAD-CAM ------------------
    heatmap = make_gradcam_heatmap(
        img_array,
        model,
        last_conv_layer_name="conv2d_1"
    )

    heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    original = np.uint8(img_array[0] * 255)
    superimposed = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

    with col2:
        st.subheader("Model Attention (Grad-CAM)")
        st.image(superimposed, width=320)

# ------------------ FOOTER ------------------
st.markdown(
    '<div class="footer">Built using CNN • TensorFlow • Streamlit</div>',
    unsafe_allow_html=True
)