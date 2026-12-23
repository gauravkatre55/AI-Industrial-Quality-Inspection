
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# Page Configuration
st.set_page_config(
    page_title="Industrial Quality Inspection",
    page_icon="🏭",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.title {
    font-size: 32px;
    font-weight: bold;
    color: #1f3c88;
}
.subtitle {
    color: #64748b;
    font-size: 16px;
}
.result-box {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    font-size: 22px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# Load Trained Model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "industrial_quality_model.keras"
    )

model = load_model()

# Prediction Threshold
THRESHOLD = 0.4

# Header
st.markdown(
    '<p class="title">🏭 AI-Powered Industrial Quality Inspection</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">Deep Learning Based Automated Product Defect Detection System</p>',
    unsafe_allow_html=True
)

st.divider()

# Sidebar
st.sidebar.title("About Project")
st.sidebar.write(
    "This application uses a Convolutional Neural Network (CNN) "
    "to classify industrial product images as Normal or Defective."
)

st.sidebar.info("Model: CNN")
st.sidebar.info("Image Size: 128 × 128")
st.sidebar.info("Threshold: 0.4")

# Image Upload
st.subheader("Upload Product Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    # Display Image
    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Uploaded Product Image",
            use_container_width=True
        )

    # Preprocessing
    img = np.array(image)

    img = cv2.resize(img, (128, 128))

    img = img.astype("float32") / 255.0

    img = np.expand_dims(img, axis=0)

    # Prediction
    with st.spinner("Analyzing product image..."):

        prediction = model.predict(img, verbose=0)[0][0]

    anomaly_probability = float(prediction)

    normal_probability = 1 - anomaly_probability

    with col2:

        st.subheader("Inspection Result")

        if anomaly_probability > THRESHOLD:

            st.error("⚠️ Defective Product")

            st.metric(
                "Anomaly Probability",
                f"{anomaly_probability * 100:.2f}%"
            )

        else:

            st.success("✅ Normal Product")

            st.metric(
                "Normal Probability",
                f"{normal_probability * 100:.2f}%"
            )

        st.write("### Prediction Probabilities")

        st.progress(anomaly_probability)

        st.write(
            f"Anomaly: {anomaly_probability * 100:.2f}%"
        )

        st.write(
            f"Normal: {normal_probability * 100:.2f}%"
        )

        st.caption(
            "Predictions are based on the selected threshold of 0.4."
        )

else:

    st.info("Please upload a product image to start inspection.")

# Footer
st.divider()

st.markdown(
    "<center>Developed using Python, TensorFlow, CNN and Streamlit</center>",
    unsafe_allow_html=True
)
