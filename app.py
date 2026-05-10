import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from PIL import Image

# Load model
model = load_model("model/mask_detector.keras")

st.title("😷 Face Mask Detection App")

# Upload image
file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if file is not None:
    image = Image.open(file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Convert image
    img = np.array(image)
    img = cv2.resize(img, (128, 128))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Predict
    pred = model.predict(img)

    if pred[0][0] > pred[0][1]:
        st.success("Mask 😷")
    else:
        st.error("No Mask ❌")