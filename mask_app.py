import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

st.write("THIS IS MY MASK APP✅")

model = load_model("model/mask_detector.keras")

st.title("😷 Face Mask Detection")

file = st.file_uploader("Upload Image", type=["jpg", "png"])

if file is not None:
    image = Image.open(file)
    st.image(image)

    img = image.resize((128, 128))
    img = np.array(img)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)

    if pred[0][0] > pred[0][1]:
        st.success("Mask 😷")
    else:
        st.error("No Mask ❌")