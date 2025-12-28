import streamlit as st
import os
from detector import detect_logos
from PIL import Image

st.set_page_config(page_title="Brand Logo Detection")

st.title("Automatic Brand Logo Detection")

uploaded = st.file_uploader("Upload an image", type=["jpg","png","jpeg"])

if uploaded:
    os.makedirs("outputs/temp", exist_ok=True)
    path = os.path.join("outputs/temp", uploaded.name)
    with open(path, "wb") as f:
        f.write(uploaded.read())

    st.image(Image.open(path), caption="Uploaded Image", use_container_width=True)

    if st.button("Detect Logos"):
        detections, out, err = detect_logos(path)
        if err:
            st.error(err)
        else:
            st.image(out, caption="Detected Image", use_container_width=True)
            for d in detections:
                st.write(f"{d['label']} : {d['confidence']}")
