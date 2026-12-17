import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.title("Vehicle Detection (YOLOv8)")

@st.cache_resource
def load_model():
    return YOLO("models/best.pt")

model = load_model()
conf = st.slider("Confidence threshold", 0.1, 0.9, 0.25)
file = st.file_uploader("Upload a road image", type=["jpg", "jpeg", "png"])

if file:
    image = Image.open(file).convert("RGB")
    result = model.predict(image, conf=conf)[0]
    st.image(result.plot()[..., ::-1])
    st.write(f"{len(result.boxes)} vehicles found")
    for box in result.boxes:
        st.write(f"{result.names[int(box.cls)]}: {float(box.conf):.2f}")