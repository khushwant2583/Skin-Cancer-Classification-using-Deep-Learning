import streamlit as st
import torch
from PIL import Image
from torchvision import transforms


@st.cache_resource
def load_model():
    return torch.load("model.pt", map_location="cpu", weights_only=False)


saved = load_model()
model = saved["model"].float().eval()
classes = saved["classes"]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

st.title("Skin Cancer Classification")
st.warning("Student demo only, not a medical diagnosis. See a dermatologist about any skin concern.")

st.header("Model results")
st.image("results.png")

st.header("Try it")
st.caption(f"Model used: {saved['name']}. Use sample dataset images, not personal photos.")
file = st.file_uploader("Upload a skin image", type=["jpg", "jpeg", "png"])

if file:
    image = Image.open(file).convert("RGB")
    st.image(image, width=300)
    with torch.no_grad():
        probs = model(transform(image).unsqueeze(0)).softmax(1)[0]
    for p, i in zip(*probs.topk(3)):
        st.write(f"{classes[i]}: {p.item():.1%}")
        st.progress(p.item())
