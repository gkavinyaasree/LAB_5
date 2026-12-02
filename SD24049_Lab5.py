# -----------------------------
# 2. Import libraries
# -----------------------------
import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models
from PIL import Image
import pandas as pd

# -----------------------------
# 1. Page config
# -----------------------------
st.set_page_config(
    page_title="Image Classification with PyTorch & Streamlit",
    page_icon="",
    layout="centered"
)

st.title("Simple Image Classification Web App")
st.write("Using **PyTorch ResNet-18 (pretrained on ImageNet)** + Streamlit")

# -----------------------------
# 3. Configure CPU only
# -----------------------------
device = torch.device("cpu")

# -----------------------------
# Utility: Load labels
# -----------------------------
weights = models.ResNet18_Weights.DEFAULT

@st.cache_data
def load_imagenet_labels():
    """
    Get the ImageNet class names that come with the pretrained weights.
    """
    return weights.meta["categories"]

# -----------------------------
# 4. Utility: Load model
# -----------------------------
@st.cache_resource
def load_model():
    model = models.resnet18(weights=weights)
    model.to(device)
    model.eval()
    return model

labels = load_imagenet_labels()
model = load_model()

# -----------------------------
# 5. Define transforms
# -----------------------------
# Recommended preprocessing for the ResNet-18 pretrained weights
# (Resize 256 -> CenterCrop 224 -> ToTensor -> Normalize with ImageNet mean/std)
preprocess = weights.transforms()

# -----------------------------
# 6. File uploader
# -----------------------------
uploaded_file = st.file_uploader(
    "Upload an image (jpg/png)", 
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    # Display original image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

# -----------------------------
# 7. Tensor and inference
# -----------------------------
    # Preprocess
    input_tensor = preprocess(image)
    input_batch = input_tensor.unsqueeze(0).to(device)  # shape: [1, 3, 224, 224]

# -----------------------------
# 8. Softmax and top 5 predictions
# -----------------------------
    # Inference without gradient computation (CPU only)
    with torch.no_grad():
        outputs = model(input_batch)
        probabilities = F.softmax(outputs[0], dim=0)

    # Get top-5 predictions
    top5_prob, top5_catid = torch.topk(probabilities, 5)

    st.subheader("🔍 Top-5 Predictions")
    for i in range(top5_prob.size(0)):
        st.write(
            f"**{labels[top5_catid[i]]}** — "
            f"probability: {top5_prob[i].item():.4f}"
        )

    # Show as table
    st.write("### 📊 Predictions Table")

    df = pd.DataFrame({
        "Label": [labels[idx] for idx in top5_catid],
        "Probability": [float(p) for p in top5_prob]
    })
    st.dataframe(df, use_container_width=True)

# -----------------------------
# 9. Bar chart
# -----------------------------
    # Show as bar chart
    st.write("### 📈 Prediction Probabilities (Bar Chart)")
    st.bar_chart(df.set_index("Label"))

else:
    st.info("👆 Please upload an image to start.")
