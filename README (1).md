# BSD3513 Lab 5 - Image Classification with ResNet-18 (CPU)

Streamlit app that classifies an uploaded image using a pre-trained ResNet-18 (PyTorch/Torchvision), running on CPU only.

**Author:** Kavinyaa Sree A/P S.Ganesh (SD24049), Section 01G

## Features
- Upload JPG/PNG image
- ImageNet preprocessing (Resize 256, CenterCrop 224, Normalize)
- Inference with `torch.no_grad()` and softmax
- Top-5 predictions table + probability bar chart
- Model complexity info (parameters, GFLOPs)

## Run locally
```bash
pip install -r requirements.txt
streamlit run SD24049_Lab5.py
```

## Live app
<PASTE YOUR STREAMLIT URL HERE>

## Screenshots
Add screenshots of the app here.
