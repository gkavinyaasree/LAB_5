# BSD3513 Lab 5 - Image Classification with ResNet-18 (CPU)

Streamlit app that classifies an uploaded image using a pre-trained ResNet-18 (PyTorch/Torchvision), running on CPU only.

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
https://sd24049lab5imageclassification.streamlit.app/

