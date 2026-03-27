import torch
import cv2
import numpy as np
import torch.nn as nn
import gradio as gr
from torchvision.models import efficientnet_b0
from unet_model import UNet

# =====================
# CLASSIFICATION MODEL
# =====================

class StrokeClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = efficientnet_b0(weights=None)
        self.model.features[0][0] = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1)
        self.model.classifier[1] = nn.Linear(1280, 2)

    def forward(self, x):
        return self.model(x)

clf_model = StrokeClassifier()
clf_model.load_state_dict(torch.load("stroke_classifier.pth", map_location="cpu"))
clf_model.eval()

# =====================
# SEGMENTATION MODEL
# =====================

seg_model = UNet()
seg_model.load_state_dict(torch.load("unet_model.pth", map_location="cpu"))
seg_model.eval()

classes = ["Normal", "Stroke"]

# =====================
# PREDICTION FUNCTION
# =====================

def predict(image):
    img = cv2.cvtColor(np.array(image), cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (224, 224))

    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    img = clahe.apply(img)

    img_norm = img / 255.0
    img_tensor = torch.tensor(img_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    # =====================
    # CLASSIFICATION
    # =====================
    with torch.no_grad():
        out = clf_model(img_tensor)
        probs = torch.softmax(out, dim=1)
        stroke_prob = probs[0][1].item()

    # =====================
    # IF NORMAL → STOP
    # =====================
    if stroke_prob < 0.5:
        return f"Normal (Confidence: {probs[0][0].item():.4f})", None

    # =====================
    # SEGMENTATION
    # =====================
    with torch.no_grad():
        seg_out = seg_model(img_tensor)
        seg_out = torch.sigmoid(seg_out)
        seg_mask = (seg_out > 0.3).float().squeeze().numpy()

    # overlay mask
    heatmap = (seg_mask * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    overlay = cv2.addWeighted(img_color, 0.7, heatmap, 0.3, 0)

    return f"Stroke (Confidence: {stroke_prob:.4f})", overlay

# =====================
# UI
# =====================

interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Image(label="Segmentation Output")
    ],
    title="AI Stroke Detection + Localization",
    description="Upload CT scan → Detect stroke → Highlight hemorrhage"
)

interface.launch()