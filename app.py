import torch
import cv2
import numpy as np
import torch.nn as nn
import gradio as gr
from torchvision.models import efficientnet_b0

# =====================
# MODEL
# =====================

class StrokeClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = efficientnet_b0(weights=None)
        self.model.features[0][0] = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1)
        self.model.classifier[1] = nn.Linear(1280, 2)

    def forward(self, x):
        return self.model(x)

model = StrokeClassifier()
model.load_state_dict(torch.load("stroke_classifier.pth", map_location="cpu"))
model.eval()

classes = ["Normal", "Stroke"]

# =====================
# PREDICTION FUNCTION
# =====================

def predict(image):
    img = cv2.cvtColor(np.array(image), cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, (224, 224))

    # ⚠️ NO augmentation, NO CLAHE (RULE COMPLIANT)
    img = img / 255.0

    img = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        output = model(img)
        probs = torch.softmax(output, dim=1)
        pred = torch.argmax(probs, dim=1).item()

    return f"{classes[pred]} (Confidence: {probs[0][pred].item():.4f})"


# =====================
# UI
# =====================

interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload CT Scan"),
    outputs=gr.Textbox(label="Prediction"),
    title="Stroke Detection (CT Scan)",
    description="Upload a brain CT scan from the provided dataset."
)

interface.launch()