import torch
import cv2
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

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


# =====================
# LOAD MODEL
# =====================

model = StrokeClassifier()
model.load_state_dict(torch.load("stroke_classifier.pth", map_location="cpu"))
model.eval()

# =====================
# LOAD IMAGE
# =====================

# CHANGE THIS PATH TO ANY IMAGE YOU WANT TO TEST
IMAGE_PATH = "classification/train/Stroke/93 (4).jpg"

img = cv2.imread(IMAGE_PATH, 0)
img = cv2.resize(img, (224, 224))
img = img / 255.0

img = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

# =====================
# PREDICTION
# =====================

with torch.no_grad():
    output = model(img)
    probs = torch.softmax(output, dim=1)
    pred = torch.argmax(probs, dim=1).item()

classes = ["Normal", "Stroke"]

print("Prediction:", classes[pred])
print("Confidence:", probs[0][pred].item())