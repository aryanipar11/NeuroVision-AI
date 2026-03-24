import torch
import cv2
import os
import numpy as np
import torch.nn as nn
from sklearn.metrics import confusion_matrix, classification_report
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

# =====================
# LOAD VALIDATION DATA
# =====================

def load_data(folder):
    images = []
    labels = []

    for label, class_name in enumerate(["Normal", "Stroke"]):
        path = os.path.join(folder, class_name)

        for file in os.listdir(path):
            img = cv2.imread(os.path.join(path, file), 0)
            img = cv2.resize(img, (224, 224))
            img = img / 255.0

            img = torch.tensor(img, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

            images.append(img)
            labels.append(label)

    return images, labels

images, labels = load_data("classification/val")

# =====================
# PREDICTIONS
# =====================

preds = []

for img in images:
    with torch.no_grad():
        out = model(img)
        prob = torch.softmax(out, dim=1)
        pred = torch.argmax(prob, dim=1).item()

    preds.append(pred)

# =====================
# METRICS
# =====================

cm = confusion_matrix(labels, preds)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(labels, preds, target_names=["Normal", "Stroke"]))

# =====================
# FALSE NEGATIVES
# =====================

# FN = actual Stroke (1) but predicted Normal (0)
fn = 0
for true, pred in zip(labels, preds):
    if true == 1 and pred == 0:
        fn += 1

print(f"\nFalse Negatives (Missed Stroke Cases): {fn}")