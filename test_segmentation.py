import torch
import matplotlib.pyplot as plt
from segmentation_dataset import SegmentationDataset
from unet_model import UNet

# =====================
# SETUP
# =====================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = UNet().to(device)
model.load_state_dict(torch.load("unet_model.pth", map_location=device))
model.eval()

# =====================
# LOAD DATA
# =====================s

dataset = SegmentationDataset("Segmentation/val")

# pick any sample (change index if needed)
img, mask = dataset[13]

img_input = img.unsqueeze(0).to(device)

# =====================
# PREDICTION
# =====================

with torch.no_grad():
    pred = model(img_input)
    pred = torch.sigmoid(pred)
    pred = (pred > 0.3).float()   # same threshold used in training

# convert to numpy
img = img.squeeze().numpy()
mask = mask.squeeze().numpy()
pred = pred.cpu().squeeze().numpy()

# =====================
# VISUALIZATION
# =====================

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.title("Image")
plt.imshow(img, cmap="gray")

plt.subplot(1, 3, 2)
plt.title("Ground Truth")
plt.imshow(mask, cmap="gray")

plt.subplot(1, 3, 3)
plt.title("Prediction")
plt.imshow(pred, cmap="gray")

plt.tight_layout()
plt.show()