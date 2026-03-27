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

dataset = SegmentationDataset("Segmentation/val")

# =====================
# LOOP THROUGH ALL IMAGES
# =====================

for i in range(len(dataset)):
    img, mask = dataset[i]

    img_input = img.unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(img_input)
        pred = torch.sigmoid(pred)
        pred = (pred > 0.3).float()

    img_np = img.squeeze().numpy()
    mask_np = mask.squeeze().numpy()
    pred_np = pred.cpu().squeeze().numpy()

    # =====================
    # DISPLAY
    # =====================

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.title(f"Image {i}")
    plt.imshow(img_np, cmap="gray")

    plt.subplot(1, 3, 2)
    plt.title("Ground Truth")
    plt.imshow(mask_np, cmap="gray")

    plt.subplot(1, 3, 3)
    plt.title("Prediction")
    plt.imshow(pred_np, cmap="gray")

    plt.tight_layout()
    plt.show()