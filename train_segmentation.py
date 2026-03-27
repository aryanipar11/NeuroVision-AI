import torch
from torch.utils.data import DataLoader
from segmentation_dataset import SegmentationDataset
from unet_model import UNet
from loss import BCEDiceLoss
from tqdm import tqdm

# =====================
# DICE SCORE FUNCTION
# =====================

def dice_score(preds, targets):
    preds = torch.sigmoid(preds)

    # 🔥 CHANGE: lower threshold
    preds = (preds > 0.3).float()

    smooth = 1e-5

    intersection = (preds * targets).sum()
    union = preds.sum() + targets.sum()

    return (2 * intersection + smooth) / (union + smooth)

# =====================
# SETUP
# =====================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_dataset = SegmentationDataset("Segmentation/train")
val_dataset = SegmentationDataset("Segmentation/val")

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

model = UNet().to(device)
criterion = BCEDiceLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

EPOCHS = 20
best_val_loss = float("inf")

# =====================
# TRAIN LOOP
# =====================

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0

    loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

    for images, masks in loop:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, masks)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        loop.set_postfix(loss=loss.item())

    train_loss /= len(train_loader)

    # =====================
    # VALIDATION
    # =====================
    model.eval()
    val_loss = 0
    val_dice = 0

    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)

            val_loss += loss.item()
            val_dice += dice_score(outputs, masks).item()

    val_loss /= len(val_loader)
    val_dice /= len(val_loader)

    print(f"Epoch {epoch+1} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Dice: {val_dice:.4f}")

    # =====================
    # SAVE BEST MODEL
    # =====================
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "unet_model.pth")
        print("Best segmentation model saved!")