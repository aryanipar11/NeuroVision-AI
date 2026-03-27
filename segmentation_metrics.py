import os
from PIL import Image
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from unet_model import UNet

# =====================
# DEVICE
# =====================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =====================
# DATASET
# =====================

class SegmentationDataset(Dataset):
    def __init__(self, root_dir):
        self.images = []
        self.masks = []

        image_root = os.path.join(root_dir, "images")
        mask_root = os.path.join(root_dir, "masks")

        for case in sorted(os.listdir(image_root)):
            img_folder = os.path.join(root_dir, "images", case)
            mask_folder = os.path.join(root_dir, "masks", case)

            if not os.path.isdir(img_folder):
                continue

            for file in sorted(os.listdir(img_folder)):
                img_path = os.path.join(img_folder, file)
                mask_path = os.path.join(mask_folder, file)

                if os.path.exists(mask_path):
                    self.images.append(img_path)
                    self.masks.append(mask_path)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert("L").resize((224, 224))
        img = np.array(img, dtype=np.float32) / 255.0

        mask = Image.open(self.masks[idx]).convert("L").resize((224, 224))
        mask = np.array(mask, dtype=np.float32)
        mask = (mask > 127).astype(np.float32)

        img = torch.tensor(img, dtype=torch.float32).unsqueeze(0)
        mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

        return img, mask

# =====================
# LOAD MODEL
# =====================

model = UNet()
model.load_state_dict(torch.load("unet_model.pth", map_location=device))
model.to(device)
model.eval()

# =====================
# DATA LOADER
# =====================

val_dataset = SegmentationDataset("Segmentation/val")
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

# =====================
# METRICS
# =====================

def _confusion_terms(pred_bin, target_bin):
    tp = np.logical_and(pred_bin == 1, target_bin == 1).sum()
    tn = np.logical_and(pred_bin == 0, target_bin == 0).sum()
    fp = np.logical_and(pred_bin == 1, target_bin == 0).sum()
    fn = np.logical_and(pred_bin == 0, target_bin == 1).sum()
    return tp, tn, fp, fn


def _safe_div(numerator, denominator, eps=1e-8):
    return (numerator + eps) / (denominator + eps)


def dice_score(tp, fp, fn):
    return _safe_div(2 * tp, (2 * tp + fp + fn))


def iou_score(tp, fp, fn):
    return _safe_div(tp, (tp + fp + fn))

# =====================
# EVALUATION
# =====================

if len(val_dataset) == 0:
    raise RuntimeError("No validation samples found in Segmentation/val")

threshold = 0.3

sample_dice_scores = []
sample_iou_scores = []
sample_pixel_acc_scores = []

total_tp = 0
total_tn = 0
total_fp = 0
total_fn = 0

all_targets = []
all_preds = []

for images, masks in tqdm(val_loader):
    images = images.to(device)
    masks = masks.to(device)

    with torch.no_grad():
        outputs = model(images)
        outputs = torch.sigmoid(outputs)

    preds = (outputs.cpu().numpy() > threshold).astype(np.uint8)
    targets = (masks.cpu().numpy() > 0.5).astype(np.uint8)

    for p, t in zip(preds, targets):
        p = p[0].astype(np.uint8)
        t = t[0].astype(np.uint8)

        tp, tn, fp, fn = _confusion_terms(p, t)

        total_tp += tp
        total_tn += tn
        total_fp += fp
        total_fn += fn

        sample_dice_scores.append(dice_score(tp, fp, fn))
        sample_iou_scores.append(iou_score(tp, fp, fn))
        sample_pixel_acc_scores.append(_safe_div(tp + tn, tp + tn + fp + fn))

        all_targets.append(t.reshape(-1))
        all_preds.append(p.reshape(-1))

all_targets = np.concatenate(all_targets)
all_preds = np.concatenate(all_preds)

cm = confusion_matrix(all_targets, all_preds, labels=[0, 1])

global_precision = _safe_div(total_tp, total_tp + total_fp)
global_recall = _safe_div(total_tp, total_tp + total_fn)
global_specificity = _safe_div(total_tn, total_tn + total_fp)
global_f1 = _safe_div(2 * global_precision * global_recall, global_precision + global_recall)
global_pixel_acc = _safe_div(total_tp + total_tn, total_tp + total_tn + total_fp + total_fn)
global_dice = dice_score(total_tp, total_fp, total_fn)
global_iou = iou_score(total_tp, total_fp, total_fn)

print("\n=== SEGMENTATION METRICS ===")
print(f"Samples Evaluated: {len(sample_dice_scores)}")
print(f"Threshold: {threshold}")

print("\nConfusion Matrix (pixel-wise):")
print(cm)

print("\nClassification Report (pixel-wise):")
print(classification_report(all_targets, all_preds, target_names=["Background", "Stroke"], digits=4))

print("\nAverage Per-Image Metrics:")
print(f"Dice: {np.mean(sample_dice_scores):.4f}")
print(f"IoU: {np.mean(sample_iou_scores):.4f}")
print(f"Pixel Accuracy: {np.mean(sample_pixel_acc_scores):.4f}")

print("\nGlobal Pixel Metrics:")
print(f"Dice: {global_dice:.4f}")
print(f"IoU: {global_iou:.4f}")
print(f"Pixel Accuracy: {global_pixel_acc:.4f}")
print(f"Precision: {global_precision:.4f}")
print(f"Recall (Sensitivity): {global_recall:.4f}")
print(f"Specificity: {global_specificity:.4f}")
print(f"F1 Score: {global_f1:.4f}")
print(f"False Negative Pixels: {int(total_fn)}")