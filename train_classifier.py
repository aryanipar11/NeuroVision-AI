from collections import Counter
import os
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from tqdm import tqdm
from sklearn.metrics import f1_score

# =====================
# DATASET
# =====================

class StrokeDataset(Dataset):
    def __init__(self, root_dir):
        self.image_paths = []
        self.labels = []
        self.root_dir = root_dir

        for label, class_name in enumerate(["Normal", "Stroke"]):
            class_path = os.path.join(root_dir, class_name)

            for img_name in os.listdir(class_path):
                self.image_paths.append(os.path.join(class_path, img_name))
                self.labels.append(label)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        img = cv2.imread(img_path, 0)
        img = cv2.resize(img, (224, 224))
        img = img / 255.0

        img = torch.tensor(img, dtype=torch.float32).unsqueeze(0)
        label = torch.tensor(label, dtype=torch.long)

        return img, label


# =====================
# DATASET DIMENSIONS (MANDATORY)
# =====================

def print_dataset_info():
    print("\n=== DATASET DIMENSIONS ===")

    train_path = "classification/train"
    val_path = "classification/val"

    train_normal = len(os.listdir(os.path.join(train_path, "Normal")))
    train_stroke = len(os.listdir(os.path.join(train_path, "Stroke")))

    val_normal = len(os.listdir(os.path.join(val_path, "Normal")))
    val_stroke = len(os.listdir(os.path.join(val_path, "Stroke")))

    total_images = train_normal + train_stroke + val_normal + val_stroke

    print(f"Total images: {total_images}")
    print(f"Training — Normal: {train_normal} | Stroke: {train_stroke}")
    print(f"Validation — Normal: {val_normal} | Stroke: {val_stroke}")
    print(f"Image size: 224 x 224 px")

    # dataset size
    total_size = 0
    for root, _, files in os.walk("classification"):
        for f in files:
            fp = os.path.join(root, f)
            total_size += os.path.getsize(fp)

    print(f"Total dataset size: {total_size / (1024*1024):.2f} MB")
    print("==========================\n")


print_dataset_info()


# =====================
# MODEL
# =====================

class StrokeClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)

        # grayscale input
        self.model.features[0][0] = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1)

        # output layer
        self.model.classifier[1] = nn.Linear(1280, 2)

    def forward(self, x):
        return self.model(x)


# =====================
# TRAINING SETUP
# =====================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_dataset = StrokeDataset("classification/train")
val_dataset = StrokeDataset("classification/val")

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

# =====================
# CLASS WEIGHTS
# =====================

labels = train_dataset.labels
class_counts = Counter(labels)

total = sum(class_counts.values())
weights = [total / class_counts[i] for i in range(2)]

class_weights = torch.tensor(weights, dtype=torch.float32).to(device)

model = StrokeClassifier().to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# =====================
# TRAIN LOOP
# =====================

best_val_f1 = 0.0
EPOCHS = 10

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    all_preds = []
    all_labels = []

    loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

    for images, labels in loop:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        preds = torch.argmax(outputs, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        loop.set_postfix(loss=loss.item())

    train_f1 = f1_score(all_labels, all_preds)

    print(f"Epoch {epoch+1}, Train Loss: {total_loss/len(train_loader):.4f}, Train F1: {train_f1:.4f}")

    # =====================
    # VALIDATION
    # =====================
    model.eval()
    val_preds = []
    val_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

            val_preds.extend(preds.cpu().numpy())
            val_labels.extend(labels.cpu().numpy())

    val_f1 = f1_score(val_labels, val_preds)

    print(f"Validation F1 Score: {val_f1:.4f}")

    # =====================
    # SAVE BEST MODEL
    # =====================
    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        torch.save(model.state_dict(), "stroke_classifier.pth")
        print("Best model updated!")