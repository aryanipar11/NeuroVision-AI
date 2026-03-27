import os
import cv2
import torch
from torch.utils.data import Dataset

class SegmentationDataset(Dataset):
    def __init__(self, root_dir):
        self.image_paths = []
        self.mask_paths = []

        image_root = os.path.join(root_dir, "images")
        mask_root = os.path.join(root_dir, "masks")

        for patient in os.listdir(image_root):
            img_folder = os.path.join(image_root, patient)
            mask_folder = os.path.join(mask_root, patient)

            if not os.path.isdir(img_folder):
                continue

            for file in os.listdir(img_folder):
                img_path = os.path.join(img_folder, file)
                mask_path = os.path.join(mask_folder, file)

                if os.path.exists(mask_path):
                    self.image_paths.append(img_path)
                    self.mask_paths.append(mask_path)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.image_paths[idx], 0)
        mask = cv2.imread(self.mask_paths[idx], 0)

        img = cv2.resize(img, (224, 224))
        mask = cv2.resize(mask, (224, 224))

        img = img / 255.0
        mask = (mask > 127).astype(float)

        img = torch.tensor(img, dtype=torch.float32).unsqueeze(0)
        mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

        return img, mask