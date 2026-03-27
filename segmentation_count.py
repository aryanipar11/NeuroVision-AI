from segmentation_dataset import SegmentationDataset

train_dataset = SegmentationDataset("Segmentation/train")
val_dataset = SegmentationDataset("Segmentation/val")

print("\n=== SEGMENTATION DATASET SIZE ===\n")
print(f"Train samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")