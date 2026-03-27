import torch
import torch.nn as nn

class DiceLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, preds, targets):
        preds = torch.sigmoid(preds)

        smooth = 1e-5

        intersection = (preds * targets).sum()
        union = preds.sum() + targets.sum()

        dice = (2. * intersection + smooth) / (union + smooth)
        return 1 - dice


class BCEDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.dice = DiceLoss()

    def forward(self, preds, targets):
        # 🔥 FIX: create pos_weight on SAME DEVICE
        pos_weight = torch.tensor([5.0], device=preds.device)

        bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        bce_loss = bce(preds, targets)

        dice_loss = self.dice(preds, targets)

        return bce_loss + dice_loss