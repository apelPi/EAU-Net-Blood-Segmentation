"""Retrain the original EAU-Net (v6) exactly as written in EAU_Net_IV_Condensed.py, locally.

Kept as close to the original as possible so it can be scored under the held-out protocol of
models/v8_EAU_Net/evaluate.py (--arch v6 --tta 3):
  * v6 model (edge branch on the RGB input, AWARE rates 1/6/12, base 32)
  * v6 loss: Dice over all 4 classes (smooth=1) + 0.5 * BCE on the sigmoid edge output
  * v6 edge targets: torch.roll difference on the *semantic* mask
  * v6 augmentation, Adam 1e-4, cosine over 50 epochs, batch 4; the final epoch is kept (v6 had no
    model selection)
Only difference: the semantic masks are the v8 pseudo-masks (same ellipse/GrabCut recipe; GrabCut on
a cropped ROI and a fixed paint order) and albumentations' ShiftScaleRotate is expressed as Affine.

    python -m models.v6_EAU_Net.train_reference --out checkpoints/v6_reference
"""
import argparse
import os
import time

import albumentations as A
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.v6_EAU_Net.model import EAUNet
from models.v8_EAU_Net.dataset import IMAGENET_MEAN, IMAGENET_STD, TXLPBCDataset


class DiceLoss(nn.Module):
    """Verbatim from v6."""
    def forward(self, inputs, targets, smooth=1):
        inputs = F.softmax(inputs, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=inputs.shape[1]).permute(0, 3, 1, 2).float()
        intersection = (inputs * targets_one_hot).sum(dim=(2, 3))
        cardinality = inputs.sum(dim=(2, 3)) + targets_one_hot.sum(dim=(2, 3))
        dice = (2. * intersection + smooth) / (cardinality + smooth)
        return 1 - dice.mean()


def v6_edges(mask):
    """Verbatim v6 edge pseudo-labels (semantic-mask roll difference)."""
    edge = (mask != torch.roll(mask, shifts=1, dims=1)) | (mask != torch.roll(mask, shifts=1, dims=2))
    return edge.float().unsqueeze(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', default='data/TXL-PBC_Dataset/TXL-PBC')
    p.add_argument('--out', default='checkpoints/v6_reference')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    transform = A.Compose([
        A.Resize(256, 256),
        A.Affine(translate_percent=(-0.05, 0.05), scale=(0.95, 1.05), rotate=(-15, 15), p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.ElasticTransform(p=0.2),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    ds = TXLPBCDataset(a.data_root, 'train', transform)
    dl = DataLoader(ds, batch_size=4, shuffle=True, num_workers=2, persistent_workers=True)

    model = EAUNet(in_channels=3, num_classes=4).to(device)
    criterion_seg, criterion_edge = DiceLoss(), nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)

    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        for images, masks, _, _ in dl:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            seg_out, edge_out = model(images)
            loss = criterion_seg(seg_out, masks) + 0.5 * criterion_edge(edge_out, v6_edges(masks))
            loss.backward()
            optimizer.step()
            total += loss.item()
        scheduler.step()
        print(f"Epoch [{epoch}/{a.epochs}] loss {total / len(dl):.4f} | {time.time() - t0:.0f}s", flush=True)
        torch.save(model.state_dict(), os.path.join(a.out, 'final.pth'))


if __name__ == '__main__':
    main()
