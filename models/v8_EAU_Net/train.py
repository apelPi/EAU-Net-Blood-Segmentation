"""Train EAU-Net v8 on TXL-PBC (train split), selecting the checkpoint on the val split.

    python -m models.v8_EAU_Net.pseudo_masks          # once
    python -m models.v8_EAU_Net.train --epochs 50
    python -m models.v8_EAU_Net.evaluate --arch v8 --weights checkpoints/v8/final.pth
"""
import argparse
import csv
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .counting import DEFAULT_PARAMS, count_cells, scale_params
from .dataset import TXLPBCDataset, eval_transform, train_transform
from .losses import EAULoss
from .model import EAUNet


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def validate(model, loader, criterion, device, count_params):
    """Val loss, foreground mDice and per-class count MAE (no TTA, DEFAULT_PARAMS counting)."""
    model.eval()
    loss_sum, inter, psum, errs = 0.0, np.zeros(3), np.zeros(3), []
    for images, sem, edge, counts in loader:
        images, sem, edge = images.to(device), sem.to(device), edge.to(device)
        seg_logits, edge_logits = model(images)
        loss_sum += criterion(seg_logits, edge_logits, sem, edge)[0].item()
        pred = seg_logits.argmax(1)
        for c in range(1, 4):
            p, g = pred == c, sem == c
            inter[c - 1] += (p & g).sum().item()
            psum[c - 1] += p.sum().item() + g.sum().item()
        pred_np, edge_np = pred.cpu().numpy(), torch.sigmoid(edge_logits)[:, 0].cpu().numpy()
        for i in range(images.size(0)):
            n = count_cells(pred_np[i], edge_np[i], count_params)
            errs.append(np.abs(np.array([n['RBC'], n['WBC'], n['Platelet']]) - counts[i].numpy()))
    dice = 2 * inter / np.maximum(psum, 1)
    return loss_sum / len(loader), float(dice.mean()), np.mean(errs, axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', default='data/TXL-PBC_Dataset/TXL-PBC')
    p.add_argument('--out', default='checkpoints/v8')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--img-size', type=int, default=256)
    p.add_argument('--base', type=int, default=64, help="64 = thesis widths, 32 = v6 widths")
    p.add_argument('--edge-weight', type=float, default=1.0)
    p.add_argument('--edge-pos-weight', type=float, default=10.0)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-steps', type=int, default=0, help="debug: stop each epoch after N steps")
    a = p.parse_args()

    seed_everything(a.seed)
    os.makedirs(a.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda'

    train_ds = TXLPBCDataset(a.data_root, 'train', train_transform(a.img_size))
    val_ds = TXLPBCDataset(a.data_root, 'val', eval_transform(a.img_size))
    train_dl = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=a.workers,
                          drop_last=True, pin_memory=use_amp, persistent_workers=a.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=a.batch_size, num_workers=a.workers)
    print(f"train {len(train_ds)} | val {len(val_ds)} | device {device}")

    model = EAUNet(in_channels=3, num_classes=4, base=a.base).to(device)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    criterion = EAULoss(l_edge=a.edge_weight, edge_pos_weight=a.edge_pos_weight).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    log_path = os.path.join(a.out, 'log.csv')
    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow(['epoch', 'train_loss', 'ce', 'dice', 'edge', 'val_loss', 'val_mDice',
                                'val_mae_rbc', 'val_mae_wbc', 'val_mae_plt', 'lr', 'sec'])

    count_params = scale_params(DEFAULT_PARAMS, a.img_size)
    best = float('inf')
    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, sums, n = time.time(), np.zeros(4), 0
        for step, (images, sem, edge, _) in enumerate(train_dl):
            if a.max_steps and step >= a.max_steps:
                break
            images, sem, edge = images.to(device), sem.to(device), edge.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                seg_logits, edge_logits = model(images)
            loss, parts = criterion(seg_logits.float(), edge_logits.float(), sem, edge)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            sums += [loss.item(), parts['ce'], parts['dice'], parts['edge']]
            n += 1
        scheduler.step()

        val_loss, val_dice, val_mae = validate(model, val_dl, criterion, device, count_params)
        # Checkpoint selection uses the count error summed over all classes, so an early epoch that
        # counts RBCs well but has not learned platelets yet cannot win.
        val_score = float(val_mae.sum())
        tr = sums / max(n, 1)
        lr = scheduler.get_last_lr()[0]
        print(f"Epoch {epoch:3d}/{a.epochs} | train {tr[0]:.4f} (ce {tr[1]:.3f} dice {tr[2]:.3f} edge {tr[3]:.3f}) "
              f"| val {val_loss:.4f} mDice {val_dice:.4f} MAE RBC {val_mae[0]:.3f} WBC {val_mae[1]:.3f} "
              f"PLT {val_mae[2]:.3f} | lr {lr:.2e} | {time.time() - t0:.0f}s")
        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([epoch, *np.round(tr, 5), round(val_loss, 5), round(val_dice, 5),
                                    *np.round(val_mae, 4), lr, round(time.time() - t0)])

        ckpt = {'model': model.state_dict(), 'epoch': epoch, 'args': vars(a), 'val_count_mae': val_mae.tolist()}
        torch.save(ckpt, os.path.join(a.out, 'last.pth'))
        if val_score < best:
            best = val_score
            torch.save(ckpt, os.path.join(a.out, 'best.pth'))
            print(f"  -> new best val summed count MAE {best:.3f}, saved best.pth")


if __name__ == '__main__':
    main()
