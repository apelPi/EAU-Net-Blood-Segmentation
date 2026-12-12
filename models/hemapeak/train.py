"""Train HemaPeak on TXL-PBC (train split); the checkpoint is chosen on the val split.

    python -m models.hemapeak.train --out checkpoints/proposal/F_full --color-aug
    python -m models.hemapeak.evaluate --weights checkpoints/proposal/F_full/best.pth

Loss = CE + Dice (class head) + centre focal loss + size L1 (log diameter at cell centres)
       [+ edge_weight x weighted BCE on cell borders, auxiliary, training only].
Same recipe as the earlier models: Adam 1e-4, cosine schedule, 50 epochs, batch 4, mixed precision.
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.v8_EAU_Net.centres import centre_focal_loss, count_centres
from models.v8_EAU_Net.dataset import TXLPBCDataset, eval_transform, train_transform
from models.v8_EAU_Net.losses import DiceLoss
from models.v8_EAU_Net.train import atomic_save, seed_everything

from .model import HemaPeak


class HemaPeakLoss(torch.nn.Module):
    def __init__(self, edge_weight=1.0, size_weight=1.0, edge_pos_weight=10.0):
        super().__init__()
        self.edge_weight, self.size_weight = edge_weight, size_weight
        self.dice = DiceLoss()
        self.register_buffer('pos_weight', torch.tensor([edge_pos_weight]))

    def forward(self, out, sem, edge, heat, size, smask):
        seg, edge_logits, centre, log_size = (o.float() for o in out)
        parts = {'ce': F.cross_entropy(seg, sem), 'dice': self.dice(seg, sem),
                 'centre': centre_focal_loss(centre, heat),
                 'size': (smask * (log_size - size).abs()).sum() / smask.sum().clamp(min=1.0)}
        total = parts['ce'] + parts['dice'] + parts['centre'] + self.size_weight * parts['size']
        if self.edge_weight > 0:
            parts['edge'] = F.binary_cross_entropy_with_logits(edge_logits, edge, pos_weight=self.pos_weight)
            total = total + self.edge_weight * parts['edge']
        return total, {k: v.item() for k, v in parts.items()}


def to_device(batch, device):
    images, sem, edge, counts, heat, size, smask = batch
    return images.to(device), sem.to(device), edge.to(device), counts, heat.to(device), size.to(device), smask.to(device)


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Val loss, foreground Dice, per-class count MAE (peaks >= 0.5, no TTA) and diameter error (%)."""
    model.eval()
    loss_sum, inter, psum, errs, size_err = 0.0, np.zeros(3), np.zeros(3), [], []
    for batch in loader:
        images, sem, edge, counts, heat, size, smask = to_device(batch, device)
        out = model(images)
        loss_sum += criterion(out, sem, edge, heat, size, smask)[0].item()
        pred = out[0].argmax(1)
        for c in range(1, 4):
            p, g = pred == c, sem == c
            inter[c - 1] += (p & g).sum().item()
            psum[c - 1] += p.sum().item() + g.sum().item()
        m = smask.bool()
        if m.any():
            size_err.append((torch.exp(out[3].float()[m] - size[m]) - 1).abs().cpu().numpy())
        h = torch.sigmoid(out[2].float()).cpu().numpy()
        for i in range(images.size(0)):
            n = [count_centres(h[i, c], 0.5) for c in range(3)]
            errs.append(np.abs(np.array(n) - counts[i].numpy()))
    dice = 2 * inter / np.maximum(psum, 1)
    return (loss_sum / len(loader), float(dice.mean()), np.mean(errs, axis=0),
            float(np.mean(np.concatenate(size_err))) if size_err else float('nan'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', default='data/TXL-PBC_Dataset/TXL-PBC')
    p.add_argument('--out', required=True)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--img-size', type=int, default=256)
    p.add_argument('--width', type=int, default=32)
    p.add_argument('--edge-weight', type=float, default=1.0, help="auxiliary edge loss; 0 = no edge head")
    p.add_argument('--size-weight', type=float, default=1.0)
    p.add_argument('--color-aug', action='store_true')
    p.add_argument('--masks', default='pseudo_masks_v8')
    p.add_argument('--exclude-source', nargs='*', default=None)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()

    seed_everything(a.seed)
    os.makedirs(a.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda'
    kw = dict(exclude_sources=a.exclude_source, mask_set=a.masks, size_target=True)
    train_ds = TXLPBCDataset(a.data_root, 'train', train_transform(a.img_size, color_aug=a.color_aug, keypoints=True), **kw)
    val_ds = TXLPBCDataset(a.data_root, 'val', eval_transform(a.img_size, keypoints=True), **kw)
    train_dl = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=a.workers, drop_last=True,
                          pin_memory=use_amp, persistent_workers=a.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=a.batch_size, num_workers=a.workers)

    model = HemaPeak(width=a.width, aux_edge=a.edge_weight > 0).to(device)
    n_all = sum(q.numel() for q in model.parameters())
    n_dep = n_all - (sum(q.numel() for q in model.edge_head.parameters()) if model.edge_head is not None else 0)
    print(f"train {len(train_ds)} | val {len(val_ds)} | params {n_all / 1e6:.2f}M (deployed {n_dep / 1e6:.2f}M)")
    criterion = HemaPeakLoss(a.edge_weight, a.size_weight).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    best, start = float('inf'), 1
    log_path = os.path.join(a.out, 'log.csv')
    if a.resume and os.path.exists(os.path.join(a.out, 'last.pth')):
        ck = torch.load(os.path.join(a.out, 'last.pth'), map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        scheduler.load_state_dict(ck['scheduler'])
        scaler.load_state_dict(ck['scaler'])
        best, start = ck['best'], ck['epoch'] + 1
        print(f"Resumed from epoch {ck['epoch']}")
    else:
        with open(log_path, 'w', newline='') as f:
            csv.writer(f).writerow(['epoch', 'train_loss', 'ce', 'dice', 'centre', 'size', 'edge', 'val_loss', 'val_mDice',
                                    'val_mae_rbc', 'val_mae_wbc', 'val_mae_plt', 'val_size_err', 'lr', 'sec'])

    for epoch in range(start, a.epochs + 1):
        model.train()
        t0, sums, n = time.time(), np.zeros(6), 0
        for batch in train_dl:
            images, sem, edge, _, heat, size, smask = to_device(batch, device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(images)
            loss, parts = criterion(out, sem, edge, heat, size, smask)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            sums += [loss.item(), parts['ce'], parts['dice'], parts['centre'], parts['size'], parts.get('edge', 0.0)]
            n += 1
        scheduler.step()
        vl, vd, vm, vs = validate(model, val_dl, criterion, device)
        tr, lr = sums / max(n, 1), scheduler.get_last_lr()[0]
        print(f"Epoch {epoch:3d}/{a.epochs} | train {tr[0]:.4f} | val {vl:.4f} mDice {vd:.4f} "
              f"MAE RBC {vm[0]:.3f} WBC {vm[1]:.3f} PLT {vm[2]:.3f} | size err {100 * vs:.1f}% | {time.time() - t0:.0f}s",
              flush=True)
        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([epoch, *np.round(tr, 5), round(vl, 5), round(vd, 5), *np.round(vm, 4),
                                    round(vs, 4), lr, round(time.time() - t0)])
        ck = {'model': model.state_dict(), 'epoch': epoch, 'args': vars(a), 'val_count_mae': vm.tolist(),
              'arch': 'hemapeak'}
        if vm.sum() < best:
            best = float(vm.sum())
            atomic_save(ck, os.path.join(a.out, 'best.pth'))
            print(f"  -> new best val summed count MAE {best:.3f}")
        atomic_save({**ck, 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                     'scaler': scaler.state_dict(), 'best': best}, os.path.join(a.out, 'last.pth'))


if __name__ == '__main__':
    main()
