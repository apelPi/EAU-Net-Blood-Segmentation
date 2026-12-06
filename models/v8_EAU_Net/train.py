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
def validate(model, loader, criterion, device, count_params, use_edges=True):
    """Val loss, foreground mDice and per-class count MAE (no TTA).

    Counting uses DEFAULT_PARAMS watershed, or, for a model with a centre head, heatmap peaks at
    probability >= 0.5 (centres.count_centres)."""
    from .centres import count_centres
    model.eval()
    loss_sum, inter, psum, errs = 0.0, np.zeros(3), np.zeros(3), []
    for batch in loader:
        images, sem, edge, counts = batch[:4]
        images, sem, edge = images.to(device), sem.to(device), edge.to(device)
        out = model(images)
        seg_logits, edge_logits = out[0], out[1]
        if len(out) > 2:
            loss_sum += criterion(seg_logits, edge_logits, sem, edge, out[2], batch[4].to(device))[0].item()
            heat_np = torch.sigmoid(out[2]).cpu().numpy()
        else:
            loss_sum += criterion(seg_logits, edge_logits, sem, edge)[0].item()
            heat_np = None
        pred = seg_logits.argmax(1)
        for c in range(1, 4):
            p, g = pred == c, sem == c
            inter[c - 1] += (p & g).sum().item()
            psum[c - 1] += p.sum().item() + g.sum().item()
        pred_np, edge_np = pred.cpu().numpy(), torch.sigmoid(edge_logits)[:, 0].cpu().numpy()
        for i in range(images.size(0)):
            if heat_np is not None:
                n = [count_centres(heat_np[i, c], 0.5) for c in range(3)]
            else:
                d = count_cells(pred_np[i], edge_np[i] if use_edges else None, count_params)
                n = [d['RBC'], d['WBC'], d['Platelet']]
            errs.append(np.abs(np.array(n) - counts[i].numpy()))
    dice = 2 * inter / np.maximum(psum, 1)
    return loss_sum / len(loader), float(dice.mean()), np.mean(errs, axis=0)


def atomic_save(obj, path):
    """Write to a temp file first so an interrupted save never leaves a corrupt checkpoint."""
    torch.save(obj, path + '.tmp')
    os.replace(path + '.tmp', path)


def resume(out, model, optimizer, scheduler, scaler, device):
    """Restores training state from <out>/last.pth. Returns (best_score, next_epoch).

    Checkpoints written before --resume existed only hold model weights: Adam's moment estimates
    then restart from zero (they re-converge within a few hundred steps), the cosine schedule is
    fast-forwarded to the saved epoch, and the best score is read back from best.pth.
    """
    ckpt = torch.load(os.path.join(out, 'last.pth'), map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    if 'optimizer' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        scaler.load_state_dict(ckpt['scaler'])
        best = ckpt['best']
    else:
        print("  last.pth has no optimizer state (older checkpoint): Adam moments restart from zero")
        for _ in range(ckpt['epoch']):
            scheduler.step()
        best_path = os.path.join(out, 'best.pth')
        best = (float(sum(torch.load(best_path, map_location='cpu', weights_only=False)['val_count_mae']))
                if os.path.exists(best_path) else float('inf'))
    print(f"Resumed from epoch {ckpt['epoch']} (best val summed count MAE {best:.3f}, "
          f"lr {scheduler.get_last_lr()[0]:.2e})")
    return best, ckpt['epoch'] + 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', default='data/TXL-PBC_Dataset/TXL-PBC')
    p.add_argument('--out', default='checkpoints/v8')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--img-size', type=int, default=256)
    p.add_argument('--base', type=int, default=64, help="64 = thesis widths, 32 = v6 widths")
    p.add_argument('--edge-weight', type=float, default=1.0, help="0 = no edge supervision (ablation)")
    p.add_argument('--exclude-source', nargs='*', default=None,
                   help="drop TXL-PBC source datasets from train/val (leave-one-source-out), e.g. BCCD")
    p.add_argument('--masks', default='pseudo_masks_v8', help="pseudo-mask set: pseudo_masks_v8 (ellipse RBCs) or pseudo_masks_v8_sam")
    p.add_argument('--stain', choices=['none', 'reinhard'], default='none', help="colour normalisation fitted on the training images")
    p.add_argument('--color-aug', action='store_true', help="strong stain-colour augmentation during training")
    p.add_argument('--edge-target', choices=['instance', 'outer'], default='instance',
                   help="'outer' drops edge-label seams inside RBC-RBC overlaps (docs/BCDD_OVERCOUNT.md)")
    p.add_argument('--centre-head', action='store_true',
                   help="Phase 3: add the learned cell-centre head (centres.py); counts come from heatmap peaks")
    p.add_argument('--centre-weight', type=float, default=1.0, help="weight of the centre focal loss")
    p.add_argument('--no-aware', action='store_true', help="ablation: plain bottleneck")
    p.add_argument('--no-attention', action='store_true', help="ablation: plain skip connections")
    p.add_argument('--edge-pos-weight', type=float, default=10.0)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--accum', type=int, default=1,
                   help="gradient accumulation steps (effective batch = batch-size * accum)")
    p.add_argument('--resume', action='store_true',
                   help="continue from <out>/last.pth (same arguments as the original run)")
    p.add_argument('--max-steps', type=int, default=0, help="debug: stop each epoch after N steps")
    a = p.parse_args()

    seed_everything(a.seed)
    os.makedirs(a.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda'

    train_ds = TXLPBCDataset(a.data_root, 'train', train_transform(a.img_size, color_aug=a.color_aug, keypoints=a.centre_head),
                             exclude_sources=a.exclude_source, mask_set=a.masks, edge_target=a.edge_target,
                             centre_target=a.centre_head)
    stain = None
    if a.stain == 'reinhard':
        from .stain import Reinhard, save
        stain = Reinhard.fit(train_ds.images)
        a.stain_spec = stain.to_dict()   # stored in checkpoint args so evaluation rebuilds it
        save(a.stain_spec, os.path.join(a.out, 'stain_reference.json'))
        train_ds.stain = stain
    val_ds = TXLPBCDataset(a.data_root, 'val', eval_transform(a.img_size, keypoints=a.centre_head),
                           exclude_sources=a.exclude_source, mask_set=a.masks, stain=stain, edge_target=a.edge_target,
                           centre_target=a.centre_head)
    train_dl = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=a.workers,
                          drop_last=True, pin_memory=use_amp, persistent_workers=a.workers > 0)
    val_dl = DataLoader(val_ds, batch_size=a.batch_size, num_workers=a.workers)
    print(f"train {len(train_ds)} | val {len(val_ds)} | device {device} | {a.img_size}px | "
          f"batch {a.batch_size} x accum {a.accum}")

    model = EAUNet(in_channels=3, num_classes=4, base=a.base, use_aware=not a.no_aware,
                   use_attention=not a.no_attention, centre_head=a.centre_head).to(device)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    criterion = EAULoss(l_edge=a.edge_weight, edge_pos_weight=a.edge_pos_weight, l_centre=a.centre_weight).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    best, start_epoch = float('inf'), 1
    if a.resume:
        best, start_epoch = resume(a.out, model, optimizer, scheduler, scaler, device)

    log_path = os.path.join(a.out, 'log.csv')
    loss_cols = ['ce', 'dice', 'edge'] + (['centre'] if a.centre_head else [])
    if not a.resume:
        with open(log_path, 'w', newline='') as f:
            csv.writer(f).writerow(['epoch', 'train_loss', *loss_cols, 'val_loss', 'val_mDice',
                                    'val_mae_rbc', 'val_mae_wbc', 'val_mae_plt', 'lr', 'sec'])

    count_params = scale_params(DEFAULT_PARAMS, a.img_size)
    for epoch in range(start_epoch, a.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        t0, sums, n = time.time(), np.zeros(1 + len(loss_cols)), 0
        for step, batch in enumerate(train_dl):
            if a.max_steps and step >= a.max_steps:
                break
            images, sem, edge = batch[0].to(device), batch[1].to(device), batch[2].to(device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(images)
            if a.centre_head:
                loss, parts = criterion(out[0].float(), out[1].float(), sem, edge, out[2].float(), batch[4].to(device))
            else:
                loss, parts = criterion(out[0].float(), out[1].float(), sem, edge)
            scaler.scale(loss / a.accum).backward()
            if (step + 1) % a.accum == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            sums += [loss.item(), *(parts[c] for c in loss_cols)]
            n += 1
        scheduler.step()

        val_loss, val_dice, val_mae = validate(model, val_dl, criterion, device, count_params,
                                                use_edges=a.edge_weight > 0)
        # Checkpoint selection uses the count error summed over all classes, so an early epoch that
        # counts RBCs well but has not learned platelets yet cannot win.
        val_score = float(val_mae.sum())
        tr = sums / max(n, 1)
        lr = scheduler.get_last_lr()[0]
        cen = f" centre {tr[4]:.3f}" if a.centre_head else ''
        print(f"Epoch {epoch:3d}/{a.epochs} | train {tr[0]:.4f} (ce {tr[1]:.3f} dice {tr[2]:.3f} edge {tr[3]:.3f}{cen}) "
              f"| val {val_loss:.4f} mDice {val_dice:.4f} MAE RBC {val_mae[0]:.3f} WBC {val_mae[1]:.3f} "
              f"PLT {val_mae[2]:.3f} | lr {lr:.2e} | {time.time() - t0:.0f}s")
        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([epoch, *np.round(tr, 5), round(val_loss, 5), round(val_dice, 5),
                                    *np.round(val_mae, 4), lr, round(time.time() - t0)])

        ckpt = {'model': model.state_dict(), 'epoch': epoch, 'args': vars(a), 'val_count_mae': val_mae.tolist()}
        if val_score < best:
            best = val_score
            atomic_save(ckpt, os.path.join(a.out, 'best.pth'))
            print(f"  -> new best val summed count MAE {best:.3f}, saved best.pth")
        # last.pth also carries the optimizer/scheduler/scaler state so --resume continues exactly.
        atomic_save({**ckpt, 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                     'scaler': scaler.state_dict(), 'best': best}, os.path.join(a.out, 'last.pth'))


if __name__ == '__main__':
    main()
