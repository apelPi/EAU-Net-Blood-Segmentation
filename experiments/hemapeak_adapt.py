"""Few-shot adaptation of HemaPeak to a new laboratory with replay (the E15 protocol, centre counting).

Starts from the HemaPeak model trained without the source (checkpoints/proposal/F_loso_<src>), adapts it with
k labelled training images of that source for 400 steps at lr 3e-5, half of every batch replayed from the
earlier sources' training images, and scores the new source's and the earlier sources' test images by
counting centre peaks with the settings tuned for the unadapted model (val images of the earlier sources).

    python -m experiments.hemapeak_adapt --source BCDD --k 5 --seed 0
    python -m experiments.hemapeak_adapt --source BCDD --k 0            # unadapted reference
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from models.hemapeak.evaluate import predict_all
from models.hemapeak.model import load
from models.hemapeak.train import HemaPeakLoss
from models.v8_EAU_Net.centres import peak_table
from models.v8_EAU_Net.dataset import TXLPBCDataset, eval_transform, train_transform

ROOT = 'data/TXL-PBC_Dataset/TXL-PBC'
CLASSES = ['RBC', 'WBC', 'Platelet']


def infinite(loader):
    while True:
        for b in loader:
            yield b


@torch.no_grad()
def score(model, ds, params, dev):
    model.eval()
    errs = {c: [] for c in CLASSES}
    for images, _, _, counts in DataLoader(ds, batch_size=4):
        seg, cen, _ = predict_all(model, images.to(dev), 8)
        pred, cen = seg.argmax(1).cpu().numpy(), cen.cpu().numpy()
        for i in range(len(images)):
            for k, c in enumerate(CLASSES):
                p = params[c]
                vals, inside = peak_table(cen[i, k], p['kernel'], pred[i] == k + 1)
                n = int(((vals >= p['thresh']) & (inside if p['in_mask'] else True)).sum())
                errs[c].append(n - int(counts[i, k]))
    return {c: {'mae': float(np.abs(e).mean()), 'bias': float(np.mean(e)), 'per_image_error': e}
            for c, e in errs.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True)
    p.add_argument('--k', type=int, default=5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--out', default=None)
    a = p.parse_args()
    t = a.source.replace('-', '')
    base = f'checkpoints/proposal/F_loso_{t}'
    out = a.out or f'checkpoints/proposal/adapt/{t}/{"replay" if a.k else "none"}_k{a.k}_s{a.seed}.json'
    if os.path.exists(out):
        print('exists:', out)
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, ck = load(f'{base}/best.pth', dev)
    params = json.load(open(f'{base}/eval_test_unseen.json'))['params']
    t0 = time.time()
    if a.k > 0:
        kw = dict(size_target=True)
        tf = train_transform(256, color_aug=True, keypoints=True)
        new_all = TXLPBCDataset(ROOT, 'train', tf, include_sources=[a.source], **kw)
        idx = sorted(np.random.default_rng(a.seed).choice(len(new_all), size=a.k, replace=False).tolist())
        new_it = infinite(DataLoader(Subset(new_all, idx), batch_size=2, shuffle=True, drop_last=True, num_workers=2,
                                     persistent_workers=True))
        old_it = infinite(DataLoader(TXLPBCDataset(ROOT, 'train', tf, exclude_sources=[a.source], **kw), batch_size=2,
                                     shuffle=True, drop_last=True, num_workers=2, persistent_workers=True))
        crit = HemaPeakLoss(ck['args'].get('edge_weight', 1.0)).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        amp = dev.type == 'cuda'
        scaler = torch.amp.GradScaler('cuda', enabled=amp)
        model.train()
        for step in range(a.steps):
            b = [torch.cat([x, y]) for x, y in zip(next(new_it), next(old_it))]
            images, sem, edge, _, heat, size, smask = (x.to(dev) for x in b)
            with torch.autocast(device_type=dev.type, enabled=amp):
                o = model(images)
            loss, _ = crit(o, sem, edge, heat, size, smask)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
    res = {'source': a.source, 'k': a.k, 'seed': a.seed, 'method': 'replay' if a.k else 'none', 'params': params,
           'new': score(model, TXLPBCDataset(ROOT, 'test', eval_transform(256), include_sources=[a.source]), params, dev),
           'old': score(model, TXLPBCDataset(ROOT, 'test', eval_transform(256), exclude_sources=[a.source]), params, dev),
           'seconds': round(time.time() - t0)}
    json.dump(res, open(out, 'w'), indent=1)
    print(f"{a.source} k={a.k} seed={a.seed}: new RBC {res['new']['RBC']['mae']:.3f} old RBC {res['old']['RBC']['mae']:.3f}")


if __name__ == '__main__':
    main()
