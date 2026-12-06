"""Continual learning for a new source (Phase 3, direction P3).

Scenario: a laboratory whose images the model has never seen supplies k labelled images. The model
that was trained without that source (leave-one-source-out) is adapted to them, and we measure
  * the gain on the new source (its test images), and
  * the retention on the earlier sources (their test images; forgetting = increase in error).

Methods (all start from the same unseen-source model and take the same number of steps):
  ft      fine-tune on the k new images only
  replay  fine-tune on batches that mix new images with images from the earlier sources' training split
          (experience replay / rehearsal)
  ewc     fine-tune + elastic weight consolidation (Kirkpatrick et al., 2017): a quadratic penalty that
          keeps weights important for the earlier sources (diagonal Fisher) near their old values
  lwf     fine-tune + learning without forgetting (Li & Hoiem, 2018): the old model's predictions on the
          new images are distillation targets, so the outputs drift as little as the new labels allow

Counting parameters stay those tuned for the unseen-source model (val images of the earlier sources),
so only the network changes. The k images are drawn from the source's training split with the given
seed; the source's val/test images are never used for adaptation.

    python -m experiments.continual --source BCCD --k 20 --method replay --seed 0
"""
import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from models.v8_EAU_Net.counting import count_instances
from models.v8_EAU_Net.dataset import TXLPBCDataset, eval_transform, train_transform
from models.v8_EAU_Net.evaluate import build_model, collect
from models.v8_EAU_Net.losses import EAULoss

ROOT = 'data/TXL-PBC_Dataset/TXL-PBC'
OUT = 'checkpoints/continual'
SOURCES = ['BCCD', 'BCDD', 'PBC', 'Raabin-WBC']
CLASSES = ['RBC', 'WBC', 'Platelet']


def base_model(src, kind):
    t = src.replace('-', '')
    if kind == 'coloraug':
        return f'checkpoints/loso_coloraug_{t}/best.pth', f'checkpoints/loso_coloraug_{t}/eval_unseen.json'
    if src == 'BCCD':
        return 'checkpoints/v8_loso_bccd/best.pth', 'checkpoints/v8_loso_bccd/eval_bccd_unseen.json'
    return f'checkpoints/loso_{t}/best.pth', f'checkpoints/loso_{t}/eval_unseen.json'


def infinite(loader):
    while True:
        for b in loader:
            yield b


def fisher_diag(model, loader, criterion, device, n_batches):
    """Diagonal empirical Fisher of the training loss on the earlier sources, normalised to mean 1."""
    model.train()
    fis = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    it = iter(loader)
    for _ in range(n_batches):
        images, sem, edge, _ = next(it)
        model.zero_grad(set_to_none=True)
        out = model(images.to(device))
        loss, _ = criterion(out[0], out[1], sem.to(device), edge.to(device))
        loss.backward()
        for n, p in model.named_parameters():
            if p.grad is not None:
                fis[n] += p.grad.detach() ** 2 / n_batches
    mean = torch.cat([f.flatten() for f in fis.values()]).mean().clamp(min=1e-12)
    return {n: f / mean for n, f in fis.items()}


def evaluate_counts(model, ds, params, device):
    recs = collect(model, DataLoader(ds, batch_size=4), device, 8, 'v8')
    res = {}
    for k, name in enumerate(CLASSES):
        cid = k + 1
        e = np.array([count_instances(r['pred'] == cid, r['edge'].astype(np.float32), **params[name]) - int(r['counts'][k])
                      for r in recs])
        res[name] = {'mae': float(np.abs(e).mean()), 'bias': float(e.mean()), 'per_image_error': e.tolist()}
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', required=True, choices=SOURCES)
    p.add_argument('--k', type=int, default=20, help="labelled images from the new source (0 = no adaptation)")
    p.add_argument('--method', choices=['ft', 'replay', 'ewc', 'lwf'], default='ft')
    p.add_argument('--seed', type=int, default=0, help="selects the k images and the training randomness")
    p.add_argument('--base', choices=['plain', 'coloraug'], default='plain', help="which unseen-source model to adapt")
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--ewc-lambda', type=float, default=10.0)
    p.add_argument('--lwf-alpha', type=float, default=1.0)
    p.add_argument('--lwf-temp', type=float, default=2.0)
    p.add_argument('--out', default=None)
    a = p.parse_args()

    t = a.source.replace('-', '')
    out_path = a.out or os.path.join(OUT, a.base, t, f"{a.method if a.k else 'none'}_k{a.k}_s{a.seed}.json")
    if os.path.exists(out_path):
        print('exists:', out_path)
        return
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    weights, ev = base_model(a.source, a.base)
    params = json.load(open(ev))['params']
    model = build_model('v8', weights, dev)
    t0 = time.time()

    if a.k > 0:
        new_all = TXLPBCDataset(ROOT, 'train', train_transform(256), include_sources=[a.source])
        idx = sorted(np.random.default_rng(a.seed).choice(len(new_all), size=min(a.k, len(new_all)), replace=False).tolist())
        new_ds = Subset(new_all, idx)
        old_ds = TXLPBCDataset(ROOT, 'train', train_transform(256), exclude_sources=[a.source])
        bs_new = a.batch_size // 2 if a.method == 'replay' else a.batch_size
        new_it = infinite(DataLoader(new_ds, batch_size=bs_new, shuffle=True, drop_last=len(new_ds) >= bs_new, num_workers=2,
                                     persistent_workers=True))
        old_it = infinite(DataLoader(old_ds, batch_size=a.batch_size - bs_new, shuffle=True, drop_last=True, num_workers=2,
                                     persistent_workers=True)) if a.method == 'replay' else None
        criterion = EAULoss().to(dev)
        anchor, fisher, teacher = None, None, None
        if a.method == 'ewc':
            fisher = fisher_diag(model, DataLoader(old_ds, batch_size=4, shuffle=True, drop_last=True), criterion, dev, 50)
            anchor = {n: q.detach().clone() for n, q in model.named_parameters()}
        if a.method == 'lwf':
            teacher = copy.deepcopy(model).eval()
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        amp = dev.type == 'cuda'
        scaler = torch.amp.GradScaler('cuda', enabled=amp)
        model.train()
        for step in range(a.steps):
            images, sem, edge, _ = next(new_it)
            if old_it is not None:
                oi, osem, oedge, _ = next(old_it)
                images, sem, edge = torch.cat([images, oi]), torch.cat([sem, osem]), torch.cat([edge, oedge])
            images, sem, edge = images.to(dev), sem.to(dev), edge.to(dev)
            with torch.autocast(device_type=dev.type, enabled=amp):
                out = model(images)
            out_seg, out_edge = out[0].float(), out[1].float()
            loss, _ = criterion(out_seg, out_edge, sem, edge)
            if fisher is not None:
                loss = loss + a.ewc_lambda * sum((fisher[n] * (q - anchor[n]) ** 2).sum()
                                                 for n, q in model.named_parameters() if n in fisher) / 2
            if teacher is not None:
                with torch.no_grad(), torch.autocast(device_type=dev.type, enabled=amp):
                    t_out = teacher(images)
                t_seg, t_edge = t_out[0].float(), t_out[1].float()
                T = a.lwf_temp
                kd = F.kl_div(F.log_softmax(out_seg / T, 1), F.softmax(t_seg / T, 1), reduction='batchmean') * T * T
                kd = kd / (images.shape[-1] * images.shape[-2])   # per pixel, like the CE term
                kd_edge = F.binary_cross_entropy_with_logits(out_edge, torch.sigmoid(t_edge))
                loss = loss + a.lwf_alpha * (kd + kd_edge)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if step % 100 == 0:
                print(f'  step {step}/{a.steps} loss {loss.item():.4f}', flush=True)
        model.eval()

    res = {'source': a.source, 'k': a.k, 'method': a.method if a.k else 'none', 'seed': a.seed, 'base': a.base,
           'base_weights': weights, 'steps': a.steps, 'lr': a.lr, 'ewc_lambda': a.ewc_lambda, 'lwf_alpha': a.lwf_alpha,
           'params': params}
    res['new'] = evaluate_counts(model, TXLPBCDataset(ROOT, 'test', eval_transform(256), include_sources=[a.source]), params, dev)
    res['old'] = evaluate_counts(model, TXLPBCDataset(ROOT, 'test', eval_transform(256), exclude_sources=[a.source]), params, dev)
    res['seconds'] = round(time.time() - t0)
    json.dump(res, open(out_path, 'w'), indent=1)
    print(f"{a.source} {res['method']} k={a.k} seed={a.seed}: new RBC {res['new']['RBC']['mae']:.3f} | "
          f"old RBC {res['old']['RBC']['mae']:.3f} | {res['seconds']} s -> {out_path}")


if __name__ == '__main__':
    main()
