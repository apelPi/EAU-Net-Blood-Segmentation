"""Presentation figures for EAU-Net v8 (writes PNGs to docs/figures/).

    python -m experiments.figures.make_figures
"""
import csv
import glob
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from models.v8_EAU_Net.counting import CLASS_MAPPING, DEFAULT_PARAMS, count_instances
from models.v8_EAU_Net.dataset import eval_transform, image_sources
from models.v8_EAU_Net.evaluate import build_model
from models.v8_EAU_Net.inference import predict
from models.v8_EAU_Net.pseudo_masks import count_boxes

DATA = 'data/TXL-PBC_Dataset/TXL-PBC'
OUT = 'docs/figures'
COLORS = {1: (220, 50, 50), 2: (50, 100, 235), 3: (30, 170, 70)}
plt.rcParams.update({'font.size': 11, 'axes.titlesize': 12})


def run(model, img_path, device):
    rgb = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(eval_transform(256)(image=rgb)['image'].transpose(2, 0, 1)).float()[None].to(device)
    seg, edge = predict(model, x, tta=8)
    return cv2.resize(rgb, (256, 256)), seg.argmax(1)[0].cpu().numpy(), edge[0, 0].cpu().numpy()


def overlay_instances(rgb, pred, edge, params):
    out, counts = rgb.copy(), {}
    for cid, name in CLASS_MAPPING.items():
        n, labels = count_instances(pred == cid, edge, return_labels=True, **params[name])
        counts[name] = n
        for k in range(1, labels.max() + 1):
            m = (labels == k).astype(np.uint8)
            if m.sum() == 0:
                continue
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, cnts, -1, COLORS[cid], 1)
    return out, counts


def qualitative(model, device):
    src = image_sources(DATA)
    picks = {}
    for p in sorted(glob.glob(os.path.join(DATA, 'images', 'test', '*'))):
        s = src.get(os.path.basename(p))
        gt = count_boxes(os.path.join(DATA, 'labels', 'test', os.path.splitext(os.path.basename(p))[0] + '.txt'))
        if s not in picks or gt['RBC'] > picks[s][1]['RBC']:
            picks[s] = (p, gt)
    rows = [picks[s] for s in ['BCDD', 'BCCD', 'PBC'] if s in picks]
    fig, axes = plt.subplots(len(rows), 3, figsize=(12, 4.1 * len(rows)))
    for ax_row, (p, gt), s in zip(axes, rows, ['BCDD', 'BCCD', 'PBC']):
        rgb, pred, edge = run(model, p, device)
        ov, n = overlay_instances(rgb, pred, edge, DEFAULT_PARAMS)
        ax_row[0].imshow(rgb); ax_row[0].set_title(f'Input ({s} source)')
        ax_row[1].imshow(edge, cmap='magma', vmin=0, vmax=1); ax_row[1].set_title('Predicted edge probability')
        ax_row[2].imshow(ov)
        ax_row[2].set_title(f"Instances  RBC {n['RBC']}/{gt['RBC']}  WBC {n['WBC']}/{gt['WBC']}  PLT {n['Platelet']}/{gt['Platelet']}",
                            fontsize=10)
        for a in ax_row:
            a.axis('off')
    fig.text(0.5, 0.005, 'Counts shown as predicted / annotated. Red = RBC, blue = WBC, green = platelet.', ha='center', fontsize=10)
    plt.tight_layout(rect=(0, 0.015, 1, 1))
    plt.savefig(os.path.join(OUT, 'qualitative_v8.png'), dpi=140)
    plt.close()
    return rows


def fragment_filter(model, device):
    """Before/after the per-class minimum-area filter on the image where it matters most."""
    best = None
    for p in sorted(glob.glob(os.path.join(DATA, 'images', 'test', '*')))[:126]:
        rgb, pred, edge = run(model, p, device)
        gt = count_boxes(os.path.join(DATA, 'labels', 'test', os.path.splitext(os.path.basename(p))[0] + '.txt'))['RBC']
        before = count_instances(pred == 1, edge, edge_thresh=0.5, peak_frac=0.5, min_area=8)
        after = count_instances(pred == 1, edge, **DEFAULT_PARAMS['RBC'])
        gain = abs(before - gt) - abs(after - gt)
        if best is None or gain > best[0]:
            best = (gain, rgb, pred, edge, gt)
    _, rgb, pred, edge, gt = best
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    for ax, params, title in [(axes[0], dict(edge_thresh=0.5, peak_frac=0.5, min_area=8), 'Before: every fragment counted'),
                              (axes[1], DEFAULT_PARAMS['RBC'], 'After: per-class minimum area')]:
        n, labels = count_instances(pred == 1, edge, return_labels=True, **params)
        ov = rgb.copy()
        rng = np.random.default_rng(1)
        for k in range(1, labels.max() + 1):
            m = labels == k
            if m.any():
                ov[m] = (0.45 * ov[m] + 0.55 * rng.integers(60, 255, 3)).astype(np.uint8)
        ax.imshow(ov); ax.set_title(f'{title}\nRBC count {n} (annotated {gt})'); ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'fragment_filter.png'), dpi=140)
    plt.close()


def curves():
    rows = list(csv.DictReader(open('checkpoints/v8/log.csv')))
    ep = [int(r['epoch']) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(ep, [float(r['train_loss']) for r in rows], label='train')
    axes[0].plot(ep, [float(r['val_loss']) for r in rows], label='val')
    axes[0].set_xlabel('epoch'); axes[0].set_ylabel('loss (CE + Dice + edge)'); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].plot(ep, [float(r['val_mDice']) for r in rows], color='tab:green')
    axes[1].set_xlabel('epoch'); axes[1].set_ylabel('val mDice (foreground)'); axes[1].grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'training_curves.png'), dpi=140)
    plt.close()


def main():
    os.makedirs(OUT, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_model('v8', 'checkpoints/v8/final.pth', device)
    qualitative(model, device)
    fragment_filter(model, device)
    curves()
    print('figures ->', OUT, os.listdir(OUT))


if __name__ == '__main__':
    main()
