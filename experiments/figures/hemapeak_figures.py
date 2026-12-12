"""Figures for the proposed architecture (HemaPeak). Called by revised_figures.py --hemapeak.

  hemapeak_qualitative.jpg  one test image per source: input with box centres, and HemaPeak's output
                            (class mask, one circle of the predicted diameter per counted cell)
  hemapeak_vs_eaunet.jpg    BCDD and BCCD test images: EAU-Net watershed instances against HemaPeak cells
  ladder_bars.png           test RBC error of each step from EAU-Net + centres to HemaPeak
"""
import json
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.figures.eval2_figures import INK, INK2, PAL, caption, count_lab, gt_rbc, hstack, overlay, vstack
from models.hemapeak.evaluate import predict_all
from models.hemapeak.model import load
from models.v8_EAU_Net.centres import find_peaks
from models.v8_EAU_Net.dataset import TXLPBCDataset, eval_transform
from models.v8_EAU_Net.evaluate import build_model
from models.v8_EAU_Net.pseudo_masks import read_yolo_boxes

ROOT = 'data/TXL-PBC_Dataset/TXL-PBC'
S = 256
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
FINAL = 'checkpoints/proposal/F_full'
CLS_BGR = {0: (60, 60, 230), 1: (230, 120, 40), 2: (40, 170, 40)}    # RBC red, WBC blue, PLT green


def hemapeak_cells(model, params, image):
    seg, cen, size = predict_all(model, image[None].to(DEV), 8)
    pred = seg[0].argmax(0).cpu().numpy()
    cen, size = cen[0].cpu().numpy(), size[0].cpu().numpy()
    cells = []
    for k, name in enumerate(('RBC', 'WBC', 'Platelet')):
        p = params[name]
        for y, x in find_peaks(cen[k], p['thresh'], p['kernel'], pred == k + 1 if p['in_mask'] else None):
            cells.append((k, int(x), int(y), float(np.exp(size[k, y, x]))))
    return pred, cells


def draw_cells(img, pred, cells, scale=2):
    out = img.copy()
    for cid, col in ((1, CLS_BGR[0]), (2, CLS_BGR[1]), (3, CLS_BGR[2])):
        m = pred == cid
        out[m] = (0.7 * out[m] + 0.3 * np.array(col)).astype(np.uint8)
    out = cv2.resize(out, (S * scale, S * scale), interpolation=cv2.INTER_LINEAR)
    for k, x, y, d in cells:
        cv2.circle(out, (x * scale, y * scale), max(2, int(d * scale / 2)), CLS_BGR[k], 2, cv2.LINE_AA)
        cv2.drawMarker(out, (x * scale, y * scale), (255, 255, 255), cv2.MARKER_CROSS, 8, 2)
    return out


def caption_big(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (255, 255, 255), -1)
    cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
    return img


def gt_centres(path, img):
    sp = os.path.basename(os.path.dirname(path))
    lab = os.path.join(ROOT, 'labels', sp, os.path.splitext(os.path.basename(path))[0] + '.txt')
    h0, w0 = cv2.imread(path).shape[:2]
    out = cv2.resize(img, (2 * S, 2 * S))
    for c, xc, yc, bw, bh in read_yolo_boxes(lab, w0, h0):
        x, y = int(xc * 2 * S / w0), int(yc * 2 * S / h0)
        cv2.circle(out, (x, y), 4, CLS_BGR[int(c) - 1] if 1 <= int(c) <= 3 else (0, 0, 0), -1, cv2.LINE_AA)
    return out


def qualitative(out_dir):
    model, _ = load(f'{FINAL}/best.pth', DEV)
    params = json.load(open(f'{FINAL}/eval_test.json'))['params']
    rows = []
    for src in ['BCCD', 'BCDD', 'PBC', 'Raabin-WBC']:
        ds = TXLPBCDataset(ROOT, 'test', eval_transform(S), include_sources=[src])
        # a representative test image: has a white cell, red-cell count at the 75th percentile of the source
        cand = [i for i in range(len(ds)) if ds[i][3][1].item() > 0] or list(range(len(ds)))
        cand.sort(key=lambda i: gt_rbc(ds.images[i]))
        pick = cand[int(0.75 * (len(cand) - 1))]
        path = ds.images[pick]
        img = cv2.resize(cv2.imread(path), (S, S))
        pred, cells = hemapeak_cells(model, params, ds[pick][0])
        gt = ds[pick][3].tolist()
        n = [sum(1 for c in cells if c[0] == k) for k in range(3)]
        left = caption_big(gt_centres(path, img), f'{src}: boxes RBC {gt[0]}, WBC {gt[1]}, PLT {gt[2]}')
        right = caption_big(draw_cells(img, pred, cells), f'HemaPeak: RBC {n[0]}, WBC {n[1]}, PLT {n[2]}')
        rows.append((left, right))
    cv2.imwrite(os.path.join(out_dir, 'hemapeak_qualitative.jpg'), vstack([hstack(list(r)) for r in rows]),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    # slide version: sources side by side, boxes on top, HemaPeak below
    cv2.imwrite(os.path.join(out_dir, 'hemapeak_qualitative_wide.jpg'),
                vstack([hstack([r[0] for r in rows]), hstack([r[1] for r in rows])]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def versus(out_dir):
    eau = build_model('v8', 'checkpoints/v8/final.pth', DEV)
    eau_p = json.load(open('checkpoints/v8/eval_test_final_ci.json'))['params']['RBC']
    model, _ = load(f'{FINAL}/best.pth', DEV)
    params = json.load(open(f'{FINAL}/eval_test.json'))['params']
    rows = []
    for src in ['BCDD', 'BCCD']:
        ds = TXLPBCDataset(ROOT, 'test', eval_transform(S), include_sources=[src])
        # a typical case, not the extreme one: among images where EAU-Net over-counts (its usual error on these
        # sources), take the one whose over-count is the median of those images
        # restricted to images that contain a white cell, and a platelet if the source has any (BCDD's test images
        # have none), and in which HemaPeak finds them, so that every class is shown
        need_plt = any(ds[i][3][2].item() > 0 for i in range(len(ds)))
        cases = []
        for i, path in enumerate(ds.images):
            gt = ds[i][3].tolist()
            if gt[1] == 0 or (need_plt and gt[2] == 0):
                continue
            g = gt_rbc(path)
            n_e, lab = count_lab(eau, eau_p, ds, i)
            pred, cells = hemapeak_cells(model, params, ds[i][0])
            n = [sum(1 for c in cells if c[0] == k) for k in range(3)]
            if n[1] > 0 and (n[2] > 0 or not need_plt):
                cases.append((n_e - g, -g, path, gt, n_e, lab, pred, cells, n))
        # prefer EAU-Net over-counts; if none qualify, take the median EAU-Net error among the candidates
        cases = [c for c in cases if c[0] > 0] or sorted(cases, key=lambda c: abs(c[0]))
        cases.sort(key=lambda c: (c[0], c[1]))
        pick = cases[len(cases) // 2][2:]
        print(src, 'over-count cases with WBC+PLT', len(cases), 'of', len(ds), 'picked', pick[1], pick[2], pick[6])
        path, gt, n_e, lab, pred, cells, n = pick
        img = cv2.resize(cv2.imread(path), (S, S))
        rows.append(hstack([caption_big(gt_centres(path, img), f'{src}: boxes RBC {gt[0]}, WBC {gt[1]}, PLT {gt[2]}'),
                            caption_big(cv2.resize(overlay(img, lab), (2 * S, 2 * S), interpolation=cv2.INTER_NEAREST),
                                        f'EAU-Net watershed: RBC {n_e}'),
                            caption_big(draw_cells(img, pred, cells), f'HemaPeak: RBC {n[0]}, WBC {n[1]}, PLT {n[2]}')]))
    cv2.imwrite(os.path.join(out_dir, 'hemapeak_vs_eaunet.jpg'), vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def ladder(out_dir):
    steps = [('A', 'EAU-Net\n+ centres', 'checkpoints/v8_centre/eval_test.json'),
             ('B', '- AWARE\n- attention', 'checkpoints/proposal/B_noaware_noatt/eval_test.json'),
             ('C', 'half width', 'checkpoints/proposal/C_w32/eval_test.json'),
             ('D', 'no edge aid', 'checkpoints/proposal/D_w32_noedge/eval_test.json'),
             ('E', '+ size head', 'checkpoints/proposal/E_size/eval_test.json'),
             ('F', '+ colour aug.\n= HemaPeak', f'{FINAL}/eval_test.json')]
    vals = [(f'{k}: {lbl}', json.load(open(p))['classes']['RBC']) for k, lbl, p in steps if os.path.exists(p)]
    fig, ax = plt.subplots(figsize=(7.4, 2.9), dpi=200)
    x = np.arange(len(vals))
    mae = [v['count_mae'] for _, v in vals]
    lo = [v['count_mae'] - v['count_mae_ci95'][0] for _, v in vals]
    hi = [v['count_mae_ci95'][1] - v['count_mae'] for _, v in vals]
    ax.bar(x, mae, 0.6, color=[PAL[0]] * (len(vals) - 1) + [PAL[1]], edgecolor='white')
    ax.errorbar(x, mae, yerr=[lo, hi], fmt='none', ecolor=INK2, elinewidth=1, capsize=3)
    for xi, m in zip(x, mae):
        ax.text(xi + 0.32, m + 0.02, f'{m:.2f}', fontsize=7, color=INK2, va='bottom')
    ax.set_xticks(x, [n for n, _ in vals], fontsize=7, color=INK)
    ax.set_ylabel('RBC count error per image', fontsize=8, color=INK)
    ax.set_title('From EAU-Net + centres to HemaPeak, one change per step (seed 42, 95% CI)', fontsize=9, color=INK, loc='left')
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#c8ccd2')
    ax.tick_params(colors=INK2, labelsize=7)
    ax.yaxis.grid(True, color='#eceef1', linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'ladder_bars.png'))
    plt.close(fig)


def main(out_dir):
    ladder(out_dir)
    if os.path.exists(f'{FINAL}/eval_test.json'):
        qualitative(out_dir)
        versus(out_dir)
    print('hemapeak figures done')
