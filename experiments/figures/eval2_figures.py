"""Figures for the Evaluation 2 slides (visual evidence for each experiment).

    python -m experiments.figures.eval2_figures

Writes to report/EAUNet_Slides/figures/:
  sources.jpg           one test image per TXL-PBC source (stain and crowding differ)
  unseen_example.jpg    a Raabin-WBC and a BCCD test image counted by the seen, unseen and
                        colour-augmented models
  cellpose_example.jpg  one test image: Cellpose-SAM instances vs EAU-Net instances
  rq2_bars.png, fixes_bars.png, continual_bars.png   charts of the result tables
"""
import json
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from models.v8_EAU_Net.counting import count_instances
from models.v8_EAU_Net.dataset import TXLPBCDataset, eval_transform
from models.v8_EAU_Net.evaluate import build_model
from models.v8_EAU_Net.inference import predict
from models.v8_EAU_Net.pseudo_masks import count_boxes

ROOT = 'data/TXL-PBC_Dataset/TXL-PBC'
OUT = 'report/EAUNet_Slides/figures'
S = 256
PAL = ['#257de0', '#f47230', '#00b894', '#f2a600']   # validated default categorical order
INK, INK2 = '#1f2430', '#5b6270'
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def gt_rbc(path):
    sp = os.path.basename(os.path.dirname(path))
    return count_boxes(os.path.join(ROOT, 'labels', sp, os.path.splitext(os.path.basename(path))[0] + '.txt'))['RBC']


def overlay(img, lab):
    out = img.copy()
    for k in np.unique(lab):
        if k > 0:
            c = np.random.default_rng(int(k) * 7919).integers(40, 255, 3)
            m = lab == k
            out[m] = (0.45 * out[m] + 0.55 * c).astype(np.uint8)
            cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(out, cnt, -1, (255, 255, 255), 1)
    return out


def caption(img, text, scale=2):
    img = cv2.resize(img, (img.shape[1] * scale, img.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (255, 255, 255), -1)
    cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
    return img


def hstack(tiles, gap=6):
    sep = np.full((tiles[0].shape[0], gap, 3), 255, np.uint8)
    return np.hstack([x for t in tiles for x in (t, sep)][:-1])


def vstack(rows, gap=6):
    w = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
    sep = np.full((gap, w, 3), 255, np.uint8)
    return np.vstack([x for r in rows for x in (r, sep)][:-1])


def count_lab(model, prm, ds, i):
    seg, edge = predict(model, ds[i][0][None].to(DEV), tta=8)
    fg = seg.argmax(1)[0].cpu().numpy() == 1
    return count_instances(fg, edge[0, 0].cpu().numpy(), **prm, return_labels=True)


def sources_figure():
    tiles = []
    for src in ['BCCD', 'BCDD', 'PBC', 'Raabin-WBC']:
        ds = TXLPBCDataset(ROOT, 'test', eval_transform(S), include_sources=[src])
        p = ds.images[len(ds.images) // 2]
        tiles.append(caption(cv2.resize(cv2.imread(p), (S, S)), f'{src} ({gt_rbc(p)} RBCs)', 1))
    cv2.imwrite(os.path.join(OUT, 'sources.jpg'), hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])


def unseen_figure():
    rows = []
    for src, t in [('Raabin-WBC', 'RaabinWBC'), ('BCCD', 'BCCD')]:
        seen_p = json.load(open(f'checkpoints/v8/eval_{t}_all_seen.json' if src != 'BCCD'
                                else 'checkpoints/v8/eval_bccd_all_seen.json'))['params']['RBC']
        un_w, un_e = (('checkpoints/v8_loso_bccd/best.pth', 'checkpoints/v8_loso_bccd/eval_bccd_unseen.json') if src == 'BCCD'
                      else (f'checkpoints/loso_{t}/best.pth', f'checkpoints/loso_{t}/eval_unseen.json'))
        models = [('seen', build_model('v8', 'checkpoints/v8/final.pth', DEV), seen_p),
                  ('unseen', build_model('v8', un_w, DEV), json.load(open(un_e))['params']['RBC']),
                  ('unseen + colour aug', build_model('v8', f'checkpoints/loso_coloraug_{t}/best.pth', DEV),
                   json.load(open(f'checkpoints/loso_coloraug_{t}/eval_unseen.json'))['params']['RBC'])]
        ds = TXLPBCDataset(ROOT, 'test', eval_transform(S), include_sources=[src])
        best, pick = -1, None
        for i, p in enumerate(ds.images):           # image where unseen errs most and colour aug helps (or not)
            g = gt_rbc(p)
            res = [count_lab(m, prm, ds, i) for _, m, prm in models]
            e = [abs(n - g) for n, _ in res]
            score = (e[1] - e[2]) if src == 'Raabin-WBC' else (e[1] + e[2] - e[0])
            if score > best:
                best, pick = score, (p, g, res)
        p, g, res = pick
        img = cv2.resize(cv2.imread(p), (S, S))
        tiles = [caption(img, f'{src}: {g} RBC boxes')]
        tiles += [caption(overlay(img, lab), f'{name}: {n}') for (name, _, _), (n, lab) in zip(models, res)]
        rows.append(hstack(tiles))
    cv2.imwrite(os.path.join(OUT, 'unseen_example.jpg'), vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def cellpose_figure():
    cp = json.load(open('checkpoints/cellpose/eval_test.json'))['targets']['RBC']
    eau = json.load(open('checkpoints/v8/eval_test_final_ci.json'))
    ds = TXLPBCDataset(ROOT, 'test', eval_transform(S))
    ec, ee = np.array(cp['per_image_error']), np.array(eau['classes']['RBC']['per_image_error'])
    # A typical image, not the extreme: Cellpose misses 2-4 cells (its usual bias is -1.5)
    cand = np.where((ec <= -3) & (ec >= -5))[0]
    i = int(cand[np.argmin(np.abs(ee[cand]))])
    p = ds.images[i]
    g = gt_rbc(p)
    d = f"checkpoints/cellpose/test/d{cp['diameter'] or 'auto'}"
    m = np.load(os.path.join(d, os.path.basename(p) + '.npz'))['m']
    m = cv2.resize(m.astype(np.int32).astype(np.float32), (S, S), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    n_e, lab = count_lab(build_model('v8', 'checkpoints/v8/final.pth', DEV), eau['params']['RBC'], ds, i)
    img = cv2.resize(cv2.imread(p), (S, S))
    tiles = [caption(img, f'test image: {g} RBC boxes'),
             caption(overlay(img, m), f'Cellpose-SAM: {g + int(ec[i])} RBCs'),
             caption(overlay(img, lab), f'EAU-Net: {n_e} RBCs')]
    cv2.imwrite(os.path.join(OUT, 'cellpose_example.jpg'), hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])


def bars(path, groups, series, values, ylabel, title, figsize=(7.2, 3.0), ann=True):
    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(groups))
    for j, (name, col) in enumerate(zip(series, PAL)):
        v = [row[j] for row in values]
        b = ax.bar(x + (j - (n - 1) / 2) * w, v, w * 0.9, color=col, label=name, edgecolor='white', linewidth=1)
        if ann:
            for rect, val in zip(b, v):
                ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.05, f'{val:.2f}', ha='center',
                        va='bottom', fontsize=6.5, color=INK2)
    ax.set_xticks(x, groups, fontsize=9, color=INK)
    ax.set_ylabel(ylabel, fontsize=9, color=INK)
    ax.set_title(title, fontsize=10, color=INK, loc='left')
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#c8ccd2')
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color='#eceef1', linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=n, loc='upper right')
    ax.set_ylim(0, max(max(r) for r in values) * 1.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def charts():
    src = ['BCCD', 'BCDD', 'PBC', 'Raabin-WBC']
    bars(os.path.join(OUT, 'rq2_bars.png'), src, ['Seen', 'Unseen', '+ Reinhard', '+ Colour aug.'],
         [[2.61, 4.17, 4.83, 4.67], [3.57, 2.07, 1.43, 1.00], [0.96, 0.96, 1.20, 1.06], [0.59, 2.16, 1.02, 0.75]],
         'RBC count error per image', 'Unseen source: test images of each source (lower is better)')
    bars(os.path.join(OUT, 'fixes_bars.png'), src + ['Test, 3 seeds'],
         ['Current', 'Outer-outline labels', 'Lens merge', 'Learned centres'],
         [[1.33, 1.40, 1.29, 1.06], [2.29, 1.82, 1.75, 0.57], [0.78, 0.91, 0.70, 0.50], [0.72, 0.72, 0.66, 0.41],
          [1.03, 1.27, 1.00, 0.77]],
         'RBC count error per image', 'Over-count fixes (lower is better)', figsize=(7.6, 3.0))
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.9), dpi=200)
    for ax, (title, series, vals) in zip(axs, [
            ('New source: error after adapting with 5 images', ['Unadapted', 'Fine-tune', 'Replay'],
             [[4.17, 2.09, 1.28], [2.07, 3.02, 2.24], [0.96, 1.17, 1.29], [2.16, 1.28, 0.77]]),
            ('Earlier sources: forgetting (rise in error)', ['Fine-tune', 'Replay'],
             [[1.22, 0.00], [1.18, 0.15], [0.47, 0.06], [1.96, 0.08]])]):
        n = len(series)
        w = 0.8 / n
        x = np.arange(4)
        cols = PAL[:3] if n == 3 else [PAL[1], PAL[2]]
        for j, (name, col) in enumerate(zip(series, cols)):
            v = [r[j] for r in vals]
            b = ax.bar(x + (j - (n - 1) / 2) * w, v, w * 0.9, color=col, label=name, edgecolor='white', linewidth=1)
            for rect, val in zip(b, v):
                ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.04, f'{val:.2f}', ha='center',
                        va='bottom', fontsize=6, color=INK2)
        ax.set_xticks(x, src, fontsize=8, color=INK)
        ax.set_title(title, fontsize=8.5, color=INK, loc='left')
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color('#c8ccd2')
        ax.tick_params(colors=INK2, labelsize=7)
        ax.yaxis.grid(True, color='#eceef1', linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=7, loc='upper right')
        ax.set_ylim(0, 4.9 if n == 3 else 2.4)
    axs[0].set_ylabel('RBC count error per image', fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'continual_bars.png'))
    plt.close(fig)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    charts()
    sources_figure()
    cellpose_figure()
    unseen_figure()
    print('done')
