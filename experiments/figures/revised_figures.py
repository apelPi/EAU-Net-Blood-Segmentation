"""Figures for the revised report (one qualitative visual per experiment where one can be shown).

    python -m experiments.figures.revised_figures            # experiment figures
    python -m experiments.figures.revised_figures --hemapeak # proposed-architecture figures (after training)

Writes to report/MTP_Report_E2_revised/figures/.
"""
import argparse
import json
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.figures.eval2_figures import INK, INK2, PAL, caption, count_lab, gt_rbc, hstack, overlay, vstack
from models.v8_EAU_Net.dataset import TXLPBCDataset, eval_transform
from models.v8_EAU_Net.evaluate import build_model

ROOT = 'data/TXL-PBC_Dataset/TXL-PBC'
OUT = 'report/MTP_Report_E2_revised/figures'
S = 256
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def rbc_params(path):
    return json.load(open(path))['params']['RBC']


def count_lab_e(model, prm, ds, i):
    """count_lab, but a model trained without the edge loss is counted without its (untrained) edge map,
    as in its evaluation."""
    from models.v8_EAU_Net.counting import count_instances
    from models.v8_EAU_Net.inference import predict
    seg, edge = predict(model, ds[i][0][None].to(DEV), tta=8)
    fg = seg.argmax(1)[0].cpu().numpy() == 1
    e = None if getattr(model, 'no_edges', False) else edge[0, 0].cpu().numpy()
    return count_instances(fg, e, **prm, return_labels=True)


def pick_and_draw(models, src=None, name='', choose='spread'):
    """Draws one test image counted by each (label, model, params). choose='spread' picks the image where
    the first model errs most and the last one least (a typical failure the last one fixes)."""
    ds = TXLPBCDataset(ROOT, 'test', eval_transform(S), include_sources=[src] if src else None)
    best, pick = -1e9, None
    for i, p in enumerate(ds.images):
        g = gt_rbc(p)
        if g < 8:
            continue
        res = [count_lab_e(m, prm, ds, i) for _, m, prm in models]
        e = [abs(n - g) for n, _ in res]
        score = e[0] - 2 * e[-1]
        if score > best:
            best, pick = score, (p, g, res)
    p, g, res = pick
    img = cv2.resize(cv2.imread(p), (S, S))
    tiles = [caption(img, f'{name}{g} RBC boxes')]
    tiles += [caption(overlay(img, lab), f'{lbl}: {n}') for (lbl, _, _), (n, lab) in zip(models, res)]
    return hstack(tiles)


def edge_ablation():
    noedge = build_model('v8', 'checkpoints/v8_noedge/best.pth', DEV)
    noedge.no_edges = True
    models = [('no edge loss', noedge,
               rbc_params('checkpoints/v8_noedge/eval_test.json')),
              ('with edge loss', build_model('v8', 'checkpoints/v8/final.pth', DEV),
               rbc_params('checkpoints/v8/eval_test_final_ci.json'))]
    rows = [pick_and_draw(models, src, f'{src}: ') for src in ('BCCD', 'PBC')]
    cv2.imwrite(os.path.join(OUT, 'edge_ablation.jpg'), vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def sam_trained():
    """Class masks of the ellipse-trained and the SAM-trained model on one crowded test image."""
    from models.v8_EAU_Net.inference import predict
    ell = build_model('v8', 'checkpoints/v8/final.pth', DEV)
    sam = build_model('v8', 'checkpoints/v8_sam/best.pth', DEV)
    ds = TXLPBCDataset(ROOT, 'test', eval_transform(S), include_sources=['BCCD'])
    ds_sam = TXLPBCDataset(ROOT, 'test', eval_transform(S), include_sources=['BCCD'], mask_set='pseudo_masks_v8_sam')
    i = int(np.argmax([gt_rbc(p) for p in ds.images]))
    img = cv2.resize(cv2.imread(ds.images[i]), (S, S))

    def rbc_overlay(mask):
        out = img.copy()
        m = mask == 1
        out[m] = (0.5 * out[m] + 0.5 * np.array([60, 60, 230])).astype(np.uint8)
        cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cnt, -1, (255, 255, 255), 1)
        return out
    tiles = [caption(img, 'input'),
             caption(rbc_overlay(ds[i][1].numpy()), 'ellipse target'),
             caption(rbc_overlay(ds_sam[i][1].numpy()), 'SAM target')]
    for lbl, m in (('ellipse-trained', ell), ('SAM-trained', sam)):
        seg, _ = predict(m, ds[i][0][None].to(DEV), tta=8)
        tiles.append(caption(rbc_overlay(seg.argmax(1)[0].cpu().numpy()), lbl))
    cv2.imwrite(os.path.join(OUT, 'sam_trained.jpg'), vstack([hstack(tiles[:3]), hstack(tiles[3:])]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


def style(ax, title):
    ax.set_title(title, fontsize=9, color=INK, loc='left')
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#c8ccd2')
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color='#eceef1', linewidth=0.8)
    ax.set_axisbelow(True)


def rq2_three_seeds():
    """Unseen-source table with three seeds: mean bar, one dot per seed."""
    def g(p):
        return json.load(open(p))['classes']['RBC']['count_mae']
    src = ['BCCD', 'BCDD', 'PBC', 'RaabinWBC']
    series = [('Seen', lambda s, k: g(f'checkpoints/loso_test_only/{s}_seen.json') if k == 0
               else g(f'checkpoints/v8_seed{k}/eval_{s}_test_seen.json')),
              ('Unseen', lambda s, k: g(f'checkpoints/loso_test_only/{s}_unseen.json') if k == 0
               else g(f'checkpoints/loso_{s}_seed{k}/eval_test_unseen.json')),
              ('+ Reinhard', lambda s, k: g(f'checkpoints/loso_test_only/{s}_unseen_Reinhard.json') if k == 0
               else g(f'checkpoints/loso_reinhard_{s}_seed{k}/eval_test_unseen.json')),
              ('+ Colour aug.', lambda s, k: g(f'checkpoints/loso_test_only/{s}_unseen_colouraug.json') if k == 0
               else g(f'checkpoints/loso_coloraug_{s}_seed{k}/eval_test_unseen.json'))]
    vals = {name: np.array([[f(s, k) for k in (0, 1, 2)] for s in src]) for name, f in series}
    json.dump({n: v.tolist() for n, v in vals.items()}, open(os.path.join(OUT, 'rq2_three_seeds.json'), 'w'), indent=1)
    fig, ax = plt.subplots(figsize=(7.4, 3.0), dpi=200)
    w = 0.2
    for j, ((name, _), col) in enumerate(zip(series, PAL)):
        v = vals[name]
        x = np.arange(4) + (j - 1.5) * w
        ax.bar(x, v.mean(1), w * 0.9, color=col, label=name, edgecolor='white', linewidth=1)
        for xi, row in zip(x, v):
            ax.scatter([xi] * 3, row, s=7, color=INK, zorder=3, linewidths=0)
            ax.text(xi, row.max() + 0.08, f'{row.mean():.2f}', ha='center', va='bottom', fontsize=6, color=INK2)
    ax.set_xticks(np.arange(4), ['BCCD', 'BCDD', 'PBC', 'Raabin-WBC'], fontsize=9, color=INK)
    ax.set_ylabel('RBC count error per image', fontsize=8.5, color=INK)
    style(ax, 'Unseen source, three seeds: bar = mean, dots = seeds (lower is better)')
    ax.legend(frameon=False, fontsize=7.5, ncol=4, loc='upper right')
    ax.set_ylim(0, 7.2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'rq2_three_seeds.png'))
    plt.close(fig)
    return vals


def copy_existing():
    import shutil
    for d, names in [('report/EAUNet_Report_E2/figures', None), ('report/EAUNet_Slides/figures',
                      ['sources.jpg', 'unseen_example.jpg', 'cellpose_example.jpg', 'continual_bars.png', 'fixes_bars.png'])]:
        for f in names or os.listdir(d):
            shutil.copy(os.path.join(d, f), os.path.join(OUT, f))


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('--hemapeak', action='store_true')
    args = a.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.hemapeak:
        from experiments.figures.hemapeak_figures import main as hp_main
        hp_main(OUT)
    else:
        copy_existing()
        print(rq2_three_seeds())
        edge_ablation()
        sam_trained()
        print('done')
