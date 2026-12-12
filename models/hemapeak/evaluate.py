"""Evaluate HemaPeak with the shared protocol, then add what only HemaPeak outputs.

    python -m models.hemapeak.evaluate --weights checkpoints/proposal/F_full/best.pth
    python -m models.hemapeak.evaluate --weights ... --tune-exclude-source BCCD --split test --source BCCD --out ...

1. Counting: the same code as every earlier model (models/v8_EAU_Net/evaluate.py, --counter centre):
   peak threshold, window and mask condition tuned per class on val, test scored once, 8-fold TTA.
2. Extras (written into the same JSON under 'hemapeak'), on the reported split:
   * centre detection: predicted peaks matched one-to-one to box centres within half a cell diameter
     -> precision, recall, F1 per class;
   * diameter error of matched cells: |predicted / box diameter - 1|, median and mean;
   * review flag: per image, the number of red-cell peaks within 0.15 of the threshold (uncertain
     peaks); how well it ranks the images with a count error above 2;
   * size and speed: deployed parameters, ms per image with and without TTA.
"""
import json
import sys
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

import models.v8_EAU_Net.evaluate as ev
from models.v8_EAU_Net.centres import peak_table
from models.v8_EAU_Net.dataset import TXLPBCDataset, eval_transform
from models.v8_EAU_Net.inference import _d4_ops
from models.v8_EAU_Net.pseudo_masks import read_yolo_boxes

from .model import load

NAMES = ('RBC', 'WBC', 'Platelet')


@torch.no_grad()
def predict_all(model, images, tta=8):
    """TTA-averaged class probabilities, centre heatmaps and log-diameters (B, ., H, W)."""
    seg = cen = size = 0
    ops = _d4_ops(tta)
    for fwd, inv in ops:
        s, _, c, z = model(fwd(images))
        seg, cen, size = seg + inv(torch.softmax(s, 1)), cen + inv(torch.sigmoid(c)), size + inv(z.float())
    return seg / len(ops), cen / len(ops), size / len(ops)


def match(pred_yx, gt_yx, radius):
    """One-to-one matching of predicted to true centres within radius (per true cell). Returns pairs."""
    if len(pred_yx) == 0 or len(gt_yx) == 0:
        return []
    d = np.linalg.norm(pred_yx[:, None, :] - gt_yx[None, :, :], axis=2)
    cost = np.where(d <= radius[None, :], d, 1e6)
    r, c = linear_sum_assignment(cost)
    return [(i, j) for i, j in zip(r, c) if cost[i, j] < 1e6]


def extras(weights, res, data_root, split, source=None, img_size=256):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, _ = load(weights, device)
    params = res['params']
    ds = TXLPBCDataset(data_root, split.split(','), eval_transform(img_size), include_sources=source)
    tp = np.zeros(3), np.zeros(3), np.zeros(3)   # matched, predicted, true
    size_err = [[], [], []]
    uncertain, abs_err = [], []
    for idx in range(len(ds)):
        image = ds[idx][0][None].to(device)
        seg, cen, size = predict_all(model, image)
        pred = seg[0].argmax(0).cpu().numpy()
        cen, size = cen[0].cpu().numpy(), size[0].cpu().numpy()
        path = ds.images[idx]
        import cv2
        h0, w0 = cv2.imread(path).shape[:2]
        boxes = read_yolo_boxes(ds._mask_paths(path)[2], w0, h0)
        sx, sy = img_size / w0, img_size / h0
        for k, name in enumerate(NAMES):
            p = params[name]
            vals, inside, yx = peak_table(cen[k], p['kernel'], pred == k + 1, floor=0.05, return_yx=True)
            keep = (vals >= p['thresh']) & (inside if p['in_mask'] else True)
            pyx = yx[keep]
            gt = [(yc * sy, xc * sx, 0.5 * (bw * sx + bh * sy)) for c, xc, yc, bw, bh in boxes if int(c) == k + 1]
            gyx = np.array([(g[0], g[1]) for g in gt]).reshape(-1, 2)
            gd = np.array([g[2] for g in gt])
            pairs = match(pyx.astype(float), gyx, 0.5 * gd)
            tp[0][k] += len(pairs)
            tp[1][k] += len(pyx)
            tp[2][k] += len(gyx)
            for i, j in pairs:
                size_err[k].append(abs(np.exp(size[k, pyx[i, 0], pyx[i, 1]]) / gd[j] - 1))
            if k == 0:
                uncertain.append(int((np.abs(vals[inside if p['in_mask'] else slice(None)] - p['thresh']) < 0.15).sum()))
                abs_err.append(abs(len(pyx) - len(gyx)))
    m, npred, ntrue = tp
    prec, rec = m / np.maximum(npred, 1), m / np.maximum(ntrue, 1)
    out = {'detection': {n: {'precision': float(prec[k]), 'recall': float(rec[k]),
                             'f1': float(2 * prec[k] * rec[k] / max(prec[k] + rec[k], 1e-9)), 'cells': int(ntrue[k])}
                         for k, n in enumerate(NAMES)},
           'diameter_error': {n: {'median': float(np.median(size_err[k])) if size_err[k] else None,
                                  'mean': float(np.mean(size_err[k])) if size_err[k] else None,
                                  'within_10pct': float(np.mean(np.array(size_err[k]) <= 0.10)) if size_err[k] else None}
                              for k, n in enumerate(NAMES)}}
    u, e = np.array(uncertain), np.array(abs_err)
    from scipy.stats import spearmanr
    bad = e > 2
    order = np.argsort(-u, kind='stable')
    top = order[:max(1, int(round(0.2 * len(u))))]
    out['review_flag'] = {'spearman_uncertain_vs_error': float(spearmanr(u, e).correlation) if len(u) > 2 else None,
                          'images_error_gt2': int(bad.sum()),
                          'caught_by_top20pct': int(bad[top].sum()),
                          'mean_error_top20pct': float(e[top].mean()), 'mean_error_rest': float(np.delete(e, top).mean())}
    # speed: deployed path, one 256x256 image
    x = torch.randn(1, 3, img_size, img_size, device=device)
    n_dep = sum(q.numel() for n_, q in model.named_parameters() if not n_.startswith('edge_head'))
    timing = {}
    for tta in (1, 8):
        for _ in range(3):
            predict_all(model, x, tta)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(20):
            predict_all(model, x, tta)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        timing[f'ms_tta{tta}_{device.type}'] = 1000 * (time.perf_counter() - t) / 20
    out['deployed_params_M'] = n_dep / 1e6
    out['timing'] = timing
    return out


def main():
    argv = sys.argv[1:]
    weights = argv[argv.index('--weights') + 1]
    _, ck = load(weights)
    ev.build_model = lambda arch, w, device, base=64: load(w, device)[0]
    sys.argv = [sys.argv[0], '--arch', 'v8', '--counter', 'centre'] + argv
    ev.main()   # writes the JSON given by --out (or the default name)
    out = argv[argv.index('--out') + 1] if '--out' in argv else None
    if out is None:
        import os
        split = argv[argv.index('--split') + 1] if '--split' in argv else 'test'
        out = os.path.join(os.path.dirname(weights), f"eval_v8_{split.replace(',', '+')}.json")
    with open(out) as f:
        res = json.load(f)
    split = argv[argv.index('--split') + 1] if '--split' in argv else 'test'
    source = None
    if '--source' in argv:
        i = argv.index('--source') + 1
        source = []
        while i < len(argv) and not argv[i].startswith('--'):
            source.append(argv[i])
            i += 1
    data_root = argv[argv.index('--data-root') + 1] if '--data-root' in argv else 'data/TXL-PBC_Dataset/TXL-PBC'
    res['hemapeak'] = extras(weights, res, data_root, split, source)
    res['arch'] = 'hemapeak'
    with open(out, 'w') as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res['hemapeak'], indent=2))


if __name__ == '__main__':
    main()
