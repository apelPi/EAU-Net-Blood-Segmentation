"""Test the CBC_Integration package exactly as the app will use it (loaded by file path).

    python -m integration.test_package

1. Reproduction: the package's counts on the TXL-PBC test split must match the project's own
   evaluation (RBC MAE 0.770 for checkpoints/v8_centre).
2. BCCD, images never used in training (the BCCD-derived images of the TXL-PBC val and test splits),
   scored with the same metrics as CBC_Integration's eval_metrics.py: MAE, RMSE, bias, r, R^2 and
   the share of images within 2 cells, per class and overall.
"""
import importlib.util
import json
import math
import os
import time

import cv2
import numpy as np

from models.v8_EAU_Net.dataset import image_sources
from models.v8_EAU_Net.pseudo_masks import count_boxes

ROOT = 'data/TXL-PBC_Dataset/TXL-PBC'
PKG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'CBC-TXL-EAU-Net-v8')
NAMES = [('RBC', 'RBC'), ('WBC', 'WBC'), ('Platelets', 'Platelet')]


def load_package():
    spec = importlib.util.spec_from_file_location('eaunet_v8_inference', os.path.join(PKG, 'eaunet_v8_inference.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.BloodCellInference(os.path.join(PKG, 'EAUNet_v8_centres.pth'))


def images(split, source=None):
    d = os.path.join(ROOT, 'images', split)
    out = sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(('.jpg', '.png')))
    if source:
        src = image_sources(ROOT)
        out = [p for p in out if src.get(os.path.basename(p)) == source]
    return out


def gt(path):
    sp = os.path.basename(os.path.dirname(path))
    c = count_boxes(os.path.join(ROOT, 'labels', sp, os.path.splitext(os.path.basename(path))[0] + '.txt'))
    return {'RBC': c['RBC'], 'WBC': c['WBC'], 'Platelets': c['Platelet']}


def run(pred, paths):
    out, t0 = [], time.time()
    for p in paths:
        r = pred.predict(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))
        out.append({k: r['counts'][src] for k, src in NAMES})
    return out, (time.time() - t0) / len(paths)


def metrics(pred, true, tol=2):
    """Same definitions as CBC_Integration/model/eval_metrics.py."""
    n = len(pred)
    e = [p - g for p, g in zip(pred, true)]
    pm, gm = sum(pred) / n, sum(true) / n
    pv, gv = sum((x - pm) ** 2 for x in pred), sum((x - gm) ** 2 for x in true)
    num = sum((pred[i] - pm) * (true[i] - gm) for i in range(n))
    return {'mae': sum(abs(x) for x in e) / n, 'rmse': math.sqrt(sum(x * x for x in e) / n), 'bias': sum(e) / n,
            'r': num / math.sqrt(pv * gv) if pv > 0 and gv > 0 else None,
            'r2': 1 - sum(x * x for x in e) / gv if gv > 0 else None,
            'acc': sum(abs(x) <= tol for x in e) / n, 'n': n}


def table(preds, gts):
    res = {k: metrics([p[k] for p in preds], [g[k] for g in gts]) for k, _ in NAMES}
    res['overall'] = metrics([p[k] for p in preds for k, _ in NAMES], [g[k] for g in gts for k, _ in NAMES])
    return res


def show(title, res, spi):
    print(f'\n{title}  ({res["overall"]["n"] // 3} images, {spi:.2f} s/image with 8-fold TTA)')
    print(f"  {'class':<10}{'MAE':>7}{'RMSE':>7}{'bias':>8}{'r':>7}{'R2':>7}{'acc<=2':>8}")
    for k in ['RBC', 'WBC', 'Platelets', 'overall']:
        m = res[k]
        f = lambda v: '   n/a' if v is None else f'{v:7.3f}'
        print(f"  {k:<10}{m['mae']:7.3f}{m['rmse']:7.3f}{m['bias']:+8.3f}{f(m['r'])}{f(m['r2'])}{m['acc'] * 100:7.1f}%")


def main():
    pred = load_package()
    print('device:', pred.device, '| info:', pred.info)

    test = images('test')
    p, spi = run(pred, test)
    r = table(p, [gt(x) for x in test])
    show('1. TXL-PBC test split (reproduction; expected RBC MAE 0.770)', r, spi)

    bccd = images('val', 'BCCD') + images('test', 'BCCD')
    p2, spi2 = run(pred, bccd)
    r2 = table(p2, [gt(x) for x in bccd])
    show('2. BCCD images never used in training (TXL-PBC val + test)', r2, spi2)

    json.dump({'txlpbc_test': r, 'bccd_unseen': r2, 'n_bccd': len(bccd)},
              open(os.path.join(PKG, 'test_results.json'), 'w'), indent=1)
    print('\nSaved ->', os.path.join(PKG, 'test_results.json'))


if __name__ == '__main__':
    main()
