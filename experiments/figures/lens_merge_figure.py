"""Figure for docs/BCDD_OVERCOUNT.md and the Presentation 2 report: one BCDD clump counted without and
with the lens merge (main model, val-tuned parameters from checkpoints/lens_merge/test_seed42.json).

    python -m experiments.figures.lens_merge_figure [image_name ...]
"""
import json
import os
import sys

import cv2
import numpy as np
import torch

from models.v8_EAU_Net.counting import count_instances
from models.v8_EAU_Net.dataset import TXLPBCDataset, eval_transform
from models.v8_EAU_Net.evaluate import build_model
from models.v8_EAU_Net.inference import predict
from models.v8_EAU_Net.pseudo_masks import count_boxes

ROOT = 'data/TXL-PBC_Dataset/TXL-PBC'
S = 256
DEFAULT_IMAGES = ['17203f36a598522cab98ffe4d141462e.png', 'fd95591b077c5e12a009f13519f23445.png']


def colour_labels(lab):
    """Colour fixed per label id, so a merged lens takes exactly its neighbour's colour."""
    out = np.zeros(lab.shape + (3,), np.uint8)
    for k in np.unique(lab):
        if k > 0:
            out[lab == k] = np.random.default_rng(int(k) * 7919).integers(70, 255, 3)
    return out


def caption(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (255, 255, 255), -1)
    cv2.putText(img, text, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def main(names):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model('v8', 'checkpoints/v8/final.pth', dev)
    prm = json.load(open('checkpoints/lens_merge/test_seed42.json'))['params']['RBC']
    plain = {k: v for k, v in prm.items() if k not in ('merge_bg', 'merge_area')}
    ds = TXLPBCDataset(ROOT, ['train', 'val', 'test'], eval_transform(S), include_sources=['BCDD'])
    rows = []
    for name in names:
        i = [os.path.basename(p) for p in ds.images].index(name)
        p = ds.images[i]
        seg, edge = predict(model, ds[i][0][None].to(dev), tta=8)
        fg = seg.argmax(1)[0].cpu().numpy() == 1
        e = edge[0, 0].cpu().numpy()
        n0, lab0 = count_instances(fg, e, **plain, return_labels=True)
        n1, lab1 = count_instances(fg, e, **prm, return_labels=True)
        sp = os.path.basename(os.path.dirname(p))
        gt = count_boxes(os.path.join(ROOT, 'labels', sp, os.path.splitext(name)[0] + '.txt'))['RBC']
        img = cv2.resize(cv2.imread(p), (S, S))
        em = cv2.applyColorMap((np.clip(e, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        tiles = [caption(img, f'image ({gt} RBC boxes)'), caption(em, 'predicted edges'),
                 caption(colour_labels(lab0), f'no merge: {n0}'), caption(colour_labels(lab1), f'lens merge: {n1}')]
        tiles = [cv2.resize(t, (S * 2, S * 2), interpolation=cv2.INTER_NEAREST) for t in tiles]
        sep = np.full((S * 2, 6, 3), 255, np.uint8)
        rows.append(np.hstack([x for t in tiles for x in (t, sep)][:-1]))
        print(f'{name}: boxes {gt} | no merge {n0} | lens merge {n1}')
    out = 'docs/lens_merge_example.jpg'
    cv2.imwrite(out, np.vstack([x for r in rows for x in (r, np.full((6, r.shape[1], 3), 255, np.uint8))][:-1]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    print('Saved ->', out)


if __name__ == '__main__':
    main(sys.argv[1:] or DEFAULT_IMAGES)
