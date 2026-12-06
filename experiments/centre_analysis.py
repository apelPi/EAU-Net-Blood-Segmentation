"""Phase 3 analysis of the learned-centre counter against the edge-guided watershed.

For a centre model (EAU-Net + centre head) and the main watershed model, on all images of each source:
  * red-cell count error, bias, over-/under-count per image;
  * the BCDD-style clump table: annotated boxes that overlap are grouped, and the cells counted inside
    each group (centre peaks, or watershed pieces by centroid) are compared with the number of boxes,
    by group size.
Both models use the counting parameters tuned on val in their test evaluations. A figure shows the
predicted centres on BCDD clumps (docs/centre_example.jpg).

    python -m experiments.centre_analysis --centre checkpoints/v8_centre
"""
import argparse
import json
import os
from collections import defaultdict

import cv2
import numpy as np
import torch

from models.v8_EAU_Net.centres import find_peaks
from models.v8_EAU_Net.counting import count_instances
from models.v8_EAU_Net.dataset import TXLPBCDataset, eval_transform
from models.v8_EAU_Net.evaluate import build_model
from models.v8_EAU_Net.inference import predict
from models.v8_EAU_Net.pseudo_masks import read_yolo_boxes

ROOT = 'data/TXL-PBC_Dataset/TXL-PBC'
S = 256
SOURCES = ['BCDD', 'BCCD', 'PBC', 'Raabin-WBC']
FIG_IMAGES = ['17203f36a598522cab98ffe4d141462e.png', 'fd95591b077c5e12a009f13519f23445.png']


def rbc_boxes(ds, p):
    h, w = cv2.imread(p).shape[:2]
    return np.array([[(xc - bw / 2) * S / w, (yc - bh / 2) * S / h, (xc + bw / 2) * S / w, (yc + bh / 2) * S / h]
                     for c, xc, yc, bw, bh in read_yolo_boxes(ds._mask_paths(p)[2], w, h) if int(c) == 1]).reshape(-1, 4)


def groups(gb):
    n = len(gb)
    parent = list(range(n))

    def f(a):
        while parent[a] != a:
            a = parent[a]
        return a
    for a in range(n):
        for b in range(a + 1, n):
            ix = max(0, min(gb[a, 2], gb[b, 2]) - max(gb[a, 0], gb[b, 0])) * max(0, min(gb[a, 3], gb[b, 3]) - max(gb[a, 1], gb[b, 1]))
            sm = min((gb[a, 2] - gb[a, 0]) * (gb[a, 3] - gb[a, 1]), (gb[b, 2] - gb[b, 0]) * (gb[b, 3] - gb[b, 1]))
            if ix > 0.1 * sm:
                parent[f(a)] = f(b)
    g = {}
    for a in range(n):
        g.setdefault(f(a), []).append(a)
    return list(g.values())


def bucket(k):
    return '1' if k == 1 else '2' if k == 2 else '3-4' if k <= 4 else '5+'


def group_table(points, gb, table):
    """points: (N, 2) (x, y) of counted cells. Adds groups/cells/counted per group-size bucket to table."""
    claimed = set()
    for grp in groups(gb):
        pcs = [j for j, (x, y) in enumerate(points) if j not in claimed
               and any(gb[g, 0] <= x <= gb[g, 2] and gb[g, 1] <= y <= gb[g, 3] for g in grp)]
        claimed |= set(pcs)
        t = table[bucket(len(grp))]
        t[0] += 1
        t[1] += len(grp)
        t[2] += len(pcs)
    return len(points) - len(claimed)   # counted cells outside every box


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--centre', default='checkpoints/v8_centre')
    p.add_argument('--watershed', default='checkpoints/v8/final.pth')
    p.add_argument('--watershed-params', default='checkpoints/v8/eval_test_final_ci.json')
    a = p.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cm = build_model('v8', os.path.join(a.centre, 'best.pth'), dev)
    cprm = json.load(open(os.path.join(a.centre, 'eval_test.json')))['params']['RBC']
    wm = build_model('v8', a.watershed, dev)
    wprm = json.load(open(a.watershed_params))['params']['RBC']
    out = {'centre_params': cprm, 'watershed_params': wprm, 'sources': {}}
    fig_rows = []
    for src in SOURCES:
        ds = TXLPBCDataset(ROOT, ['train', 'val', 'test'], eval_transform(S), include_sources=[src])
        err = {'centre': [], 'watershed': []}
        tables = {'centre': defaultdict(lambda: [0, 0, 0]), 'watershed': defaultdict(lambda: [0, 0, 0])}
        outside = {'centre': 0, 'watershed': 0}
        for i, path in enumerate(ds.images):
            x = ds[i][0][None].to(dev)
            gb = rbc_boxes(ds, path)
            seg, _, heat = predict(cm, x, tta=8, with_centres=True)
            fg_c = seg.argmax(1)[0].cpu().numpy() == 1
            pk = find_peaks(heat[0, 0].cpu().numpy(), cprm['thresh'], cprm['kernel'], fg_c if cprm['in_mask'] else None)
            pts_c = pk[:, ::-1].astype(float)          # (x, y)
            seg_w, edge_w = predict(wm, x, tta=8)
            fg_w = seg_w.argmax(1)[0].cpu().numpy() == 1
            n_w, lab = count_instances(fg_w, edge_w[0, 0].cpu().numpy(), **wprm, return_labels=True)
            pts_w = np.array([np.argwhere(lab == k).mean(0)[::-1] for k in np.unique(lab) if k > 0]).reshape(-1, 2)
            err['centre'].append(len(pts_c) - len(gb))
            err['watershed'].append(n_w - len(gb))
            outside['centre'] += group_table(pts_c, gb, tables['centre'])
            outside['watershed'] += group_table(pts_w, gb, tables['watershed'])
            name = os.path.basename(path)
            if src == 'BCDD' and name in FIG_IMAGES:
                img = cv2.resize(cv2.imread(path), (S, S))
                hm = cv2.applyColorMap((np.clip(heat[0, 0].cpu().numpy(), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
                dots = img.copy()
                for x0, y0, x1, y1 in gb:
                    cv2.circle(dots, (int((x0 + x1) / 2), int((y0 + y1) / 2)), 3, (0, 200, 0), -1)
                for cx, cy in pts_c:
                    cv2.drawMarker(dots, (int(cx), int(cy)), (0, 0, 255), cv2.MARKER_CROSS, 9, 2)
                tiles = [img, hm, dots]
                tiles = [cv2.resize(t, (2 * S, 2 * S), interpolation=cv2.INTER_NEAREST) for t in tiles]
                caps = [f'image ({len(gb)} RBC boxes)', 'predicted centre heatmap',
                        f'centres: {len(pts_c)} (green = box centres)']
                for t, c in zip(tiles, caps):
                    cv2.rectangle(t, (0, 0), (t.shape[1], 24), (255, 255, 255), -1)
                    cv2.putText(t, c, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
                sep = np.full((2 * S, 6, 3), 255, np.uint8)
                fig_rows.append(np.hstack([tiles[0], sep, tiles[1], sep, tiles[2]]))
        res = {}
        print(f'\n{src}: {len(ds)} images (all splits; both models trained on this source\'s training images)')
        for m in ('watershed', 'centre'):
            e = np.array(err[m])
            res[m] = {'mae': float(np.abs(e).mean()), 'bias': float(e.mean()), 'over': float(e.clip(0).mean()),
                      'under': float((-e).clip(0).mean()), 'outside_boxes': outside[m],
                      'groups': {b: tables[m][b] for b in ('1', '2', '3-4', '5+')}}
            g5 = tables[m]['5+']
            print(f"  {m:<10} MAE {res[m]['mae']:.2f} bias {res[m]['bias']:+.2f} | over {res[m]['over']:.2f} "
                  f"under {res[m]['under']:.2f} | clumps 5+: {g5[1]} cells -> {g5[2]} counted ({g5[2] - g5[1]:+d}) | "
                  f"outside boxes {outside[m]}")
        out['sources'][src] = res
    os.makedirs('checkpoints/centre_analysis', exist_ok=True)
    json.dump(out, open(f'checkpoints/centre_analysis/{os.path.basename(a.centre)}.json', 'w'), indent=1)
    if fig_rows:
        sep = np.full((6, fig_rows[0].shape[1], 3), 255, np.uint8)
        cv2.imwrite('docs/centre_example.jpg', np.vstack([x for r in fig_rows for x in (r, sep)][:-1]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        print('Saved -> docs/centre_example.jpg')


if __name__ == '__main__':
    main()
