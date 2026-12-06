"""Score pseudo-masks and model predictions against the hand-corrected outlines.

Reads annotation/images/*.json (LabelMe, corrected by hand), rasterises them into true class and
instance maps, and reports per-class Dice / IoU for:
  * ellipse/GrabCut pseudo-masks (pseudo_masks_v8)
  * SAM/GrabCut pseudo-masks (pseudo_masks_v8_sam)
  * every model checkpoint given with --weights (predicted class map, 8-fold TTA)
plus the per-cell boundary F-score of each instance map (how well cell outlines match).

    python -m experiments.annotation.score_masks --weights checkpoints/v8/final.pth checkpoints/v8_sam/best.pth
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
import torch

DATA = 'data/TXL-PBC_Dataset/TXL-PBC'
CLS = {'RBC': 1, 'WBC': 2, 'Platelet': 3}


def load_truth(json_path):
    d = json.load(open(json_path, encoding='utf-8'))
    left = [s['label'] for s in d['shapes'] if s['label'] not in CLS]
    if left:
        raise SystemExit(f'{json_path}: unreviewed or unknown labels {sorted(set(left))}; '
                         'rename each to RBC, WBC or Platelet first (see annotation/TODO.md)')
    H, W = d['imageHeight'], d['imageWidth']
    sem = np.zeros((H, W), np.uint8)
    inst = np.zeros((H, W), np.int32)
    # paint RBCs first so platelets on top of red cells stay visible, as in the pseudo-masks
    for order in (1, 2, 3):
        for k, s in enumerate(d['shapes'], 1):
            c = CLS.get(s['label'])
            if c != order or s.get('shape_type', 'polygon') != 'polygon':
                continue
            pts = np.round(np.array(s['points'])).astype(np.int32)
            m = np.zeros((H, W), np.uint8)
            cv2.fillPoly(m, [pts], 1)
            sem[m > 0] = c
            inst[m > 0] = k
    return sem, inst


def dice_iou(pred, true, c):
    p, t = pred == c, true == c
    inter, union, s = (p & t).sum(), (p | t).sum(), p.sum() + t.sum()
    return (2 * inter / s if s else np.nan), (inter / union if union else np.nan)


def boundary_f(pred_inst, true_inst, tol=2):
    """F-score of boundary pixels within `tol` px (instance borders, so seams between cells count)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edge = lambda m: (cv2.dilate(m.astype(np.uint16), k) != cv2.erode(m.astype(np.uint16), k))
    bp, bt = edge(pred_inst), edge(true_inst)
    if bp.sum() == 0 or bt.sum() == 0:
        return np.nan
    kt = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    near_t = cv2.dilate(bt.astype(np.uint8), kt) > 0
    near_p = cv2.dilate(bp.astype(np.uint8), kt) > 0
    prec, rec = (bp & near_t).sum() / bp.sum(), (bt & near_p).sum() / bt.sum()
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--weights', nargs='*', default=[])
    a.add_argument('--out', default='annotation/scores.json')
    args = a.parse_args()
    files = sorted(glob.glob('annotation/images/*.json'))
    truths = {os.path.splitext(os.path.basename(f))[0]: load_truth(f) for f in files}
    methods = {}
    for name, folder in [('ellipse pseudo-masks', 'pseudo_masks_v8'), ('SAM pseudo-masks', 'pseudo_masks_v8_sam')]:
        methods[name] = {s: (cv2.imread(f'{DATA}/{folder}/test/{s}_sem.png', cv2.IMREAD_UNCHANGED),
                             cv2.imread(f'{DATA}/{folder}/test/{s}_inst.png', cv2.IMREAD_UNCHANGED).astype(np.int32))
                         for s in truths}
    if args.weights:
        from models.v8_EAU_Net.dataset import eval_transform
        from models.v8_EAU_Net.evaluate import build_model
        from models.v8_EAU_Net.inference import predict
        from models.v8_EAU_Net.counting import DEFAULT_PARAMS, CLASS_MAPPING, count_instances
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        for w in args.weights:
            model = build_model('v8', w, dev)
            preds = {}
            for s, (true_sem, _) in truths.items():
                img = cv2.cvtColor(cv2.imread(f'{DATA}/images/test/{s}.png'), cv2.COLOR_BGR2RGB)
                x = torch.from_numpy(eval_transform(256)(image=img)['image'].transpose(2, 0, 1)).float()[None].to(dev)
                seg, edge = predict(model, x, tta=8)
                H, W = true_sem.shape
                sem = cv2.resize(seg.argmax(1)[0].cpu().numpy().astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
                e = cv2.resize(edge[0, 0].cpu().numpy(), (W, H))
                inst, off = np.zeros((H, W), np.int32), 0
                for cid, cname in CLASS_MAPPING.items():
                    p = dict(DEFAULT_PARAMS[cname]); p['min_area'] = int(p['min_area'] * H * W / 256 ** 2)
                    _, lab = count_instances(sem == cid, e, return_labels=True, **p)
                    inst[lab > 0] = lab[lab > 0] + off
                    off += int(lab.max())
                preds[s] = (sem, inst)
            methods[f'model {w}'] = preds
    report = {}
    for name, m in methods.items():
        row = {}
        for c, cname in [(1, 'RBC'), (2, 'WBC'), (3, 'Platelet')]:
            d = [dice_iou(m[s][0], truths[s][0], c) for s in truths]
            row[f'{cname} Dice'] = float(np.nanmean([x[0] for x in d]))
            row[f'{cname} IoU'] = float(np.nanmean([x[1] for x in d]))
        row['boundary F (2 px)'] = float(np.nanmean([boundary_f(m[s][1], truths[s][1]) for s in truths]))
        report[name] = row
        print(f"{name:45s} " + "  ".join(f"{k} {v:.3f}" for k, v in row.items()))
    json.dump({'n_images': len(truths), 'scores': report}, open(args.out, 'w'), indent=1)
    print('saved', args.out)


if __name__ == '__main__':
    main()
