"""Cellpose-SAM (Pachitariu et al., bioRxiv 2025) as a frontier baseline on TXL-PBC counting.

Cellpose-SAM is a generalist cell segmenter: it returns one mask per cell but no cell type. Two
ways to count:
  * total:  every Cellpose instance counts; compared with the total number of boxes (all classes).
  * hybrid: each Cellpose instance takes the majority class of EAU-Net v8's class map
            (dropped if mostly background), giving per-class counts (RBC / WBC / platelet).
Zero-shot (no fine-tuning). Diameter and a per-class minimum area are tuned on val, then applied
once to test, as for every other model here.

Cellpose masks are cached per image, so the script can be stopped and rerun.

    python -m experiments.cellpose_baseline
"""
import json
import os

import cv2
import numpy as np
import torch

from models.v8_EAU_Net.dataset import TXLPBCDataset, eval_transform
from models.v8_EAU_Net.evaluate import build_model
from models.v8_EAU_Net.inference import predict
from models.v8_EAU_Net.pseudo_masks import count_boxes

ROOT = 'data/TXL-PBC_Dataset/TXL-PBC'
OUT = 'checkpoints/cellpose'
DIAMETERS = [None, 40, 80]          # None = no rescaling (Cellpose-SAM default)
CLASSES = ['RBC', 'WBC', 'Platelet']
MIN_AREA_FRAC = [0, 0.002, 0.005, 0.01]   # of image area; platelets need the small end
EAU_WEIGHTS = 'checkpoints/v8/final.pth'


def images(split):
    return TXLPBCDataset(ROOT, split, eval_transform(256)).images


def cellpose_masks(split, diameter):
    from cellpose import models
    d = os.path.join(OUT, split, f"d{diameter or 'auto'}")
    os.makedirs(d, exist_ok=True)
    todo = [p for p in images(split) if not os.path.exists(os.path.join(d, os.path.basename(p) + '.npz'))]
    if todo:
        model = models.CellposeModel(gpu=torch.cuda.is_available())
        for i, p in enumerate(todo):
            img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            masks = model.eval(img, diameter=diameter, batch_size=4)[0]
            np.savez_compressed(os.path.join(d, os.path.basename(p) + '.npz'), m=masks.astype(np.uint16))
            if i % 25 == 0:
                print(f'  cellpose {split} d={diameter}: {i + 1}/{len(todo)}', flush=True)
        del model
        torch.cuda.empty_cache()
    return {os.path.basename(p): np.load(os.path.join(d, os.path.basename(p) + '.npz'))['m'] for p in images(split)}


def eau_class_maps(split):
    """EAU-Net v8 argmax class map per image at native resolution (cached)."""
    cache = os.path.join(OUT, f'eau_classmaps_{split}.npz')
    if os.path.exists(cache):
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model('v8', EAU_WEIGHTS, dev)
    ds = TXLPBCDataset(ROOT, split, eval_transform(256))
    out = {}
    for i, p in enumerate(ds.images):
        seg, _ = predict(model, ds[i][0][None].to(dev), tta=8)
        h, w = cv2.imread(p).shape[:2]
        prob = torch.nn.functional.interpolate(seg, size=(h, w), mode='bilinear', align_corners=False)
        out[os.path.basename(p)] = prob.argmax(1)[0].cpu().numpy().astype(np.uint8)
    np.savez_compressed(cache, **out)
    del model
    torch.cuda.empty_cache()
    return out


def instances(masks, cls_map):
    """[(area_fraction, class or None)] per Cellpose instance."""
    ids, inv = np.unique(masks.ravel(), return_inverse=True)
    res = []
    n_pix = masks.size
    for k, lab in enumerate(ids):
        if lab == 0:
            continue
        sel = inv == k
        votes = np.bincount(cls_map.ravel()[sel], minlength=4)
        cls = None if votes[0] >= votes[1:].sum() else CLASSES[int(np.argmax(votes[1:]))]
        res.append((sel.sum() / n_pix, cls))
    return res


def gt_counts(split):
    out = {}
    for p in images(split):
        stem = os.path.splitext(os.path.basename(p))[0]
        out[os.path.basename(p)] = count_boxes(os.path.join(ROOT, 'labels', split, stem + '.txt'))
    return out


def errors(inst, gt, cls, min_frac):
    e = []
    for name, ins in inst.items():
        if cls == 'total':
            n, g = sum(a >= min_frac for a, _ in ins), sum(gt[name].values())
        else:
            n, g = sum(a >= min_frac and c == cls for a, c in ins), gt[name][cls]
        e.append(n - g)
    return np.array(e)


def summarise(e, ref=None):
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(e), (2000, len(e)))
    boot = np.abs(e)[idx].mean(1)
    r = {'mae': float(np.abs(e).mean()), 'bias': float(e.mean()),
         'ci95': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], 'per_image_error': e.tolist()}
    if ref is not None:
        d = np.abs(e)[idx].mean(1) - np.abs(ref)[idx].mean(1)
        r['minus_eaunet'] = [float(np.abs(e).mean() - np.abs(ref).mean()),
                             float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    return r


def main():
    os.makedirs(OUT, exist_ok=True)
    cls_val, cls_test = eau_class_maps('val'), eau_class_maps('test')
    gt_val, gt_test = gt_counts('val'), gt_counts('test')

    # Tune on val: diameter + per-target minimum area
    best = {}
    for diameter in DIAMETERS:
        inst = {k: instances(m, cls_val[k]) for k, m in cellpose_masks('val', diameter).items()}
        for target in ['total'] + CLASSES:
            for mf in MIN_AREA_FRAC:
                mae = np.abs(errors(inst, gt_val, target, mf)).mean()
                print(f'  val d={diameter} {target:<8} min_area {mf:<6} MAE {mae:.3f}')
                if target not in best or mae < best[target][0]:
                    best[target] = (mae, diameter, mf)

    ref = json.load(open('checkpoints/v8/eval_test_final_ci.json'))['classes']
    res = {'weights': 'cpsam (zero-shot)', 'class_source': EAU_WEIGHTS, 'tuned_on': 'val', 'targets': {}}
    test_inst = {}
    for target, (val_mae, diameter, mf) in best.items():
        if diameter not in test_inst:
            test_inst[diameter] = {k: instances(m, cls_test[k]) for k, m in cellpose_masks('test', diameter).items()}
        e = errors(test_inst[diameter], gt_test, target, mf)
        if target == 'total':
            r_eau = sum(np.array(ref[c]['per_image_error']) for c in CLASSES)
        else:
            r_eau = np.array(ref[target]['per_image_error'])
        res['targets'][target] = {'diameter': diameter, 'min_area_frac': mf, 'val_mae': float(val_mae),
                                  **summarise(e, r_eau), 'eaunet_mae': float(np.abs(r_eau).mean())}
        t = res['targets'][target]
        print(f"TEST {target:<8} Cellpose-SAM MAE {t['mae']:.3f} [{t['ci95'][0]:.3f}, {t['ci95'][1]:.3f}] "
              f"bias {t['bias']:+.2f} | EAU-Net {t['eaunet_mae']:.3f} | diff {t['minus_eaunet'][0]:+.3f} "
              f"[{t['minus_eaunet'][1]:+.3f}, {t['minus_eaunet'][2]:+.3f}]")
    json.dump(res, open(os.path.join(OUT, 'eval_test.json'), 'w'), indent=1)
    print(f'Saved -> {OUT}/eval_test.json')


if __name__ == '__main__':
    main()
