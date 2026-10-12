"""Held-out evaluation for v6 (predecessor) and v8 EAU-Net.

* Evaluates on an unseen split (val/test) with no augmentation.
* Count ground truth = number of annotated boxes. The v6 number (connected components of the
  pseudo-mask) is also reported as "legacy" so the two can be compared.
* Counting parameters (edge cutoff, peak fraction, minimum fragment area) are tuned per class on
  one split (--tune-on val) and applied unchanged to the reported split, so the tuning never sees
  the reported data. --tune-on none uses counting.DEFAULT_PARAMS.

Examples:
    # Honest re-evaluation of the predecessor's weights
    python -m models.v8_EAU_Net.evaluate --arch v6 --weights checkpoints/v6_EAUNet_weights.pth --tta 3
    # v8
    python -m models.v8_EAU_Net.evaluate --arch v8 --weights checkpoints/v8/best.pth
"""
import argparse
import itertools
import json
import os

import numpy as np
import torch
from scipy.ndimage import label, generate_binary_structure
from torch.utils.data import DataLoader

from .counting import CLASS_MAPPING, DEFAULT_PARAMS, count_instances, scale_params
from .dataset import TXLPBCDataset, eval_transform
from .inference import predict

STRUCT_8 = generate_binary_structure(2, 2)
DEFAULT_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def build_model(arch, weights, device, base=64):
    """v8 checkpoints carry their training args, so ablation variants rebuild themselves."""
    if arch == 'v6':
        from models.v6_EAU_Net.model import EAUNet as EAUNetV6
        model = EAUNetV6(in_channels=3, num_classes=4)
        state = torch.load(weights, map_location=device, weights_only=True)
    else:
        from .model import EAUNet
        state = torch.load(weights, map_location=device, weights_only=False)
        args = state.get('args', {}) if isinstance(state, dict) else {}
        model = EAUNet(in_channels=3, num_classes=4, base=args.get('base', base),
                       use_aware=not args.get('no_aware', False), use_attention=not args.get('no_attention', False))
    model.load_state_dict(state.get('model', state))
    return model.to(device).eval()


def collect(model, loader, device, tta, arch, use_edges=True):
    """Runs the network once per image and keeps what the metrics need."""
    out = []
    for images, sem, _, counts in loader:
        seg_prob, edge_prob = predict(model, images.to(device), tta=tta, edge_is_logit=(arch == 'v8'))
        pred = seg_prob.argmax(1).cpu().numpy().astype(np.uint8)
        edge = edge_prob[:, 0].cpu().numpy().astype(np.float16)
        for i in range(images.size(0)):
            out.append({'pred': pred[i], 'edge': edge[i] if (arch == 'v8' and use_edges) else None,
                        'sem': sem[i].numpy().astype(np.uint8), 'counts': counts[i].numpy()})
    return out


def make_counter(counter):
    """Returns count_fn(fg, edge, p): p is a threshold (v6) or a dict of count_instances kwargs (v8)."""
    if counter == 'v6':
        from models.v6_EAU_Net.counting import watershed_count
        return lambda fg, edge, t: watershed_count(fg.astype(np.uint8), threshold_mult=t)
    return lambda fg, edge, p: count_instances(fg, None if edge is None else edge.astype(np.float32), **p)


def search_space(counter, img_size):
    """Per-class candidate parameters. v8 searches edge cutoff, peak fraction and fragment size."""
    if counter == 'v6':
        return {name: DEFAULT_GRID for name in CLASS_MAPPING.values()}
    f = (img_size / 256) ** 2
    min_areas = {'RBC': [100, 200, 300, 400, 500, 650, 800],
                 'WBC': [300, 800, 1500, 2500],
                 'Platelet': [4, 10, 20, 40, 60, 80]}
    return {name: [{'edge_thresh': et, 'peak_frac': pf, 'min_area': int(round(ma * f))}
                   for et, pf, ma in itertools.product([0.4, 0.5, 0.6, 0.7, 0.9, 1.01], [0.1, 0.3, 0.5, 0.7, 0.9],
                                                       min_areas[name])]
            for name in CLASS_MAPPING.values()}


def class_errors(records, count_fn, cid, k, p):
    """Signed count errors (pred - boxes) for one class."""
    return np.array([count_fn(r['pred'] == cid, r['edge'], p) - int(r['counts'][k]) for r in records])


def count_mae(records, count_fn, params):
    """params: {class_name: p}. Returns {class_name: signed errors}."""
    return {name: class_errors(records, count_fn, cid, k, params[name])
            for k, (cid, name) in enumerate(CLASS_MAPPING.items())}


def tune(records, count_fn, space):
    """Picks counting parameters separately for each class (cells differ a lot in size/shape)."""
    best = {}
    for k, (cid, name) in enumerate(CLASS_MAPPING.items()):
        scored = sorted(((np.abs(class_errors(records, count_fn, cid, k, p)).mean(), i) for i, p in enumerate(space[name])))
        mae, i = scored[0]
        best[name] = space[name][i]
        print(f"  {name:<9} MAE {mae:.4f}  <- {best[name]}")
    return best


def report(records, count_fn, params):
    res = {'params': params, 'n_images': len(records), 'classes': {}}
    errs = count_mae(records, count_fn, params)
    for k, (cid, name) in enumerate(CLASS_MAPPING.items()):
        ious, dices, legacy = [], [], []
        inter_tot = union_tot = psum_tot = 0
        for r in records:
            p, g = r['pred'] == cid, r['sem'] == cid
            inter, union, psum = np.logical_and(p, g).sum(), np.logical_or(p, g).sum(), p.sum() + g.sum()
            inter_tot, union_tot, psum_tot = inter_tot + inter, union_tot + union, psum_tot + psum
            if union > 0:
                ious.append(inter / union)
                dices.append(2 * inter / psum)
            legacy.append(label(g, structure=STRUCT_8)[1])
        e = np.array(errs[name])
        gt = np.array([int(r['counts'][k]) for r in records])
        # 95% bootstrap CI over images (2000 resamples, fixed seed)
        boot = np.abs(e)[np.random.default_rng(0).integers(0, len(e), (2000, len(e)))].mean(1)
        res['classes'][name] = {
            'count_mae_ci95': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            'per_image_error': e.tolist(),
            'iou': float(np.mean(ious)) if ious else 0.0,  # per-image mean, as in v6
            'dice': float(np.mean(dices)) if dices else 0.0,
            'iou_dataset': float(inter_tot / max(union_tot, 1)),
            'dice_dataset': float(2 * inter_tot / max(psum_tot, 1)),
            'count_mae': float(np.abs(e).mean()),
            'count_bias': float(e.mean()),  # < 0 means undercounting
            'mean_gt_count': float(gt.mean()),
            'legacy_gt_mean_count': float(np.mean(legacy)),
        }
    c = res['classes'].values()
    res['mIoU'] = float(np.mean([v['iou'] for v in c]))
    res['mDice'] = float(np.mean([v['dice'] for v in c]))
    return res


def print_report(res, title):
    print(f"\n=== {title} | {res['n_images']} images ===")
    for name, p in res['params'].items():
        print(f"  {name:<9} counting params: {p}")
    print(f"{'Class':<9}{'IoU':>8}{'Dice':>8}{'MAE':>8}{'95% CI':>16}{'Bias':>8}{'GT n':>8}{'CC n':>8}")
    for name, v in res['classes'].items():
        ci = f"[{v['count_mae_ci95'][0]:.3f}, {v['count_mae_ci95'][1]:.3f}]"
        print(f"{name:<9}{v['iou']:>8.4f}{v['dice']:>8.4f}{v['count_mae']:>8.3f}{ci:>16}{v['count_bias']:>+8.3f}"
              f"{v['mean_gt_count']:>8.2f}{v['legacy_gt_mean_count']:>8.2f}")
    print(f"mIoU {res['mIoU']:.4f}  mDice {res['mDice']:.4f}")
    print("(GT n = mean boxes per image; CC n = mean connected components in the pseudo-mask, i.e. v6's GT)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arch', choices=['v6', 'v8'], default='v8')
    p.add_argument('--weights', required=True)
    p.add_argument('--counter', choices=['v6', 'v8'], help="defaults to --arch")
    p.add_argument('--data-root', default='data/TXL-PBC_Dataset/TXL-PBC')
    p.add_argument('--split', default='test', help="split to report on; comma-separate to combine (e.g. train,val,test)")
    p.add_argument('--source', nargs='*', default=None, help="only report on these TXL-PBC sources (e.g. BCCD)")
    p.add_argument('--tune-exclude-source', nargs='*', default=None,
                   help="drop these sources from the tuning split (leave-one-source-out)")
    p.add_argument('--tune-on', default='val', help="split used to tune counting params ('none' = DEFAULT_PARAMS)")
    p.add_argument('--params', default=None,
                   help="JSON file with fixed per-class counting params (skips tuning); v6 accepts a number")
    p.add_argument('--img-size', type=int, default=256)
    p.add_argument('--base', type=int, default=64)
    p.add_argument('--tta', type=int, default=8, choices=[1, 3, 8])
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--out', default=None, help="JSON output path")
    p.add_argument('--masks', default=None, help="pseudo-mask set for Dice/IoU (default: the one the model trained on)")
    p.add_argument('--no-edges', action='store_true',
                   help="ignore the edge head when counting (models trained with --edge-weight 0)")
    a = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_model(a.arch, a.weights, device, a.base)
    count_fn = make_counter(a.counter or a.arch)

    ck_args = {}
    if a.arch == 'v8':
        ck = torch.load(a.weights, map_location='cpu', weights_only=False)
        ck_args = ck.get('args', {}) if isinstance(ck, dict) else {}
    from .stain import build as build_stain
    stain = build_stain(ck_args.get('stain_spec'))
    mask_set = a.masks or ck_args.get('masks', 'pseudo_masks_v8')
    if stain is not None:
        print('Applying', ck_args['stain_spec']['method'], 'colour normalisation from the checkpoint')

    def records_for(split, include=None, exclude=None):
        ds = TXLPBCDataset(a.data_root, split.split(','), eval_transform(a.img_size),
                           include_sources=include, exclude_sources=exclude, mask_set=mask_set, stain=stain)
        print(f"Running {a.arch} on '{split}' ({len(ds)} images, TTA x{a.tta}) ...")
        return collect(model, DataLoader(ds, batch_size=a.batch_size), device, a.tta, a.arch,
                       use_edges=not a.no_edges)

    counter = a.counter or a.arch
    if a.params is not None:
        if counter == 'v6' and not a.params.endswith('.json'):
            params = {name: float(a.params) for name in CLASS_MAPPING.values()}
        else:
            with open(a.params) as f:
                params = json.load(f)
        tuned_on = None
    elif a.tune_on != 'none':
        print(f"Tuning counting parameters per class on '{a.tune_on}':")
        params = tune(records_for(a.tune_on, exclude=a.tune_exclude_source), count_fn,
                      search_space(counter, a.img_size))
        tuned_on = a.tune_on
    else:
        params = ({name: 0.1 for name in CLASS_MAPPING.values()} if counter == 'v6'
                  else scale_params(DEFAULT_PARAMS, a.img_size))
        tuned_on = None

    res = report(records_for(a.split, include=a.source), count_fn, params)
    res.update({'arch': a.arch, 'counter': counter, 'split': a.split, 'tta': a.tta,
                'tuned_on': tuned_on, 'weights': a.weights, 'source': a.source})
    print_report(res, f"{a.arch} on {a.split}")

    out = a.out or os.path.join(os.path.dirname(a.weights), f"eval_{a.arch}_{a.split.replace(',', '+')}.json")
    with open(out, 'w') as f:
        json.dump(res, f, indent=2)
    print(f"Saved -> {out}")


if __name__ == '__main__':
    main()
