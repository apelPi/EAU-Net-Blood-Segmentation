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

from .counting import (CLASS_MAPPING, DEFAULT_PARAMS, MERGE_GRID, count_instances, lens_info, lenses,
                       scale_params)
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
                       use_aware=not args.get('no_aware', False), use_attention=not args.get('no_attention', False),
                       centre_head=args.get('centre_head', False))
    model.load_state_dict(state.get('model', state))
    return model.to(device).eval()


def collect(model, loader, device, tta, arch, use_edges=True):
    """Runs the network once per image and keeps what the metrics need."""
    out = []
    for images, sem, _, counts in loader:
        seg_prob, edge_prob, centre_prob = predict(model, images.to(device), tta=tta, edge_is_logit=(arch == 'v8'),
                                                   with_centres=True)
        pred = seg_prob.argmax(1).cpu().numpy().astype(np.uint8)
        edge = edge_prob[:, 0].cpu().numpy().astype(np.float16)
        heat = None if centre_prob is None else centre_prob.cpu().numpy().astype(np.float16)
        for i in range(images.size(0)):
            out.append({'pred': pred[i], 'edge': edge[i] if (arch == 'v8' and use_edges) else None,
                        'heat': None if heat is None else heat[i],
                        'sem': sem[i].numpy().astype(np.uint8), 'counts': counts[i].numpy()})
    return out


class _CountFn:
    """count_fn(fg, edge, p) as before, plus a per-record form used for the centre counter."""
    def __init__(self, fn, per_record=None):
        self.fn, self.per_record = fn, per_record

    def __call__(self, fg, edge, p):
        return self.fn(fg, edge, p)


def make_counter(counter):
    """Returns count_fn(fg, edge, p): p is a threshold (v6), a dict of count_instances kwargs (v8), or
    a dict of heatmap-peak settings (centre: counts peaks of the class's centre heatmap)."""
    if counter == 'v6':
        from models.v6_EAU_Net.counting import watershed_count
        return _CountFn(lambda fg, edge, t: watershed_count(fg.astype(np.uint8), threshold_mult=t))
    if counter == 'centre':
        from .centres import peak_table

        def per_record(r, cid, k, p):
            # Peaks are found once per (class, window) and cached on the record; each threshold is then a
            # comparison. Same counts as centres.count_centres (thresholds >= 0.05).
            cache = r.setdefault('_peaks', {})
            key = (k, p['kernel'])
            if key not in cache:
                cache[key] = peak_table(r['heat'][k].astype(np.float32), p['kernel'], r['pred'] == cid)
            vals, inside = cache[key]
            sel = vals >= p['thresh']
            return int((sel & inside).sum() if p['in_mask'] else sel.sum())
        return _CountFn(None, per_record)
    return _CountFn(lambda fg, edge, p: count_instances(fg, None if edge is None else edge.astype(np.float32), **p))


def search_space(counter, img_size):
    """Per-class candidate parameters. v8 searches edge cutoff, peak fraction and fragment size; the
    centre counter searches the peak threshold, the peak window and whether peaks must lie in the class mask."""
    if counter == 'v6':
        return {name: DEFAULT_GRID for name in CLASS_MAPPING.values()}
    if counter == 'centre':
        return {name: [{'thresh': t, 'kernel': kk, 'in_mask': m}
                       for t, kk, m in itertools.product([round(float(x), 2) for x in np.arange(0.1, 0.91, 0.05)],
                                                         [3, 5, 7], [False, True])]
                for name in CLASS_MAPPING.values()}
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
    if getattr(count_fn, 'per_record', None) is not None:
        return np.array([count_fn.per_record(r, cid, k, p) - int(r['counts'][k]) for r in records])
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


def tune_merge(records, params, classes=('RBC',), count_fn=None, space=None, joint_top=0):
    """Adds lens-merge settings to the already tuned params, chosen on the same tuning records.

    joint_top = 0: the base parameters stay fixed and only the merge is chosen.
    joint_top = N: the base parameters are re-chosen together with the merge, among the N best
    no-merge settings of the search space (the merge changes which base setting works best).
    Candidates are scored by count MAE; 'no merge' is always a candidate. Ties go to the better
    no-merge base setting, then to the more conservative merge (earlier in MERGE_GRID)."""
    params = {k: dict(v) for k, v in params.items()}
    name_to = {name: (k, cid) for k, (cid, name) in enumerate(CLASS_MAPPING.items())}
    for name in classes:
        k, cid = name_to[name]
        base = {key: v for key, v in params[name].items() if key not in ('merge_bg', 'merge_area')}
        cands = [base]
        if joint_top:
            ranked = sorted(((np.abs(class_errors(records, count_fn, cid, k, p)).mean(), i)
                             for i, p in enumerate(space[name])))
            cands = [space[name][i] for _, i in ranked[:joint_top]]
            if base not in cands:
                cands = [base] + cands
        best, no_merge = None, None
        for rank, b in enumerate(cands):
            per_img = []  # (pieces, info, gt)
            for r in records:
                fg = r['pred'] == cid
                n, lab = count_instances(fg, None if r['edge'] is None else r['edge'].astype(np.float32), **b,
                                         return_labels=True)
                per_img.append((n, lens_info(lab, fg) if n else [], int(r['counts'][k])))
            for i, (bg, ar) in enumerate(MERGE_GRID):
                mae = np.abs(np.array([n - len(lenses(info, bg, ar)) - g for n, info, g in per_img])).mean()
                if b == base and bg is None:
                    no_merge = mae
                key = (round(float(mae), 10), rank, i)
                if best is None or key < best[0]:
                    best = (key, b, bg, ar)
        (mae, _, _), b, bg, ar = best
        print(f"  {name:<9} lens merge: no merge {no_merge:.4f} -> best {mae:.4f} <- {b}, merge_bg={bg}, "
              f"merge_area={ar}{f' (joint over {len(cands)} base settings)' if joint_top else ''}")
        params[name] = {**b, 'merge_bg': bg, 'merge_area': ar}
    return params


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
    p.add_argument('--counter', choices=['v6', 'v8', 'centre'],
                   help="defaults to --arch; 'centre' counts centre-heatmap peaks (models trained with --centre-head)")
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
    p.add_argument('--lens-merge', nargs='?', const='fixed', choices=['fixed', 'joint'], default=None,
                   help="also tune the red-cell lens merge on the tuning split (Phase 2 counter). 'fixed' keeps "
                        "the base params; 'joint' re-picks them with the merge among the 20 best no-merge "
                        "settings. Merge settings already in a --params file are kept")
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
    tune_records = None
    if a.params is not None:
        if counter == 'v6' and not a.params.endswith('.json'):
            params = {name: float(a.params) for name in CLASS_MAPPING.values()}
        else:
            with open(a.params) as f:
                params = json.load(f)
        tuned_on = None
    elif a.tune_on != 'none':
        print(f"Tuning counting parameters per class on '{a.tune_on}':")
        tune_records = records_for(a.tune_on, exclude=a.tune_exclude_source)
        params = tune(tune_records, count_fn, search_space(counter, a.img_size))
        tuned_on = a.tune_on
    else:
        params = ({name: 0.1 for name in CLASS_MAPPING.values()} if counter == 'v6'
                  else scale_params(DEFAULT_PARAMS, a.img_size))
        tuned_on = None

    if a.lens_merge and counter == 'v8' and 'merge_bg' not in params['RBC']:
        if a.tune_on == 'none':
            raise SystemExit('--lens-merge needs a tuning split (--tune-on val)')
        if tune_records is None:
            print(f"Tuning the lens merge on '{a.tune_on}' "
                  f"({'with the base parameters' if a.lens_merge == 'joint' else 'base parameters fixed'}):")
            tune_records = records_for(a.tune_on, exclude=a.tune_exclude_source)
        params = tune_merge(tune_records, params, count_fn=count_fn, space=search_space(counter, a.img_size),
                            joint_top=20 if a.lens_merge == 'joint' else 0)
        tuned_on = tuned_on or f'{a.tune_on} (lens merge{" + base, joint" if a.lens_merge == "joint" else " only"})'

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
