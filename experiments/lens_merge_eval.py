"""Lens merge (counting.py) on the three ellipse-mask seeds, through the standard evaluate.py path.

Two tuning protocols, both on val only:
  * fixed: the base counting parameters stay as tuned without the merge (read from the existing eval
    JSON); only the merge setting is chosen.
  * joint: base parameters and merge are chosen together (among the 20 best no-merge base settings),
    so the counter with the merge gets the same tuning freedom as the one without.
The test split is scored once per protocol and compared, image by image, with the stored no-merge result.

Per source (main model, joint settings), every image of each source is scored with and without the
merge using the same base parameters. Those images include training images; that is fine for comparing
two counting rules on one model, not for comparing models.

    python -m experiments.lens_merge_eval
"""
import json
import os
import subprocess
import sys

import numpy as np

OUT = 'checkpoints/lens_merge'
SEEDS = {'seed 42 (main)': ('checkpoints/v8/final.pth', 'checkpoints/v8/eval_test_final_ci.json'),
         'seed 1': ('checkpoints/v8_seed1/best.pth', 'checkpoints/v8_seed1/eval_test.json'),
         'seed 2': ('checkpoints/v8_seed2/best.pth', 'checkpoints/v8_seed2/eval_test.json')}
SOURCES = ['BCDD', 'BCCD', 'PBC', 'Raabin-WBC']


def evaluate(out, *args):
    if not os.path.exists(out):
        subprocess.run([sys.executable, '-m', 'models.v8_EAU_Net.evaluate', '--arch', 'v8', *args, '--out', out],
                       check=True)
    return json.load(open(out))


def paired(a, b, n_boot=2000):
    """MAE(b) - MAE(a) over the same images with a 95% paired bootstrap interval."""
    a, b = np.abs(np.asarray(a, float)), np.abs(np.asarray(b, float))
    idx = np.random.default_rng(0).integers(0, len(a), (n_boot, len(a)))
    d = b[idx].mean(1) - a[idx].mean(1)
    return float(b.mean() - a.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def rbc(res):
    return np.array(res['classes']['RBC']['per_image_error'])


def test_split(summary, mode):
    print(f'\nTEST split, red cells (126 images), {mode} tuning')
    base_e, merge_e = [], []
    summary['test'][mode] = {}
    for name, (w, ref) in SEEDS.items():
        tag = name.split()[1]
        pf = os.path.join(OUT, f'params_seed{tag}.json')
        if not os.path.exists(pf):
            json.dump(json.load(open(ref))['params'], open(pf, 'w'), indent=1)
        r0 = json.load(open(ref))
        suffix = '' if mode == 'fixed' else '_joint'
        r1 = evaluate(os.path.join(OUT, f'test_seed{tag}{suffix}.json'), '--weights', w, '--params', pf,
                      '--lens-merge', mode)
        e0, e1 = rbc(r0), rbc(r1)
        base_e.append(e0)
        merge_e.append(e1)
        d = paired(e0, e1)
        p = r1['params']['RBC']
        print(f"  {name:<15} no merge {np.abs(e0).mean():.3f} (bias {e0.mean():+.2f}) -> merge {np.abs(e1).mean():.3f} "
              f"(bias {e1.mean():+.2f}) | diff {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] | {p}")
        summary['test'][mode][name] = {'no_merge': float(np.abs(e0).mean()), 'merge': float(np.abs(e1).mean()),
                                       'bias_no_merge': float(e0.mean()), 'bias_merge': float(e1.mean()),
                                       'diff': d, 'params': p,
                                       'wbc': r1['classes']['WBC']['count_mae'],
                                       'plt': r1['classes']['Platelet']['count_mae']}
    m0, m1 = np.mean([np.abs(e) for e in base_e], 0), np.mean([np.abs(e) for e in merge_e], 0)
    d = paired(m0, m1)
    a0, a1 = [float(np.abs(e).mean()) for e in base_e], [float(np.abs(e).mean()) for e in merge_e]
    print(f"  {'3 seeds':<15} no merge {np.mean(a0):.3f} +- {np.std(a0, ddof=1):.3f} -> merge {np.mean(a1):.3f} "
          f"+- {np.std(a1, ddof=1):.3f} | paired over images, seed-averaged: {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]")
    summary['test'][mode]['3 seeds'] = {'no_merge': a0, 'merge': a1, 'diff_seed_avg': d}


def per_source(summary):
    print('\nPer source, main model (joint settings), all images of each source, merge off vs on')
    w = SEEDS['seed 42 (main)'][0]
    merged = json.load(open(os.path.join(OUT, 'test_seed42_joint.json')))['params']
    plain = {k: {kk: vv for kk, vv in v.items() if kk not in ('merge_bg', 'merge_area')} for k, v in merged.items()}
    for nm, prm in (('plain', plain), ('merge', merged)):
        json.dump(prm, open(os.path.join(OUT, f'params_main_joint_{nm}.json'), 'w'), indent=1)
    for src in SOURCES:
        t = src.replace('-', '')
        r0 = evaluate(os.path.join(OUT, f'{t}_all_joint_plain.json'), '--weights', w, '--split', 'train,val,test',
                      '--source', src, '--params', os.path.join(OUT, 'params_main_joint_plain.json'))
        r1 = evaluate(os.path.join(OUT, f'{t}_all_joint_merge.json'), '--weights', w, '--split', 'train,val,test',
                      '--source', src, '--params', os.path.join(OUT, 'params_main_joint_merge.json'))
        e0, e1 = rbc(r0), rbc(r1)
        d = paired(e0, e1)
        over0, over1 = e0.clip(0).mean(), e1.clip(0).mean()
        under0, under1 = (-e0).clip(0).mean(), (-e1).clip(0).mean()
        print(f"  {src:<11} {len(e0):>4} imgs | MAE {np.abs(e0).mean():.2f} -> {np.abs(e1).mean():.2f} "
              f"[{d[1]:+.2f}, {d[2]:+.2f}] | bias {e0.mean():+.2f} -> {e1.mean():+.2f} | over/img {over0:.2f} -> {over1:.2f}"
              f" | under/img {under0:.2f} -> {under1:.2f}")
        summary['sources'][src] = {'n': len(e0), 'mae': [float(np.abs(e0).mean()), float(np.abs(e1).mean())],
                                   'bias': [float(e0.mean()), float(e1.mean())], 'diff': d,
                                   'over': [float(over0), float(over1)], 'under': [float(under0), float(under1)]}


def bcdd_every_seed(summary):
    """Is the BCDD over-count a property of all three seeds, or of the main model and its settings?"""
    print('\nBCDD, all 100 images, every seed (joint settings), merge off vs on')
    summary['bcdd_seeds'] = {}
    for name, (w, _) in SEEDS.items():
        tag = name.split()[1]
        merged = json.load(open(os.path.join(OUT, f'test_seed{tag}_joint.json')))['params']
        plain = {k: {kk: vv for kk, vv in v.items() if kk not in ('merge_bg', 'merge_area')} for k, v in merged.items()}
        res = []
        for nm, prm in (('plain', plain), ('merge', merged)):
            pf = os.path.join(OUT, f'params_seed{tag}_joint_{nm}.json')
            json.dump(prm, open(pf, 'w'), indent=1)
            res.append(rbc(evaluate(os.path.join(OUT, f'BCDD_all_seed{tag}_joint_{nm}.json'), '--weights', w,
                                    '--split', 'train,val,test', '--source', 'BCDD', '--params', pf)))
        e0, e1 = res
        d = paired(e0, e1)
        print(f"  {name:<15} MAE {np.abs(e0).mean():.2f} -> {np.abs(e1).mean():.2f} [{d[1]:+.2f}, {d[2]:+.2f}] | "
              f"bias {e0.mean():+.2f} -> {e1.mean():+.2f} | over/img {e0.clip(0).mean():.2f} -> {e1.clip(0).mean():.2f} | "
              f"base {plain['RBC']}")
        summary['bcdd_seeds'][name] = {'mae': [float(np.abs(e0).mean()), float(np.abs(e1).mean())],
                                       'bias': [float(e0.mean()), float(e1.mean())], 'diff': d,
                                       'over': [float(e0.clip(0).mean()), float(e1.clip(0).mean())],
                                       'base': plain['RBC'], 'merge': {k: merged['RBC'][k] for k in ('merge_bg', 'merge_area')}}


def main():
    os.makedirs(OUT, exist_ok=True)
    summary = {'test': {}, 'sources': {}}
    for mode in ('fixed', 'joint'):
        test_split(summary, mode)
    per_source(summary)
    bcdd_every_seed(summary)
    json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    print(f'\nSaved -> {OUT}/summary.json')


if __name__ == '__main__':
    main()
