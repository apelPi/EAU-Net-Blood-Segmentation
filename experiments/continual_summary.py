"""Summarise experiments/continual.py runs: gain on the new source and forgetting on the earlier ones.

For each source, k and method: RBC count error on the new source's test images and on the earlier
sources' test images, averaged over the image-selection seeds, with paired bootstrap intervals against
the unadapted model (k = 0) over the same test images (per-image errors averaged over seeds first).

    python -m experiments.continual_summary [--base plain]
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

SOURCES = ['BCCD', 'BCDD', 'PBC', 'Raabin-WBC']
METHODS = ['ft', 'replay', 'ewc', 'lwf']


def paired(a, b, n_boot=2000):
    a, b = np.abs(np.asarray(a, float)), np.abs(np.asarray(b, float))
    idx = np.random.default_rng(0).integers(0, len(a), (n_boot, len(a)))
    d = b[idx].mean(1) - a[idx].mean(1)
    return float(b.mean() - a.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', default='plain')
    p.add_argument('--cls', default='RBC')
    a = p.parse_args()
    summary = {}
    for src in SOURCES:
        t = src.replace('-', '')
        runs = defaultdict(list)
        for f in glob.glob(f'checkpoints/continual/{a.base}/{t}/*.json'):
            r = json.load(open(f))
            runs[(r['method'], r['k'])].append(r)
        if ('none', 0) not in runs:
            continue
        ref = runs[('none', 0)][0]
        ref_new = np.abs(ref['new'][a.cls]['per_image_error'])
        ref_old = np.abs(ref['old'][a.cls]['per_image_error'])
        print(f"\n{src}: unadapted model  new {ref_new.mean():.2f}  old {ref_old.mean():.2f}  "
              f"({len(ref_new)} new / {len(ref_old)} old test images; {a.cls} count error)")
        print(f"  {'k':>3} {'method':<7} {'seeds':>5} {'new':>6} {'gain vs none [95% CI]':>26} {'old':>6} "
              f"{'forgetting [95% CI]':>26}")
        summary[src] = {'none': {'new': float(ref_new.mean()), 'old': float(ref_old.mean())}}
        for k in (5, 20):
            for m in METHODS:
                rs = runs.get((m, k), [])
                if not rs:
                    continue
                new = np.mean([np.abs(r['new'][a.cls]['per_image_error']) for r in rs], 0)
                old = np.mean([np.abs(r['old'][a.cls]['per_image_error']) for r in rs], 0)
                g, f = paired(ref_new, new), paired(ref_old, old)
                print(f"  {k:>3} {m:<7} {len(rs):>5} {new.mean():>6.2f} {g[0]:>+8.2f} [{g[1]:+.2f}, {g[2]:+.2f}]   "
                      f"{old.mean():>6.2f} {f[0]:>+8.2f} [{f[1]:+.2f}, {f[2]:+.2f}]")
                summary[src][f'{m}_k{k}'] = {'seeds': len(rs), 'new': float(new.mean()), 'old': float(old.mean()),
                                             'gain': g, 'forgetting': f,
                                             'new_per_seed': [r['new'][a.cls]['mae'] for r in rs],
                                             'old_per_seed': [r['old'][a.cls]['mae'] for r in rs]}
    os.makedirs('checkpoints/continual', exist_ok=True)
    out = f'checkpoints/continual/summary_{a.base}_{a.cls}.json'
    json.dump(summary, open(out, 'w'), indent=1)
    print(f'\nSaved -> {out}')


if __name__ == '__main__':
    main()
