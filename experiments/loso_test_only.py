"""Leave-one-source-out re-scored on each source's TEST-split images only.

The original table scored every model on all of a source's images (train + val + test). For the
"seen" model (checkpoints/v8/final.pth) about 70% of those were its own training images, which
flatters it. Here every model is scored on the same held-out test images. Models and counting
parameters are unchanged: the params are read from the original eval JSONs (tuned on val without
the held-out source), so only the scored images differ.

    python -m experiments.loso_test_only            # run missing evals, then print the table
"""
import json
import os
import subprocess
import sys

import numpy as np

SOURCES = ['BCCD', 'BCDD', 'PBC', 'Raabin-WBC']
OUT_DIR = 'checkpoints/loso_test_only'


def models(src):
    t = src.replace('-', '')
    seen = 'checkpoints/v8/eval_bccd_all_seen.json' if src == 'BCCD' else f'checkpoints/v8/eval_{t}_all_seen.json'
    unseen = 'checkpoints/v8_loso_bccd/eval_bccd_unseen.json' if src == 'BCCD' else f'checkpoints/loso_{t}/eval_unseen.json'
    return {'seen': seen, 'unseen': unseen,
            'unseen + Reinhard': f'checkpoints/loso_reinhard_{t}/eval_unseen.json',
            'unseen + colour aug': f'checkpoints/loso_coloraug_{t}/eval_unseen.json'}


def run(src, name, orig):
    tag = f"{src.replace('-', '')}_{name.replace(' + ', '_').replace(' ', '')}"
    out = os.path.join(OUT_DIR, f'{tag}.json')
    if not os.path.exists(out):
        d = json.load(open(orig))
        pfile = os.path.join(OUT_DIR, f'{tag}_params.json')
        json.dump(d['params'], open(pfile, 'w'), indent=1)
        subprocess.run([sys.executable, '-m', 'models.v8_EAU_Net.evaluate', '--arch', 'v8', '--weights', d['weights'],
                        '--split', 'test', '--source', src, '--params', pfile, '--out', out], check=True)
    return json.load(open(out))


def paired(a, b, n_boot=2000):
    """Paired bootstrap of MAE(b) - MAE(a) over the same images. Returns (diff, lo, hi)."""
    a, b = np.abs(a), np.abs(b)
    idx = np.random.default_rng(0).integers(0, len(a), (n_boot, len(a)))
    d = b[idx].mean(1) - a[idx].mean(1)
    return float(b.mean() - a.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    summary = {}
    for src in SOURCES:
        res = {name: run(src, name, orig) for name, orig in models(src).items()}
        n = res['seen']['n_images']
        print(f"\n{src}: {n} test images")
        print(f"  {'model':<22}{'RBC MAE [95% CI]':<24}{'bias':>7}{'WBC':>8}{'PLT':>8}   RBC vs seen (paired)")
        seen_e = np.array(res['seen']['classes']['RBC']['per_image_error'])
        summary[src] = {'n_images': n}
        for name, r in res.items():
            c = r['classes']
            rbc = c['RBC']
            e = np.array(rbc['per_image_error'])
            cmp = '' if name == 'seen' else '{:+.2f} [{:+.2f}, {:+.2f}]'.format(*paired(seen_e, e))
            print(f"  {name:<22}{rbc['count_mae']:.2f} [{rbc['count_mae_ci95'][0]:.2f}, {rbc['count_mae_ci95'][1]:.2f}]"
                  f"{'':<6}{rbc['count_bias']:>+7.2f}{c['WBC']['count_mae']:>8.3f}{c['Platelet']['count_mae']:>8.3f}   {cmp}")
            summary[src][name] = {'rbc_mae': rbc['count_mae'], 'rbc_ci95': rbc['count_mae_ci95'], 'rbc_bias': rbc['count_bias'],
                                  'wbc_mae': c['WBC']['count_mae'], 'plt_mae': c['Platelet']['count_mae'],
                                  'rbc_vs_seen': None if name == 'seen' else paired(seen_e, e)}
    json.dump(summary, open(os.path.join(OUT_DIR, 'summary.json'), 'w'), indent=1)
    print(f"\nSaved -> {OUT_DIR}/summary.json")


if __name__ == '__main__':
    main()
