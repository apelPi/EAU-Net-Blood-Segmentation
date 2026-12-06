"""Batch 4: lens-merge check, learned cell centres (Phase 3, P1) and multi-seed leave-one-source-out (P3).

Same behaviour as phase2_queue: safe to stop at any time, rerun to continue.

    .venv/Scripts/python -m experiments.batch4_queue            # run or resume
    .venv/Scripts/python -m experiments.batch4_queue --status

Order:
  1. Lens merge on the three ellipse seeds, fixed and joint tuning (experiments/lens_merge_eval.py).
  2. EAU-Net + centre head, seeds 42, 1, 2. Each is evaluated twice on the test split: counting
     centre-heatmap peaks, and counting with the Phase 2 watershed + lens merge (so the effect of the
     extra head on the masks/edges is separated from the counting method). Seed 42 is also scored on all
     BCDD images with the leave-one-source-out tuning protocol (compare checkpoints/v8: 3.17).
  3. Continual learning for a new source (experiments/continual.py): k = 0, 5, 20 labelled images,
     fine-tuning / replay / EWC / LwF, three image-selection seeds, all four sources.
  4. Seeds 1 and 2 of the leave-one-source-out models (no normalisation, Reinhard, colour augmentation)
     and of the "seen" comparison, scored on each source's test split with counting parameters tuned on
     val images without that source (same protocol as experiments/loso_test_only.py).
"""
import os

from experiments.phase2_queue import EPOCHS, main, train_done

SOURCES = ['Raabin-WBC', 'BCCD', 'BCDD', 'PBC']
EV = ['-m', 'models.v8_EAU_Net.evaluate', '--arch', 'v8']


def centre(seed):
    out = 'checkpoints/v8_centre' if seed == 42 else f'checkpoints/v8_centre_seed{seed}'
    tag = os.path.basename(out)
    s = [(f'train {tag}', lambda o=out: train_done(o),
          ['-m', 'models.v8_EAU_Net.train', '--epochs', str(EPOCHS), '--seed', str(seed), '--centre-head', '--out', out],
          tag),
         (f'eval {tag} test (centre peaks)', lambda e=f'{out}/eval_test.json': os.path.exists(e),
          EV + ['--weights', f'{out}/best.pth', '--counter', 'centre', '--out', f'{out}/eval_test.json'], f'{tag}_eval'),
         (f'eval {tag} test (watershed + lens merge)', lambda e=f'{out}/eval_test_watershed.json': os.path.exists(e),
          EV + ['--weights', f'{out}/best.pth', '--counter', 'v8', '--lens-merge', 'joint',
                '--out', f'{out}/eval_test_watershed.json'], f'{tag}_eval_ws')]
    if seed == 42:
        ev = f'{out}/eval_BCDD_all_seen.json'
        s.append((f'eval {tag} BCDD all', lambda e=ev: os.path.exists(e),
                  EV + ['--weights', f'{out}/best.pth', '--counter', 'centre', '--tune-exclude-source', 'BCDD',
                        '--split', 'train,val,test', '--source', 'BCDD', '--out', ev], f'{tag}_eval_bcdd'))
        s.append((f'centre analysis {tag} (per source, clumps, figure)',
                  lambda: os.path.exists('checkpoints/centre_analysis/v8_centre.json'),
                  ['-m', 'experiments.centre_analysis', '--centre', out], f'{tag}_analysis'))
    return s


def loso_seed(seed):
    s = []
    for src in SOURCES:
        t = src.replace('-', '')
        seen = f'checkpoints/v8_seed{seed}/eval_{t}_test_seen.json'
        s.append((f'eval seen seed {seed} {src} (test)', lambda e=seen: os.path.exists(e),
                  EV + ['--weights', f'checkpoints/v8_seed{seed}/best.pth', '--tune-exclude-source', src,
                        '--split', 'test', '--source', src, '--out', seen], f'seen_seed{seed}_{t}'))
        for tag, extra in [('loso', []), ('loso_reinhard', ['--stain', 'reinhard']), ('loso_coloraug', ['--color-aug'])]:
            out = f'checkpoints/{tag}_{t}_seed{seed}'
            s.append((f'train {tag} {src} seed {seed}', lambda o=out: train_done(o),
                      ['-m', 'models.v8_EAU_Net.train', '--epochs', str(EPOCHS), '--seed', str(seed),
                       '--exclude-source', src, *extra, '--out', out], f'{tag}_{t}_seed{seed}'))
            ev = f'{out}/eval_test_unseen.json'
            s.append((f'eval {tag} {src} seed {seed} (test)', lambda e=ev: os.path.exists(e),
                      EV + ['--weights', f'{out}/best.pth', '--tune-exclude-source', src, '--split', 'test',
                            '--source', src, '--out', ev], f'{tag}_{t}_seed{seed}_eval'))
    return s


def continual():
    """experiments/continual.py: adapt each unseen-source model to k labelled images of its source."""
    s = []
    for src in ['BCCD', 'BCDD', 'Raabin-WBC', 'PBC']:
        t = src.replace('-', '')
        runs = [('none', 0, 0)] + [(m, k, sd) for k in (5, 20) for m in ('ft', 'replay', 'ewc', 'lwf') for sd in (0, 1, 2)]
        for m, k, sd in runs:
            out = f'checkpoints/continual/plain/{t}/{m}_k{k}_s{sd}.json'
            s.append((f'continual {src} {m} k={k} seed {sd}', lambda o=out: os.path.exists(o),
                      ['-m', 'experiments.continual', '--source', src, '--k', str(k), '--method', 'ft' if m == 'none' else m,
                       '--seed', str(sd), '--out', out], f'continual_{t}'))
    return s


def steps():
    s = [('lens merge, 3 seeds (fixed + joint tuning)',
          lambda: os.path.exists('checkpoints/lens_merge/BCDD_all_seed2_joint_merge.json'),
          ['-m', 'experiments.lens_merge_eval'], 'lens_merge')]
    for seed in (42, 1, 2):
        s += centre(seed)
    s += continual()
    for seed in (1, 2):
        s += loso_seed(seed)
    return s


if __name__ == '__main__':
    main(steps, 'checkpoints/batch4')
