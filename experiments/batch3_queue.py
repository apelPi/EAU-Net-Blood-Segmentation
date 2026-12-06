"""Batch 3: overlap-free edge labels (BCDD over-count fix) and the Cellpose-SAM baseline.

Same behaviour as phase2_queue: safe to stop at any time, rerun to continue.

    .venv/Scripts/python -m experiments.batch3_queue            # run or resume
    .venv/Scripts/python -m experiments.batch3_queue --status

Order: outer-edge model (seed 42, same as checkpoints/v8) -> its evaluations -> Cellpose-SAM ->
two more seeds of the outer-edge model, comparable with v8 seeds 1 and 2.
"""
import os

from experiments.phase2_queue import EPOCHS, main, train_done


def outer(seed):
    out = 'checkpoints/v8_outer' if seed == 42 else f'checkpoints/v8_outer_seed{seed}'
    tag = os.path.basename(out)
    s = [(f'train {tag}', lambda o=out: train_done(o),
          ['-m', 'models.v8_EAU_Net.train', '--epochs', str(EPOCHS), '--seed', str(seed), '--edge-target', 'outer',
           '--out', out], tag),
         (f'eval {tag} test', lambda e=f'{out}/eval_test.json': os.path.exists(e),
          ['-m', 'models.v8_EAU_Net.evaluate', '--arch', 'v8', '--weights', f'{out}/best.pth',
           '--out', f'{out}/eval_test.json'], f'{tag}_eval')]
    if seed == 42:
        # Same protocol as checkpoints/v8/eval_BCDD_all_seen.json (main model: 3.17), for a like-for-like check
        ev = f'{out}/eval_BCDD_all_seen.json'
        s.append((f'eval {tag} BCDD all', lambda e=ev: os.path.exists(e),
                  ['-m', 'models.v8_EAU_Net.evaluate', '--arch', 'v8', '--weights', f'{out}/best.pth',
                   '--tune-exclude-source', 'BCDD', '--split', 'train,val,test', '--source', 'BCDD', '--out', ev],
                  f'{tag}_eval_bcdd'))
    return s


def steps():
    s = outer(42)
    s.append(('Cellpose-SAM baseline', lambda: os.path.exists('checkpoints/cellpose/eval_test.json'),
              ['-m', 'experiments.cellpose_baseline'], 'cellpose'))
    s += outer(1) + outer(2)
    return s


if __name__ == '__main__':
    main(steps, 'checkpoints/batch3')
