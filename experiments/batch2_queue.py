"""Phase 2, batch 2: stain-colour augmentation (second robustness route) and extra seeds.

Same behaviour as phase2_queue: safe to stop at any time, rerun to continue.

    .venv/Scripts/python -m experiments.batch2_queue            # run or resume
    .venv/Scripts/python -m experiments.batch2_queue --status
"""
import os

from experiments.phase2_queue import EPOCHS, main, train_done

SOURCES = ['Raabin-WBC', 'BCCD', 'BCDD', 'PBC']   # most colour-shifted first


def steps():
    s = []
    for src in SOURCES:
        t = src.replace('-', '')
        out = f'checkpoints/loso_coloraug_{t}'
        s.append((f'train loso_coloraug {src}', lambda o=out: train_done(o),
                  ['-m', 'models.v8_EAU_Net.train', '--epochs', str(EPOCHS), '--exclude-source', src,
                   '--color-aug', '--out', out], f'loso_coloraug_{t}'))
        ev = f'{out}/eval_unseen.json'
        s.append((f'eval loso_coloraug {src}', lambda e=ev: os.path.exists(e),
                  ['-m', 'models.v8_EAU_Net.evaluate', '--arch', 'v8', '--weights', f'{out}/best.pth',
                   '--tune-exclude-source', src, '--split', 'train,val,test', '--source', src, '--out', ev],
                  f'loso_coloraug_{t}_eval'))
    for seed in (1, 2):
        for tag, extra in [('v8', []), ('v8_sam', ['--masks', 'pseudo_masks_v8_sam'])]:
            out = f'checkpoints/{tag}_seed{seed}'
            s.append((f'train {tag} seed {seed}', lambda o=out: train_done(o),
                      ['-m', 'models.v8_EAU_Net.train', '--epochs', str(EPOCHS), '--seed', str(seed), *extra,
                       '--out', out], f'{tag}_seed{seed}'))
            ev = f'{out}/eval_test.json'
            s.append((f'eval {tag} seed {seed}', lambda e=ev: os.path.exists(e),
                      ['-m', 'models.v8_EAU_Net.evaluate', '--arch', 'v8', '--weights', f'{out}/best.pth', '--out', ev],
                      f'{tag}_seed{seed}_eval'))
    return s


if __name__ == '__main__':
    main(steps, 'checkpoints/batch2')
