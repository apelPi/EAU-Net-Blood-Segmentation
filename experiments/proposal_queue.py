"""Proposed architecture (HemaPeak): step-by-step ablation from EAU-Net + learned centres.

Each step changes one thing, every model is trained with seed 42 and the Table-3.x recipe, and is
scored on the TXL-PBC test split by counting centre peaks (counting settings tuned on val).

    .venv/Scripts/python -m experiments.proposal_queue            # run or resume
    .venv/Scripts/python -m experiments.proposal_queue --status

  A  EAU-Net + centre head (exists: checkpoints/v8_centre)
  B  A without the AWARE bottleneck and the attention gates
  C  B at half width (base 32)
  D  C without the auxiliary edge loss
  E  HemaPeak: plain U-Net (base 32) + class, centre and size heads (+ auxiliary edges if C beats D)
  F  E + colour augmentation (the full proposal), seeds 42 / 1 / 2, and leave-one-source-out
"""
import os

from experiments.phase2_queue import EPOCHS, main, train_done

V8 = ['-m', 'models.v8_EAU_Net.train', '--epochs', str(EPOCHS), '--seed', '42', '--centre-head']
EV = ['-m', 'models.v8_EAU_Net.evaluate', '--arch', 'v8', '--counter', 'centre']
HP = ['-m', 'models.hemapeak.train', '--epochs', str(EPOCHS)]
HEV = ['-m', 'models.hemapeak.evaluate']
SOURCES = ['Raabin-WBC', 'BCCD', 'BCDD', 'PBC']


def v8_step(tag, extra):
    out = f'checkpoints/proposal/{tag}'
    return [(f'train {tag}', lambda o=out: train_done(o), V8 + extra + ['--out', out], tag),
            (f'eval {tag} test', lambda e=f'{out}/eval_test.json': os.path.exists(e),
             EV + ['--weights', f'{out}/best.pth', '--out', f'{out}/eval_test.json'], f'{tag}_eval')]


def hp_step(tag, extra, seed=42, exclude=None):
    out = f'checkpoints/proposal/{tag}'
    train = HP + ['--seed', str(seed), *extra, '--out', out] + (['--exclude-source', exclude] if exclude else [])
    if exclude:
        ev = f'{out}/eval_test_unseen.json'
        evc = HEV + ['--weights', f'{out}/best.pth', '--tune-exclude-source', exclude, '--split', 'test',
                     '--source', exclude, '--out', ev]
    else:
        ev = f'{out}/eval_test.json'
        evc = HEV + ['--weights', f'{out}/best.pth', '--out', ev]
    return [(f'train {tag}', lambda o=out: train_done(o), train, tag),
            (f'eval {tag}', lambda e=ev: os.path.exists(e), evc, f'{tag}_eval')]


def steps():
    s = v8_step('B_noaware_noatt', ['--no-aware', '--no-attention'])
    s += v8_step('C_w32', ['--no-aware', '--no-attention', '--base', '32'])
    s += v8_step('D_w32_noedge', ['--no-aware', '--no-attention', '--base', '32', '--edge-weight', '0'])
    if os.environ.get('HEMAPEAK_READY'):
        edge = os.environ.get('HEMAPEAK_EDGE', '1')
        s += hp_step('E_size', ['--edge-weight', edge])
        for seed in (42, 1, 2):
            s += hp_step('F_full' if seed == 42 else f'F_full_seed{seed}', ['--edge-weight', edge, '--color-aug'], seed)
        for src in SOURCES:
            s += hp_step(f'F_loso_{src.replace("-", "")}', ['--edge-weight', edge, '--color-aug'], exclude=src)
        for src in SOURCES:
            t = src.replace('-', '')
            for k, seed in [(0, 0), (5, 0), (5, 1), (5, 2)]:
                out = f'checkpoints/proposal/adapt/{t}/{"replay" if k else "none"}_k{k}_s{seed}.json'
                s.append((f'adapt {src} k={k} seed {seed}', lambda o=out: os.path.exists(o),
                          ['-m', 'experiments.hemapeak_adapt', '--source', src, '--k', str(k), '--seed', str(seed)],
                          f'adapt_{t}'))
    return s


if __name__ == '__main__':
    main(steps, log_dir='checkpoints/proposal/logs')
