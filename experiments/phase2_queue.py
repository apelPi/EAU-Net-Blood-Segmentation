"""Phase 2 experiment queue: safe to stop at any time and restart with the same command.

Each step is skipped when its output already exists. A training step that was interrupted
continues from its last saved epoch (train.py --resume restores optimizer, schedule and best score).

    .venv/Scripts/python -m experiments.phase2_queue            # run or resume
    .venv/Scripts/python -m experiments.phase2_queue --status   # show what is done

To pause: close the window, or stop the python processes. At most the current epoch is lost.
"""
import argparse
import os
import subprocess
import sys

import torch

PY = sys.executable
LOG = 'checkpoints/phase2'
SOURCES = ['BCCD', 'BCDD', 'PBC', 'Raabin-WBC']
EPOCHS = 50


def train_done(out):
    p = os.path.join(out, 'last.pth')
    if not os.path.exists(p):
        return False
    return torch.load(p, map_location='cpu', weights_only=False).get('epoch', 0) >= EPOCHS


def steps():
    s = [('SAM pseudo-masks', lambda: len(os.listdir('data/TXL-PBC_Dataset/TXL-PBC/pseudo_masks_v8_sam/test'))
          >= 252 if os.path.isdir('data/TXL-PBC_Dataset/TXL-PBC/pseudo_masks_v8_sam/test') else False,
          ['-m', 'models.v8_EAU_Net.pseudo_masks', '--rbc', 'sam'], 'sam_masks')]
    s.append(('train v8_sam', lambda: train_done('checkpoints/v8_sam'),
              ['-m', 'models.v8_EAU_Net.train', '--epochs', str(EPOCHS), '--masks', 'pseudo_masks_v8_sam',
               '--out', 'checkpoints/v8_sam'], 'v8_sam_train'))
    s.append(('eval v8_sam', lambda: os.path.exists('checkpoints/v8_sam/eval_test.json'),
              ['-m', 'models.v8_EAU_Net.evaluate', '--arch', 'v8', '--weights', 'checkpoints/v8_sam/best.pth',
               '--out', 'checkpoints/v8_sam/eval_test.json'], 'v8_sam_eval'))
    s.append(('eval v8_sam vs ellipse masks', lambda: os.path.exists('checkpoints/v8_sam/eval_test_vs_ellipse_masks.json'),
              ['-m', 'models.v8_EAU_Net.evaluate', '--arch', 'v8', '--weights', 'checkpoints/v8_sam/best.pth',
               '--masks', 'pseudo_masks_v8', '--out', 'checkpoints/v8_sam/eval_test_vs_ellipse_masks.json'], 'v8_sam_eval_ellipse'))
    for src in SOURCES:
        t = src.replace('-', '')
        for tag, extra in [('loso_reinhard', ['--stain', 'reinhard']), ('loso', [])]:
            out = f'checkpoints/{tag}_{t}'
            if tag == 'loso' and src == 'BCCD':
                out = 'checkpoints/v8_loso_bccd'          # done in Phase 1
            s.append((f'train {tag} {src}', lambda o=out: train_done(o),
                      ['-m', 'models.v8_EAU_Net.train', '--epochs', str(EPOCHS), '--exclude-source', src, *extra, '--out', out],
                      f'{tag}_{t}'))
            ev = f'{out}/eval_unseen.json' if out != 'checkpoints/v8_loso_bccd' else f'{out}/eval_bccd_unseen.json'
            s.append((f'eval {tag} {src}', lambda e=ev: os.path.exists(e),
                      ['-m', 'models.v8_EAU_Net.evaluate', '--arch', 'v8', '--weights', f'{out}/best.pth',
                       '--tune-exclude-source', src, '--split', 'train,val,test', '--source', src, '--out', ev], f'{tag}_{t}_eval'))
        seen = f'checkpoints/v8/eval_{t}_all_seen.json' if src != 'BCCD' else 'checkpoints/v8/eval_bccd_all_seen.json'
        s.append((f'eval seen {src}', lambda e=seen: os.path.exists(e),
                  ['-m', 'models.v8_EAU_Net.evaluate', '--arch', 'v8', '--weights', 'checkpoints/v8/final.pth',
                   '--tune-exclude-source', src, '--split', 'train,val,test', '--source', src, '--out', seen], f'seen_{t}_eval'))
    return s


def main(plan_fn=None, log_dir=None):
    global LOG
    LOG = log_dir or LOG
    a = argparse.ArgumentParser()
    a.add_argument('--status', action='store_true')
    args = a.parse_args()
    os.makedirs(LOG, exist_ok=True)
    plan = (plan_fn or steps)()
    for name, done, _, _ in plan:
        print(('[done] ' if done() else '[todo] ') + name)
    if args.status:
        return
    env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
    for name, done, cmd, log in plan:
        if done():
            continue
        if cmd[1] in ('models.v8_EAU_Net.train', 'models.hemapeak.train') and os.path.exists(os.path.join(cmd[cmd.index('--out') + 1], 'last.pth')):
            cmd = cmd + ['--resume']
        print(f'>>> {name}', flush=True)
        with open(os.path.join(LOG, log + '.log'), 'a', encoding='utf-8') as f:
            rc = subprocess.call([PY] + cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        if rc != 0 or not done():
            print(f'!!! {name} did not finish (exit {rc}); see {LOG}/{log}.log. Fix, then rerun to continue.')
            return
    print('ALL DONE')


if __name__ == '__main__':
    main()
