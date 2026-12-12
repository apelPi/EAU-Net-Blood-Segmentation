"""LaTeX tables for the validation of HemaPeak (report chapter 5), built only from result JSONs.

    .venv/Scripts/python -m experiments.figures.hemapeak_tables            # tables from existing results
    .venv/Scripts/python -m experiments.figures.hemapeak_tables --timing   # first measure speed (GPU idle!)

Writes report/MTP_Report_E2_revised/chapters/5/tables/p*.tex and prints a summary of every number used.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import torch

OUT = 'report/MTP_Report_E2_revised/chapters/5/tables'
P = 'checkpoints/proposal'
SOURCES = [('BCCD', 'BCCD'), ('BCDD', 'BCDD'), ('PBC', 'PBC'), ('Raabin-WBC', 'RaabinWBC')]
CLS = ['RBC', 'WBC', 'Platelet']
TIMING = f'{P}/timing.json'


def js(path):
    return json.load(open(path)) if os.path.exists(path) else None


def nparams(weights, skip=('edge_head',)):
    ck = torch.load(weights, map_location='cpu', weights_only=False)
    sd = ck.get('model', ck.get('state_dict', ck))
    return sum(v.numel() for k, v in sd.items()
               if v.dtype.is_floating_point and 'running' not in k and not k.startswith(skip)) / 1e6


def ms(x, d=2):
    return f'{x:.{d}f}'


def pm(vals, d=2):
    return f'{np.mean(vals):.{d}f} $\\pm$ {np.std(vals, ddof=1):.{d}f}' if len(vals) > 1 else f'{vals[0]:.{d}f}'


def table(name, caption, label, cols, header, rows, note=None):
    lines = [r'\begin{table}[!htb]', rf'\caption{{{caption}}}', rf'\label{{{label}}}', r'\begin{center}', r'\footnotesize',
             r'\renewcommand{\arraystretch}{1.15}', rf'\begin{{tabular}}{{{cols}}}', r'\hline',
             ' & '.join(rf'\textbf{{{h}}}' for h in header) + r' \\', r'\hline\hline']
    for i, r in enumerate(rows):
        lines.append(' & '.join(r) + r' \\' + (r' \hline' if i < len(rows) - 1 else ''))
    lines += [r'\hline', r'\end{tabular}', r'\end{center}']
    if note:
        lines += [rf'{{\footnotesize {note}\par}}']
    lines += [r'\end{table}', '']
    with open(os.path.join(OUT, name), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


# ---------------------------------------------------------------- P1 ladder
LADDER = [('A', 'EAU-Net + centre head (E14)', 'checkpoints/v8_centre'),
          ('B', 'A without AWARE and attention gates', f'{P}/B_noaware_noatt'),
          ('C', 'B at half width', f'{P}/C_w32'),
          ('D', 'C without the edge loss', f'{P}/D_w32_noedge'),
          ('E', 'D with the size head (HemaPeak, no colour aug.)', f'{P}/E_size'),
          ('F', 'E with colour augmentation (HemaPeak)', f'{P}/F_full')]


def p1(summary):
    rows = []
    for k, desc, d in LADDER:
        r = js(f'{d}/eval_test.json')
        if r is None:
            continue
        c = r['classes']
        rbc = c['RBC']
        rows.append([k, desc, ms(nparams(f'{d}/best.pth'), 1), ms(r['mDice'], 3),
                     f"{ms(rbc['count_mae'])} [{ms(rbc['count_mae_ci95'][0])}, {ms(rbc['count_mae_ci95'][1])}]",
                     ms(c['WBC']['count_mae']), ms(c['Platelet']['count_mae'])])
        summary[f'P1 {k}'] = rows[-1][2:]
    table('p1_ladder.tex', 'P1: one change per step from EAU-Net + centres to HemaPeak (test split, seed 42, 95\\% CI)',
          'tab:p1_ladder', '|C{0.5cm}|L{4.9cm}|C{1.1cm}|C{1.0cm}|C{2.4cm}|C{0.9cm}|C{0.9cm}|',
          ['Step', 'Model', 'Params (M)', 'mDice', 'RBC error', 'WBC', 'PLT'], rows,
          'Count error is the mean absolute error per image; WBC and PLT errors are low for every step.')


# ---------------------------------------------------------------- P2 seeds
def p2(summary):
    groups = [('EAU-Net (watershed counter)', ['checkpoints/v8/eval_test_final_ci.json', 'checkpoints/v8_seed1/eval_test.json',
                                               'checkpoints/v8_seed2/eval_test.json'], 'checkpoints/v8/final.pth'),
              ('EAU-Net + centre head', [f'checkpoints/v8_centre{s}/eval_test.json' for s in ('', '_seed1', '_seed2')],
               'checkpoints/v8_centre/best.pth'),
              ('HemaPeak', [f'{P}/F_full{s}/eval_test.json' for s in ('', '_seed1', '_seed2')], f'{P}/F_full/best.pth')]
    rows = []
    for name, files, w in groups:
        rs = [js(f) for f in files if os.path.exists(f)]
        if not rs:
            continue
        per = {c: [r['classes'][c]['count_mae'] for r in rs] for c in CLS}
        dice = [r['mDice'] for r in rs]
        rows.append([name, ms(nparams(w), 1), str(len(rs)), pm(dice, 3), pm(per['RBC']),
                     ', '.join(ms(v) for v in per['RBC']), pm(per['WBC'], 3), pm(per['Platelet'], 3)])
        summary[f'P2 {name}'] = rows[-1][1:]
    table('p2_seeds.tex', 'P2: HemaPeak against EAU-Net on the TXL-PBC test split, three training seeds (mean $\\pm$ std)',
          'tab:p2_seeds', '|L{3.3cm}|C{0.9cm}|C{0.5cm}|C{1.7cm}|C{1.6cm}|C{2.0cm}|C{1.6cm}|C{1.6cm}|',
          ['Model', 'Params (M)', 'Runs', 'mDice', 'RBC error', 'RBC per seed', 'WBC error', 'PLT error'], rows)


# ---------------------------------------------------------------- P3 unseen
def p3(summary):
    e10 = js('report/MTP_Report_E2_revised/figures/rq2_three_seeds.json')
    rows, hp_all, ca_all, un_all = [], [], [], []
    for i, (src, t) in enumerate(SOURCES):
        r = js(f'{P}/F_loso_{t}/eval_test_unseen.json')
        hp = r['classes']['RBC']['count_mae'] if r else None
        row = [src]
        for key in ('Seen', 'Unseen', '+ Reinhard', '+ Colour aug.'):
            v = (e10 or {}).get(key)
            row.append(pm(v[i]) if v else '--')
        row.append(f"\\textbf{{{ms(hp)}}}" if hp is not None else '--')
        if r:
            ci = r['classes']['RBC']['count_mae_ci95']
            row.append(f'[{ms(ci[0])}, {ms(ci[1])}]')
            hp_all.append(hp)
            if e10:
                ca_all.append(np.mean(e10['+ Colour aug.'][i]))
                un_all.append(np.mean(e10['Unseen'][i]))
        else:
            row.append('--')
        rows.append(row)
    if len(hp_all) == 4:
        rows.append(['Mean', ms(np.mean([np.mean(v) for v in e10['Seen']])), ms(np.mean(un_all)),
                     ms(np.mean([np.mean(v) for v in e10['+ Reinhard']])), ms(np.mean(ca_all)),
                     f'\\textbf{{{ms(np.mean(hp_all))}}}', ''])
    summary['P3'] = rows
    table('p3_unseen.tex', 'P3: red-cell count error on a laboratory left out of training. EAU-Net columns are E10 '
          '(watershed, three seeds); HemaPeak is one seed',
          'tab:p3_unseen', '|L{1.8cm}|C{1.6cm}|C{1.6cm}|C{1.6cm}|C{1.6cm}|C{1.3cm}|C{1.6cm}|',
          ['Held-out source', 'EAU-Net seen', 'EAU-Net unseen', '+ Reinhard', '+ Colour aug.', 'HemaPeak unseen',
           'HemaPeak 95\\% CI'], rows)


# ---------------------------------------------------------------- P4 new outputs
def p4(summary):
    r = js(f'{P}/F_full/eval_test.json')
    if not r or 'hemapeak' not in r:
        return
    h = r['hemapeak']
    rows = []
    for c, n in zip(CLS, ('Red cells', 'White cells', 'Platelets')):
        d, s = h['detection'][c], h['diameter_error'][c]
        rows.append([n, str(d['cells']), ms(d['precision'], 3), ms(d['recall'], 3), ms(d['f1'], 3),
                     f"{100 * s['median']:.1f}\\%" if s['median'] is not None else '--',
                     f"{100 * s['within_10pct']:.0f}\\%" if s['within_10pct'] is not None else '--'])
    summary['P4 detection'] = rows
    summary['P4 review'] = h['review_flag']
    table('p4_outputs.tex', 'P4: cell detection and predicted diameters of HemaPeak (test split, seed 42). A predicted '
          'centre is correct if it lies within half the box diameter of an unmatched box of the same class',
          'tab:p4_outputs', '|L{2.0cm}|C{1.2cm}|C{1.5cm}|C{1.2cm}|C{1.0cm}|C{2.2cm}|C{2.2cm}|',
          ['Class', 'Cells', 'Precision', 'Recall', 'F1', 'Median diameter error', 'Diameters within 10\\%'], rows)


# ---------------------------------------------------------------- P5 cost
def tta_forward(model, x, T):
    fwd = getattr(model, 'deploy', model)    # HemaPeak: only the heads used at inference
    outs = []
    for k in range(T):
        t = x.flip(-1) if k >= 4 else x
        outs.append(fwd(torch.rot90(t, k % 4, (2, 3))))
    return outs


@torch.no_grad()
def measure_timing():
    DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    from models.hemapeak.model import load
    from models.v8_EAU_Net.centres import find_peaks
    from models.v8_EAU_Net.dataset import TXLPBCDataset, eval_transform
    from models.v8_EAU_Net.evaluate import build_model
    from models.v8_EAU_Net.counting import count_instances
    from models.v8_EAU_Net.inference import predict
    res = {}
    models = {'EAU-Net': build_model('v8', 'checkpoints/v8/final.pth', DEV),
              'EAU-Net + centres': build_model('v8', 'checkpoints/v8_centre/best.pth', DEV),
              'HemaPeak': load(f'{P}/F_full/best.pth', DEV)[0]}
    for name, m in models.items():
        m.eval()
        r = {}
        for dev in ('cuda', 'cpu'):
            if dev == 'cuda' and not torch.cuda.is_available():
                continue
            m.to(dev)
            x = torch.randn(1, 3, 256, 256, device=dev)
            for T in ((1, 8) if dev == 'cuda' else (1,)):
                for _ in range(3):
                    tta_forward(m, x, T)
                if dev == 'cuda':
                    torch.cuda.synchronize()
                n = 30 if dev == 'cuda' else 10
                t0 = time.perf_counter()
                for _ in range(n):
                    tta_forward(m, x, T)
                if dev == 'cuda':
                    torch.cuda.synchronize()
                r[f'{dev}_tta{T}_ms'] = 1000 * (time.perf_counter() - t0) / n
        m.to(DEV)
        res[name] = r
    # counting step on the CPU (after the network), averaged over the test images
    ds = TXLPBCDataset('data/TXL-PBC_Dataset/TXL-PBC', 'test', eval_transform(256))
    ws = json.load(open('checkpoints/v8/eval_test_final_ci.json'))['params']['RBC']
    hp = json.load(open(f'{P}/F_full/eval_test.json'))['params']['RBC']
    from models.hemapeak.evaluate import predict_all
    t_ws, t_pk = [], []
    for i in range(0, len(ds), 4):
        img = ds[i][0][None].to(DEV)
        seg, edge = predict(models['EAU-Net'], img, tta=1)
        fg, e = seg.argmax(1)[0].cpu().numpy() == 1, edge[0, 0].cpu().numpy()
        t0 = time.perf_counter(); count_instances(fg, e, **ws); t_ws.append(time.perf_counter() - t0)
        s2, c2, _ = predict_all(models['HemaPeak'], img, 1)
        m2 = (s2[0].argmax(0).cpu().numpy() == 1) if hp['in_mask'] else None
        h2 = c2[0, 0].cpu().numpy()
        t0 = time.perf_counter(); find_peaks(h2, hp['thresh'], hp['kernel'], m2); t_pk.append(time.perf_counter() - t0)
    res['counting_ms'] = {'watershed': 1000 * float(np.mean(t_ws)), 'peaks': 1000 * float(np.mean(t_pk))}
    res['device'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    json.dump(res, open(TIMING, 'w'), indent=1)
    print(json.dumps(res, indent=1))


def p5(summary):
    t = js(TIMING)
    if not t:
        return
    w = {'EAU-Net': 'checkpoints/v8/final.pth', 'EAU-Net + centres': 'checkpoints/v8_centre/best.pth',
         'HemaPeak': f'{P}/F_full/best.pth'}
    rows = []
    for name in w:
        r = t[name]
        cnt = t['counting_ms']['watershed' if name == 'EAU-Net' else 'peaks']
        mb = nparams(w[name]) * 4
        rows.append([name, ms(nparams(w[name]), 1), ms(mb, 0), ms(r['cuda_tta1_ms'], 1), ms(r['cuda_tta8_ms'], 1),
                     ms(r['cpu_tta1_ms'], 0), ms(cnt, 1), 'Watershed' if name == 'EAU-Net' else 'Peaks'])
    summary['P5'] = rows
    table('p5_cost.tex', f"P5: size and speed for one $256\\times256$ image (GPU: {t['device']}; CPU: one process, "
          'PyTorch default threads). Counting time is the post-processing of the red-cell class on the CPU',
          'tab:p5_cost', '|L{2.8cm}|C{1.1cm}|C{1.3cm}|C{1.3cm}|C{1.3cm}|C{1.3cm}|C{1.3cm}|C{1.4cm}|',
          ['Model', 'Params (M)', 'Weights FP32 (MB)', 'GPU, 1 view (ms)', 'GPU, 8 views (ms)', 'CPU, 1 view (ms)',
           'Counting (ms)', 'Counter'], rows)


# ---------------------------------------------------------------- P6 adaptation
def p6(summary):
    e15 = js('checkpoints/continual/summary_plain_RBC.json')
    rows = []
    for src, t in SOURCES:
        none = js(f'{P}/adapt/{t}/none_k0_s0.json')
        reps = [js(f) for f in sorted(glob.glob(f'{P}/adapt/{t}/replay_k5_s*.json'))]
        if not none:
            continue
        new = [r['new']['RBC']['mae'] for r in reps]
        old = [r['old']['RBC']['mae'] for r in reps]
        e = (e15 or {}).get(src)
        rows.append([src,
                     ms(e['none']['new']) if e else '--', ms(e['replay_k5']['new']) if e else '--',
                     f"{ms(e['replay_k5']['old'] - e['none']['old'])}" if e else '--',
                     ms(none['new']['RBC']['mae']), pm(new) if new else '--',
                     ms(np.mean(old) - none['old']['RBC']['mae']) if old else '--',
                     str(int(np.mean([r['seconds'] for r in reps]))) if reps else '--'])
    summary['P6'] = rows
    table('p6_adapt.tex', 'P6: adapting to a left-out laboratory with five labelled images and replay (400 steps). '
          'Red-cell error on the new source; forgetting is the change in error on the earlier sources. '
          'Replay columns are the mean of three draws of the five images',
          'tab:p6_adapt', '|L{1.8cm}|C{1.3cm}|C{1.5cm}|C{1.3cm}|C{1.3cm}|C{1.9cm}|C{1.3cm}|C{1.1cm}|',
          ['New source', 'EAU-Net unadapted', 'EAU-Net replay', 'EAU-Net forgetting', 'HemaPeak unadapted',
           'HemaPeak replay', 'HemaPeak forgetting', 'Time (s)'], rows)


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--timing', action='store_true')
    args = a.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if args.timing:
        measure_timing()
    summary = {}
    for f in (p1, p2, p3, p4, p5, p6):
        f(summary)
    for k, v in summary.items():
        print(k, v)


if __name__ == '__main__':
    main()
