"""Improve the annotation kit's pre-fill and flag outlines that need a human look.

1. White cells: re-prompt MobileSAM with the whole WBC box. The new outline replaces the GrabCut
   one only when GrabCut covers too little of the cell (typically nucleus only) and SAM covers it
   plausibly.
2. Triage: every outline is checked against its annotated box. Suspect ones get the label
   '<class>_check' and a reason in their description; boxes with no outline get an ellipse
   labelled '<class>_check'. A per-image list goes to annotation/TODO.md.

The original JSONs are backed up once to annotation/images_prefill_v1/. Re-running starts from
that backup, so the script is idempotent.

    python -m experiments.annotation.prefill_triage
"""
import glob
import json
import os
import shutil

import cv2
import numpy as np

from models.v8_EAU_Net.pseudo_masks import read_yolo_boxes

DATA = 'data/TXL-PBC_Dataset/TXL-PBC'
KIT = 'annotation/images'
BACKUP = 'annotation/images_prefill_v1'
NAMES = {1: 'RBC', 2: 'WBC', 3: 'Platelet'}
CLS = {v: k for k, v in NAMES.items()}
# Coverage = outline area / area of the ellipse inscribed in the box.
COVER_OK = {'RBC': (0.6, 1.35), 'WBC': (0.65, 1.35), 'Platelet': (0.4, 1.8)}
SOLID_MIN = 0.92    # outline area / convex hull area; red and white cells are close to convex
# Misses found by eye on the rendered overlays (image stem prefix -> WBC note); the checks above
# cannot see a pale cytoplasm halo that GrabCut and SAM both left out.
MANUAL_WBC = {
    '81803eb0': 'thin cytoplasm rim left out: extend the outline to the pale granular edge',
    'd0c60b42': 'outline stops at the dark nucleus: extend to the pale granular cytoplasm halo; '
                'the jagged red-cell outline to its right may be part of this halo, check it',
}
LEAK = 0.25          # outline may extend at most this fraction of the box size beyond the box


def poly_mask(points, H, W):
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(np.array(points)).astype(np.int32)], 1)
    return m.astype(bool)


def ellipse_mask(b, H, W):
    m = np.zeros((H, W), np.uint8)
    cv2.ellipse(m, (int(round(b[1])), int(round(b[2]))), (max(1, int(b[3] / 2)), max(1, int(b[4] / 2))), 0, 0, 360, 1, -1)
    return m.astype(bool)


def solidity(points):
    c = np.array(points, np.float32)
    hull = cv2.contourArea(cv2.convexHull(c))
    return cv2.contourArea(c) / hull if hull > 0 else 1.0


def ellipse_poly(b, n=24):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([b[1] + b[3] / 2 * np.cos(t), b[2] + b[4] / 2 * np.sin(t)], 1).tolist()


def to_poly(mask):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), 1.0, True)[:, 0, :]
    return c.astype(float).tolist() if len(c) >= 3 else None


def box_iou(a, b):
    ax0, ay0, ax1, ay1 = a[1] - a[3] / 2, a[2] - a[4] / 2, a[1] + a[3] / 2, a[2] + a[4] / 2
    bx0, by0, bx1, by1 = b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2
    iw, ih = max(0, min(ax1, bx1) - max(ax0, bx0)), max(0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / (a[3] * a[4] + b[3] * b[4] - inter + 1e-9)


def leak(mask, b):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0.0
    over = max(b[1] - b[3] / 2 - xs.min(), xs.max() - (b[1] + b[3] / 2),
               b[2] - b[4] / 2 - ys.min(), ys.max() - (b[2] + b[4] / 2))
    return over / max(b[3], b[4])


def where(b, W, H):
    v = 'top' if b[2] < H / 3 else 'bottom' if b[2] > 2 * H / 3 else 'middle'
    h = 'left' if b[1] < W / 3 else 'right' if b[1] > 2 * W / 3 else 'centre'
    return 'centre' if (v, h) == ('middle', 'centre') else f'{v}-{h}' if v != 'middle' else f'middle-{h}'


def match(shapes, boxes, H, W):
    """Assign each outline to the same-class box whose ellipse it overlaps most (greedy, one-to-one)."""
    pairs = []
    masks = [poly_mask(s['points'], H, W) for s in shapes]
    ells = [ellipse_mask(b, H, W) for b in boxes]
    for si, (s, m) in enumerate(zip(shapes, masks)):
        for bi, (b, e) in enumerate(zip(boxes, ells)):
            if NAMES[b[0]] != s['label']:
                continue
            inter = (m & e).sum()
            if inter:
                pairs.append((inter / ((m | e).sum() + 1e-9), si, bi))
    s2b, used = {}, set()
    for iou, si, bi in sorted(pairs, reverse=True):
        if si not in s2b and bi not in used:
            s2b[si] = bi
            used.add(bi)
    return s2b, masks, ells


def main():
    import sys
    if os.path.exists('annotation/TODO.md') and '--force' not in sys.argv:
        raise SystemExit('annotation/TODO.md exists: rerunning would overwrite your corrections. Use --force to rebuild.')
    from ultralytics import SAM
    sam = SAM('checkpoints/sam/mobile_sam.pt')
    if not os.path.isdir(BACKUP):
        shutil.copytree(KIT, BACKUP, ignore=shutil.ignore_patterns('*.png'))
    todo, totals = [], {'flagged': 0, 'added': 0, 'wbc_replaced': 0, 'cells': 0}
    for jp in sorted(glob.glob(os.path.join(BACKUP, '*.json'))):
        doc = json.load(open(jp, encoding='utf-8'))
        name, H, W = doc['imagePath'], doc['imageHeight'], doc['imageWidth']
        stem = os.path.splitext(name)[0]
        img_path = os.path.join(KIT, name)
        boxes = read_yolo_boxes(os.path.join(DATA, 'labels', 'test', stem + '.txt'), W, H)
        shapes = doc['shapes']
        s2b, masks, ells = match(shapes, boxes, H, W)
        notes = []

        # 1. Better WBC pre-fill.
        wbc = [(si, s2b[si]) for si, s in enumerate(shapes) if s['label'] == 'WBC' and si in s2b]
        if wbc:
            xyxy = [[max(0, boxes[bi][1] - boxes[bi][3] / 2), max(0, boxes[bi][2] - boxes[bi][4] / 2),
                     min(W, boxes[bi][1] + boxes[bi][3] / 2), min(H, boxes[bi][2] + boxes[bi][4] / 2)] for _, bi in wbc]
            res = sam(img_path, bboxes=xyxy, verbose=False)[0]
            if res.masks is not None:
                for (si, bi), m in zip(wbc, res.masks.data.cpu().numpy().astype(bool)):
                    if m.shape != (H, W):
                        m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
                    e = ells[bi].sum()
                    old_cov, new_cov = masks[si].sum() / e, m.sum() / e
                    if old_cov < COVER_OK['WBC'][0] and 0.75 <= new_cov <= 1.3 and leak(m, boxes[bi]) <= 0.1:
                        p = to_poly(m)
                        if p:
                            shapes[si]['points'] = p
                            masks[si] = poly_mask(p, H, W)
                            totals['wbc_replaced'] += 1

        # 2. Triage.
        for si, s in enumerate(shapes):
            reasons = []
            if si not in s2b:
                reasons.append('no matching box: real cell or spurious?')
            else:
                b = boxes[s2b[si]]
                cov = masks[si].sum() / max(1, ells[s2b[si]].sum())
                lo, hi = COVER_OK[s['label']]
                if cov < lo:
                    reasons.append('too small' + (' (nucleus only? extend to cytoplasm)' if s['label'] == 'WBC'
                                                  else ' (' + 'cut at an overlap? fine if the cut runs along the visible edge of the cell on top; never guess hidden borders' + ')' if s['label'] == 'RBC' else '')
                                   + f', covers {cov:.0%} of its box')
                elif cov > hi:
                    reasons.append(f'too large, {cov:.0%} of its box')
                if s['label'] in ('RBC', 'WBC') and lo <= cov and solidity(s['points']) < SOLID_MIN:
                    reasons.append('dented or jagged edge: at an overlap, put the seam on the visible edge of the cell on top; if it follows the pale centre, move it to the outer edge')
                if leak(masks[si], b) > LEAK:
                    reasons.append('spills outside its box onto a neighbour')
            if s['label'] == 'WBC' and stem[:8] in MANUAL_WBC:
                reasons.append(MANUAL_WBC[stem[:8]])
            if reasons:
                s['label'] = s['label'] + '_check'
                s['description'] = '; '.join(reasons)
                c = poly_mask(s['points'], H, W)
                ys, xs = np.nonzero(c)
                bb = (0, xs.mean(), ys.mean(), 1, 1) if len(xs) else (0, W / 2, H / 2, 1, 1)
                notes.append(f"{s['label'].replace('_check', '')} ({where(bb, W, H)}): {s['description']}")
        matched = set(s2b.values())
        n_dup = 0
        for bi, b in enumerate(boxes):
            if bi in matched:
                continue
            dup = [bj for bj in range(len(boxes)) if bj != bi and boxes[bj][0] == b[0] and box_iou(b, boxes[bj]) > 0.7]
            if dup:
                n_dup += 1
                continue
            reason = 'box had no outline: ellipse placeholder, trace the real cell'
            shapes.append({'label': NAMES[b[0]] + '_check', 'points': ellipse_poly(b), 'group_id': None,
                           'shape_type': 'polygon', 'flags': {}, 'description': reason})
            notes.append(f"{NAMES[b[0]]} ({where(b, W, H)}): {reason}")
            totals['added'] += 1
        if n_dup:
            notes.append(f'{n_dup} boxes are duplicated in the dataset; each cell already has one outline, nothing to add')
        doc['shapes'] = shapes
        with open(os.path.join(KIT, stem + '.json'), 'w', encoding='utf-8') as f:
            json.dump(doc, f)
        totals['cells'] += len(shapes)
        totals['flagged'] += len(notes)
        todo.append((name, len(shapes), notes))

    lines = ['# Annotation to-do', '',
             'Generated by `experiments/annotation/prefill_triage.py`. In LabelMe, flagged outlines carry a',
             '`_check` label (e.g. `RBC_check`) and the reason in their description. Fix each one, then rename',
             'the label back to `RBC`, `WBC` or `Platelet`. Still give the rest of each image a quick look.', '',
             '**Most common fix: overlapping red cells. Trace only what you can see.** Where two red cells overlap,',
             'the cell on top keeps its whole outline (its edge is visible across the other cell); the lower cell’s',
             'outline stops at that edge, so the two share a seam and do not overlap. Fix the seam only if it is',
             'straight or jagged instead of following the visible edge, or if the overlap was given to the lower cell.',
             'Never extend an outline into a region where you cannot see the membrane.', '',
             '**False alarms are expected:** a flagged outline that already looks right (e.g. a cell cut off by the',
             'image edge) only needs its label renamed.', '',
             f"{len(todo)} images, {totals['cells']} outlines, {totals['flagged']} flagged "
             f"({totals['added']} added for boxes with no outline). {totals['wbc_replaced']} WBC outlines re-drawn by SAM.", '']
    for i, (name, n, notes) in enumerate(todo, 1):
        lines.append(f"- [ ] **{i:02d}. `{name[:8]}…`** ({n} cells)" + (' ✅ nothing flagged' if not notes else ''))
        lines += [f'    - {x}' for x in notes]
    with open('annotation/TODO.md', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(totals)


if __name__ == '__main__':
    main()
