"""Feasibility B2: box-prompted SAM pseudo-masks vs the current ellipse/GrabCut pseudo-masks.

TXL-PBC has no pixel ground truth, so mask quality is measured with label-free proxies:
  * edge alignment: mean Sobel gradient magnitude along the mask contour, divided by the image's
    mean gradient (higher = the contour sits on real cell boundaries)
  * fill ratio: mask area / box area (an ellipse is always pi/4 = 0.785 of its box)
  * agreement: IoU between the SAM mask and the current pseudo-mask of the same cell
Also writes a qualitative figure.

    python -m experiments.feasibility.sam_pseudomasks --n 60
"""
import argparse
import glob
import json
import os
import time

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from models.v8_EAU_Net.pseudo_masks import TXL_TO_EAU, CLASS_NAMES, read_yolo_boxes, _ellipse, _grabcut

DATA = 'data/TXL-PBC_Dataset/TXL-PBC'
OUT = 'experiments/feasibility/results'


def contour_alignment(mask, grad):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return np.nan
    pts = np.concatenate([c[:, 0, :] for c in cnts])
    return float(grad[pts[:, 1], pts[:, 0]].mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--n', type=int, default=60, help="number of val images")
    p.add_argument('--weights', default='checkpoints/sam/mobile_sam.pt')
    a = p.parse_args()
    from ultralytics import SAM
    os.makedirs(OUT, exist_ok=True)
    sam = SAM(a.weights)

    imgs = sorted(glob.glob(os.path.join(DATA, 'images', 'val', '*')))[:a.n]
    rows, t_sam, examples = [], [], []
    for img_path in imgs:
        img = cv2.imread(img_path)
        H, W = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
        grad /= grad.mean() + 1e-6
        stem = os.path.splitext(os.path.basename(img_path))[0]
        boxes = read_yolo_boxes(os.path.join(DATA, 'labels', 'val', stem + '.txt'), W, H)
        if not boxes:
            continue
        xyxy = [[max(0, xc - w / 2), max(0, yc - h / 2), min(W, xc + w / 2), min(H, yc + h / 2)] for _, xc, yc, w, h in boxes]
        t0 = time.time()
        res = sam(img_path, bboxes=xyxy, verbose=False)[0]
        t_sam.append(time.time() - t0)
        sam_masks = res.masks.data.cpu().numpy().astype(bool)
        cur_masks = []
        for (cls, xc, yc, w, h), sm, bb in zip(boxes, sam_masks, xyxy):
            cur = _ellipse((H, W), xc, yc, w, h) if cls == 1 else _grabcut(img, xc, yc, w, h)
            if cur is None:
                cur = _ellipse((H, W), xc, yc, w, h)
            box_area = max(1.0, (bb[2] - bb[0]) * (bb[3] - bb[1]))
            inter, union = (sm & cur).sum(), (sm | cur).sum()
            rows.append({'cls': CLASS_NAMES[cls], 'align_current': contour_alignment(cur, grad),
                         'align_sam': contour_alignment(sm, grad), 'fill_current': float(cur.sum() / box_area),
                         'fill_sam': float(sm.sum() / box_area), 'iou': float(inter / max(union, 1))})
            cur_masks.append(cur)
        if len(examples) < 3 and sum(c == 1 for c, *_ in boxes) >= 8:
            examples.append((img, boxes, cur_masks, sam_masks))

    summary = {'n_images': len(t_sam), 'sam_sec_per_image': float(np.mean(t_sam)), 'classes': {}}
    for name in CLASS_NAMES.values():
        r = [x for x in rows if x['cls'] == name]
        if not r:
            continue
        g = lambda k: float(np.nanmean([x[k] for x in r]))
        better = float(np.nanmean([x['align_sam'] > x['align_current'] for x in r]))
        summary['classes'][name] = {'n_cells': len(r), 'edge_align_current': g('align_current'),
                                    'edge_align_sam': g('align_sam'), 'frac_cells_sam_better_aligned': better,
                                    'fill_current': g('fill_current'), 'fill_sam': g('fill_sam'),
                                    'iou_sam_vs_current': g('iou')}
    print(json.dumps(summary, indent=2))
    with open(os.path.join(OUT, 'sam_vs_ellipse.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    # Qualitative figure: image | current pseudo-mask contours | SAM contours
    fig, axes = plt.subplots(len(examples), 3, figsize=(12, 4 * len(examples)))
    axes = np.atleast_2d(axes)
    colors = {1: (220, 40, 40), 2: (40, 90, 230), 3: (30, 170, 60)}
    for row, (img, boxes, cur, sm) in zip(axes, examples):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        panels = [rgb.copy(), rgb.copy(), rgb.copy()]
        for (cls, *_), c, s in zip(boxes, cur, sm):
            for panel, m in ((panels[1], c), (panels[2], s)):
                cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(panel, cnts, -1, colors[cls], 2)
        for ax, im, title in zip(row, panels, ['Image', 'Current pseudo-masks (ellipse / GrabCut)', 'Box-prompted MobileSAM']):
            ax.imshow(im)
            ax.set_title(title, fontsize=11)
            ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'sam_vs_ellipse.png'), dpi=130)
    print(f"Saved -> {OUT}/sam_vs_ellipse.json, sam_vs_ellipse.png")


if __name__ == '__main__':
    main()
