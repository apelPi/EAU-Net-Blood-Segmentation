"""Hybrid pseudo-mask generation (ellipses for RBCs, GrabCut for WBCs/Platelets).

Unlike v6, this writes two maps per image:
  * <name>_sem.png   uint8  semantic class map (0 bg, 1 RBC, 2 WBC, 3 Platelet)
  * <name>_inst.png  uint16 instance map (0 bg, 1..N one id per annotated box)
The instance map is what lets the edge target contain the boundary between two touching RBCs;
on the semantic map both cells carry the same label, so that boundary does not exist.

Usage:
    python -m models.v8_EAU_Net.pseudo_masks --data-root data/TXL-PBC_Dataset/TXL-PBC
"""
import argparse
import glob
import os

import cv2
import numpy as np

# TXL-PBC: 0 WBC, 1 RBC, 2 Platelet  ->  EAU-Net: 1 RBC, 2 WBC, 3 Platelet
TXL_TO_EAU = {0: 2, 1: 1, 2: 3}
CLASS_NAMES = {1: "RBC", 2: "WBC", 3: "Platelet"}
# Paint order: large RBCs first, then WBCs, then small platelets on top so they are not erased.
PAINT_ORDER = (1, 2, 3)
GRABCUT_MARGIN = 15


def read_yolo_boxes(label_path, width, height):
    """Returns a list of (eau_class, x_center, y_center, w, h) in pixels."""
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5 or int(parts[0]) not in TXL_TO_EAU:
                continue
            xc, yc, w, h = (float(p) for p in parts[1:])
            boxes.append((TXL_TO_EAU[int(parts[0])], xc * width, yc * height, w * width, h * height))
    return boxes


def count_boxes(label_path):
    """Ground-truth cell counts: one annotated box = one cell."""
    counts = {name: 0 for name in CLASS_NAMES.values()}
    for cls, *_ in read_yolo_boxes(label_path, 1, 1):
        counts[CLASS_NAMES[cls]] += 1
    return counts


def _ellipse(shape, xc, yc, w, h):
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, (int(round(xc)), int(round(yc))), (max(1, int(w / 2)), max(1, int(h / 2))),
                0, 0, 360, color=1, thickness=-1)
    return m.astype(bool)


def _grabcut(img, xc, yc, w, h):
    """GrabCut on a cropped ROI around the box (much faster than the full image)."""
    H, W = img.shape[:2]
    xmin, ymin = max(0, int(xc - w / 2)), max(0, int(yc - h / 2))
    xmax, ymax = min(W, int(xc + w / 2)), min(H, int(yc + h / 2))
    if xmax - xmin <= 5 or ymax - ymin <= 5:
        return None
    rx0, ry0 = max(0, xmin - GRABCUT_MARGIN), max(0, ymin - GRABCUT_MARGIN)
    rx1, ry1 = min(W, xmax + GRABCUT_MARGIN), min(H, ymax + GRABCUT_MARGIN)
    roi = np.ascontiguousarray(img[ry0:ry1, rx0:rx1])
    gc_mask = np.zeros(roi.shape[:2], np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(roi, gc_mask, (xmin - rx0, ymin - ry0, xmax - xmin, ymax - ymin),
                    bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    obj = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
    if obj.sum() == 0:
        return None
    full = np.zeros((H, W), bool)
    full[ry0:ry1, rx0:rx1] = obj
    return full


def make_masks(img, boxes):
    H, W = img.shape[:2]
    sem = np.zeros((H, W), np.uint8)
    inst = np.zeros((H, W), np.uint16)
    cv2.setRNGSeed(0)  # GrabCut's GMM init is random
    inst_id = 0
    for cls in PAINT_ORDER:
        for c, xc, yc, w, h in boxes:
            if c != cls:
                continue
            region = None if cls == 1 else _grabcut(img, xc, yc, w, h)
            if region is None:
                region = _ellipse((H, W), xc, yc, w, h)
            inst_id += 1
            sem[region] = cls
            inst[region] = inst_id
    return sem, inst


def generate(data_root, splits=('train', 'val', 'test'), overwrite=False):
    for split in splits:
        img_dir = os.path.join(data_root, 'images', split)
        lbl_dir = os.path.join(data_root, 'labels', split)
        out_dir = os.path.join(data_root, 'pseudo_masks_v8', split)
        os.makedirs(out_dir, exist_ok=True)
        imgs = sorted(f for f in glob.glob(os.path.join(img_dir, '*')) if f.lower().endswith(('.jpg', '.png')))
        done = 0
        for img_path in imgs:
            stem = os.path.splitext(os.path.basename(img_path))[0]
            sem_path = os.path.join(out_dir, stem + '_sem.png')
            inst_path = os.path.join(out_dir, stem + '_inst.png')
            if not overwrite and os.path.exists(sem_path) and os.path.exists(inst_path):
                continue
            img = cv2.imread(img_path)
            if img is None:
                continue
            boxes = read_yolo_boxes(os.path.join(lbl_dir, stem + '.txt'), img.shape[1], img.shape[0])
            sem, inst = make_masks(img, boxes)
            cv2.imwrite(sem_path, sem)
            cv2.imwrite(inst_path, inst)
            done += 1
        print(f"[{split}] generated {done} new mask pairs ({len(imgs)} images) -> {out_dir}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', default='data/TXL-PBC_Dataset/TXL-PBC')
    p.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()
    generate(a.data_root, a.splits, a.overwrite)
