"""Build the SAM-assisted hand-annotation kit (objective 4, mask-quality check set).

Picks 40 test images (10 per TXL-PBC source, fixed seed), copies them to annotation/images/ and
writes one LabelMe JSON per image whose polygons are pre-filled from the SAM pseudo-masks
(red cells: box-prompted MobileSAM; white cells and platelets: GrabCut). The annotator only
corrects outlines in LabelMe. Each polygon's group_id is the cell's box index, so every
corrected outline stays tied to its annotated box.

    python -m experiments.annotation.make_kit
"""
import glob
import json
import os
import random
import shutil

import cv2
import numpy as np

from models.v8_EAU_Net.dataset import image_sources

DATA = 'data/TXL-PBC_Dataset/TXL-PBC'
MASKS = os.path.join(DATA, 'pseudo_masks_v8_sam', 'test')
OUT = 'annotation'
NAMES = {1: 'RBC', 2: 'WBC', 3: 'Platelet'}
PER_SOURCE = 10


def polygons(inst, sem):
    """One simplified polygon per instance id (largest outer contour)."""
    shapes = []
    for k in np.unique(inst):
        if k == 0:
            continue
        m = (inst == k).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, 1.0, True)[:, 0, :]
        if len(c) < 3:
            continue
        cls = int(np.bincount(sem[m.astype(bool)]).argmax())
        shapes.append({'label': NAMES.get(cls, 'RBC'), 'points': c.astype(float).tolist(), 'group_id': int(k),
                       'shape_type': 'polygon', 'flags': {}, 'description': ''})
    return shapes


def main():
    src = image_sources(DATA)
    test = sorted(glob.glob(os.path.join(DATA, 'images', 'test', '*')))
    rng = random.Random(0)
    picked = []
    for s in ['BCCD', 'BCDD', 'PBC', 'Raabin-WBC']:
        pool = [p for p in test if src.get(os.path.basename(p)) == s]
        picked += sorted(rng.sample(pool, min(PER_SOURCE, len(pool))))
    os.makedirs(os.path.join(OUT, 'images'), exist_ok=True)
    manifest = []
    for p in picked:
        name = os.path.basename(p)
        stem = os.path.splitext(name)[0]
        shutil.copy(p, os.path.join(OUT, 'images', name))
        sem = cv2.imread(os.path.join(MASKS, stem + '_sem.png'), cv2.IMREAD_UNCHANGED)
        inst = cv2.imread(os.path.join(MASKS, stem + '_inst.png'), cv2.IMREAD_UNCHANGED)
        H, W = sem.shape
        doc = {'version': '5.4.1', 'flags': {}, 'shapes': polygons(inst, sem), 'imagePath': name,
               'imageData': None, 'imageHeight': H, 'imageWidth': W}
        with open(os.path.join(OUT, 'images', stem + '.json'), 'w') as f:
            json.dump(doc, f)
        manifest.append({'image': name, 'source': src.get(name), 'cells': len(doc['shapes'])})
    with open(os.path.join(OUT, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=1)
    print(f"{len(manifest)} images, {sum(m['cells'] for m in manifest)} pre-filled outlines -> {OUT}/images")


if __name__ == '__main__':
    main()
