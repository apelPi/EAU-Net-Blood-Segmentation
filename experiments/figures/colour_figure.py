"""Visual example of the two colour methods of E10 (and HemaPeak's colour augmentation).

Row per source: the original test image, three random draws of the training-time colour augmentation
(the exact transform in models/v8_EAU_Net/dataset.py), and the Reinhard-normalised image (reference =
mean Lab statistics of the training images, as in models/v8_EAU_Net/stain.py).

    .venv/Scripts/python -m experiments.figures.colour_figure
"""
import os
import random

import albumentations as A
import cv2
import numpy as np

from experiments.figures.eval2_figures import caption, hstack, vstack
from models.v8_EAU_Net.dataset import TXLPBCDataset, eval_transform
from models.v8_EAU_Net.stain import Reinhard

ROOT = 'data/TXL-PBC_Dataset/TXL-PBC'
S = 256
OUTS = ['report/EAUNet_Slides/figures', 'report/MTP_Report_E2_revised/figures']

# same stain transform as train_transform(color_aug=True), applied with certainty so each draw shows it
AUG = A.Compose([A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=40, val_shift_limit=25, p=1.0),
                 A.RGBShift(r_shift_limit=25, g_shift_limit=25, b_shift_limit=25, p=0.5),
                 A.RandomGamma(gamma_limit=(70, 140), p=0.3)])


def main():
    random.seed(3); np.random.seed(3)
    train = TXLPBCDataset(ROOT, 'train', eval_transform(S))
    ref = Reinhard.fit(train.images[::4])
    rows = []
    for src in ['BCCD', 'BCDD', 'PBC', 'Raabin-WBC']:
        ds = TXLPBCDataset(ROOT, 'test', eval_transform(S), include_sources=[src])
        bgr = cv2.resize(cv2.imread(ds.images[len(ds.images) // 2]), (S, S))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tiles = [caption(bgr.copy(), f'{src}: original')]
        for k in range(3):
            tiles.append(caption(cv2.cvtColor(AUG(image=rgb)['image'], cv2.COLOR_RGB2BGR), f'colour aug., draw {k + 1}'))
        tiles.append(caption(cv2.cvtColor(ref(rgb), cv2.COLOR_RGB2BGR), 'Reinhard normalised'))
        rows.append(hstack(tiles))
    img = vstack(rows)
    for d in OUTS:
        cv2.imwrite(os.path.join(d, 'colour_methods.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print('written', img.shape)


if __name__ == '__main__':
    main()
