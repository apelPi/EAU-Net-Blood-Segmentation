import glob
import os

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .pseudo_masks import count_boxes

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_EDGE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def instance_edges(inst):
    """Morphological gradient of the *instance* map: (Y (+) S) != (Y (-) S), Eq. 3.17.
    Marks cell borders against the background *and* the seam between touching cells."""
    return (cv2.dilate(inst, _EDGE_KERNEL) != cv2.erode(inst, _EDGE_KERNEL)).astype(np.float32)


def train_transform(size):
    return A.Compose([
        A.Resize(size, size),
        A.Affine(translate_percent=(-0.05, 0.05), scale=(0.95, 1.05), rotate=(-15, 15), p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.ElasticTransform(p=0.2),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def eval_transform(size):
    # No augmentation at evaluation time: only resize + normalize.
    return A.Compose([A.Resize(size, size), A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)])


def image_sources(data_root):
    """{image file name: source dataset} from TXL-PBC's metadata_file.xlsx (BCCD, BCDD, PBC, Raabin-WBC)."""
    import openpyxl
    ws = openpyxl.load_workbook(os.path.join(data_root, 'metadata_file.xlsx'), read_only=True).active
    rows = ws.iter_rows(values_only=True)
    header = next(rows)
    src, new = header.index('Source_Dataset'), header.index('New_Image_Name')
    return {r[new]: r[src] for r in rows if r[new]}


class TXLPBCDataset(Dataset):
    """Returns (image, semantic mask, edge target, ground-truth counts).

    Ground-truth counts come from the number of annotated boxes, not from connected components
    of the pseudo-mask (which merges overlapping ellipses and undercounts).

    split may be one split name or a list of them. include_sources / exclude_sources filter images
    by the TXL-PBC source dataset (for leave-one-source-out experiments).
    """
    def __init__(self, data_root, split, transform, include_sources=None, exclude_sources=None,
                 mask_set='pseudo_masks_v8', stain=None):
        self.split = split
        self.transform = transform
        self.data_root = data_root
        self.mask_set = mask_set      # 'pseudo_masks_v8' (ellipse RBCs) or 'pseudo_masks_v8_sam'
        self.stain = stain            # optional callable on uint8 RGB (stain.Reinhard)
        splits = [split] if isinstance(split, str) else list(split)
        self.images = []
        for sp in splits:
            img_dir = os.path.join(data_root, 'images', sp)
            self.images += sorted(f for f in glob.glob(os.path.join(img_dir, '*')) if f.lower().endswith(('.jpg', '.png')))
        if include_sources or exclude_sources:
            src = image_sources(data_root)
            self.images = [f for f in self.images
                           if (not include_sources or src.get(os.path.basename(f)) in include_sources)
                           and (not exclude_sources or src.get(os.path.basename(f)) not in exclude_sources)]
        if not self.images:
            raise FileNotFoundError(f"No images for split(s) {splits} with the given source filter")
        missing = [p for p in self.images if not os.path.exists(self._mask_paths(p)[0])]
        if missing:
            raise FileNotFoundError(f"{len(missing)} pseudo-masks missing for {splits}. "
                                    f"Run: python -m models.v8_EAU_Net.pseudo_masks")

    def _mask_paths(self, img_path):
        sp = os.path.basename(os.path.dirname(img_path))
        stem = os.path.splitext(os.path.basename(img_path))[0]
        mask_dir = os.path.join(self.data_root, self.mask_set, sp)
        return (os.path.join(mask_dir, stem + '_sem.png'),
                os.path.join(mask_dir, stem + '_inst.png'),
                os.path.join(self.data_root, 'labels', sp, stem + '.txt'))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        sem_path, inst_path, label_path = self._mask_paths(img_path)
        image = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        if self.stain is not None:
            image = self.stain(image)
        sem = cv2.imread(sem_path, cv2.IMREAD_UNCHANGED)
        inst = cv2.imread(inst_path, cv2.IMREAD_UNCHANGED)

        out = self.transform(image=image, masks=[sem, inst])
        image, (sem, inst) = out['image'], out['masks']

        edge = instance_edges(np.ascontiguousarray(inst))
        counts = count_boxes(label_path)
        return (torch.from_numpy(image.transpose(2, 0, 1).copy()).float(),
                torch.from_numpy(np.ascontiguousarray(sem)).long(),
                torch.from_numpy(edge).unsqueeze(0),
                torch.tensor([counts['RBC'], counts['WBC'], counts['Platelet']]))
