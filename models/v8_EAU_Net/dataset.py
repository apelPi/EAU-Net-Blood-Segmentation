import glob
import os

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .pseudo_masks import count_boxes, read_yolo_boxes

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_EDGE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def instance_edges(inst):
    """Morphological gradient of the *instance* map: (Y (+) S) != (Y (-) S), Eq. 3.17.
    Marks cell borders against the background *and* the seam between touching cells."""
    return (cv2.dilate(inst, _EDGE_KERNEL) != cv2.erode(inst, _EDGE_KERNEL)).astype(np.float32)


def rbc_overlap_map(label_path, height, width):
    """uint8 map of pixels covered by two or more RBC box ellipses (where pseudo-masks overlap)."""
    cover = np.zeros((height, width), np.uint8)
    for cls, xc, yc, w, h in read_yolo_boxes(label_path, width, height):
        if cls != 1:
            continue
        m = np.zeros((height, width), np.uint8)
        cv2.ellipse(m, (int(round(xc)), int(round(yc))), (max(1, int(w / 2)), max(1, int(h / 2))), 0, 0, 360, 1, -1)
        cover += m
    return (cover >= 2).astype(np.uint8)


def outer_edges(inst, overlap):
    """Instance edges without the seams inside RBC-RBC overlaps. Which ellipse keeps an overlap depends
    only on box order in the label file, so those seams contradict each other across the dataset and the
    network learns to draw both arcs (docs/BCDD_OVERCOUNT.md). Edges against the background, and seams
    between cells that touch without overlapping, are kept."""
    edge = instance_edges(inst)
    near_bg = cv2.dilate((inst == 0).astype(np.uint8), _EDGE_KERNEL).astype(bool)
    edge[(overlap > 0) & ~near_bg] = 0
    return edge


def _keypoint_params():
    """Box centres travel through the geometric augmentations as keypoints (centre targets)."""
    return A.KeypointParams(format='xy', label_fields=['kp_cls', 'kp_size'], remove_invisible=True)


def train_transform(size, color_aug=False, keypoints=False):
    """color_aug=True adds strong stain-colour augmentation (objective 5): random hue, saturation,
    channel and gamma shifts so the network cannot rely on one laboratory's stain colours.
    keypoints=True carries box centres along (needed for centre targets)."""
    stain = [A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=40, val_shift_limit=25, p=0.8),
             A.RGBShift(r_shift_limit=25, g_shift_limit=25, b_shift_limit=25, p=0.5),
             A.RandomGamma(gamma_limit=(70, 140), p=0.3)] if color_aug else []
    return A.Compose([
        A.Resize(size, size),
        A.Affine(translate_percent=(-0.05, 0.05), scale=(0.95, 1.05), rotate=(-15, 15), p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(p=0.5),
        A.ElasticTransform(p=0.2),
        *stain,
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ], keypoint_params=_keypoint_params() if keypoints else None)


def eval_transform(size, keypoints=False):
    # No augmentation at evaluation time: only resize + normalize.
    return A.Compose([A.Resize(size, size), A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)],
                     keypoint_params=_keypoint_params() if keypoints else None)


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
                 mask_set='pseudo_masks_v8', stain=None, edge_target='instance', centre_target=False,
                 size_target=False):
        self.split = split
        self.transform = transform
        self.data_root = data_root
        self.mask_set = mask_set      # 'pseudo_masks_v8' (ellipse RBCs) or 'pseudo_masks_v8_sam'
        self.stain = stain            # optional callable on uint8 RGB (stain.Reinhard)
        self.edge_target = edge_target  # 'instance' (all seams) or 'outer' (no seams inside RBC overlaps)
        # centre_target=True appends (3, H, W) centre heatmaps (centres.py) as a fifth item; the transform
        # must then be built with keypoints=True.
        self.centre_target = centre_target or size_target
        # size_target=True (needs centre targets) also appends (3, H, W) log-diameter targets and their mask.
        self.size_target = size_target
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
        h0, w0 = image.shape[:2]

        extra = {}
        if self.centre_target:
            boxes = read_yolo_boxes(label_path, w0, h0)
            extra = {'keypoints': [(float(np.clip(xc, 0, w0 - 1e-3)), float(np.clip(yc, 0, h0 - 1e-3)))
                                   for _, xc, yc, _, _ in boxes],
                     'kp_cls': [float(c) for c, *_ in boxes],
                     'kp_size': [0.5 * (bw + bh) for _, _, _, bw, bh in boxes]}
        if self.edge_target == 'outer':
            overlap = rbc_overlap_map(label_path, h0, w0)
            out = self.transform(image=image, masks=[sem, inst, overlap], **extra)
            image, (sem, inst, overlap) = out['image'], out['masks']
            edge = outer_edges(np.ascontiguousarray(inst), np.asarray(overlap))
        else:
            out = self.transform(image=image, masks=[sem, inst], **extra)
            image, (sem, inst) = out['image'], out['masks']
            edge = instance_edges(np.ascontiguousarray(inst))
        counts = count_boxes(label_path)
        item = (torch.from_numpy(image.transpose(2, 0, 1).copy()).float(),
                torch.from_numpy(np.ascontiguousarray(sem)).long(),
                torch.from_numpy(edge).unsqueeze(0),
                torch.tensor([counts['RBC'], counts['WBC'], counts['Platelet']]))
        if not self.centre_target:
            return item
        from .centres import render_heatmaps
        hh, ww = image.shape[:2]
        scale = 0.5 * (ww / w0 + hh / h0)   # box sizes are in original pixels; the resize sets the scale
        sizes = [s * scale for s in out['kp_size']]
        heat = render_heatmaps(out['keypoints'], out['kp_cls'], sizes, hh, ww)
        item = item + (torch.from_numpy(heat),)
        if not self.size_target:
            return item
        # Size target (models/hemapeak): log of the cell diameter (mean box side, output pixels) at each
        # centre pixel of the cell's class channel, and a mask marking where the target is defined.
        size = np.zeros((3, hh, ww), np.float32)
        smask = np.zeros((3, hh, ww), np.float32)
        for (x, y), c, s in zip(out['keypoints'], out['kp_cls'], sizes):
            c, cx, cy = int(round(c)), int(round(x)), int(round(y))
            if 1 <= c <= 3 and 0 <= cx < ww and 0 <= cy < hh:
                size[c - 1, cy, cx] = np.log(max(float(s), 1.0))
                smask[c - 1, cy, cx] = 1.0
        return item + (torch.from_numpy(size), torch.from_numpy(smask))
