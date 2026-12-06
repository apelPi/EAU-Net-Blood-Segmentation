"""Learned cell centres (Phase 3, direction P1: learned instance separation).

Every annotated box gives one cell centre, even when cells overlap. A third head on EAU-Net's last
decoder layer predicts one centre heatmap per class (RBC, WBC, platelet); the count is the number of
heatmap peaks. Unlike the pseudo-mask edges, these targets come straight from the boxes, so two
overlapping red cells always have two separate targets and no seam has to be drawn between them
(see docs/BCDD_OVERCOUNT.md for why seams fail on overlapping cells).

Targets follow CenterNet (Zhou et al., 2019): a Gaussian at each centre, element-wise max where
Gaussians meet, trained with the penalty-reduced focal loss.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CENTRE_CLASSES = ('RBC', 'WBC', 'Platelet')   # heatmap channel order; class ids 1, 2, 3
SIGMA_FRAC = 0.1      # Gaussian sigma = SIGMA_FRAC x mean box side (output pixels), at least 1 px


def render_heatmaps(points, classes, sizes, height, width, sigma_frac=SIGMA_FRAC):
    """points: [(x, y)] in output pixels; classes: class ids 1..3; sizes: mean box side in output pixels.
    Returns float32 (3, H, W) heatmaps with value 1 at each (rounded) centre."""
    heat = np.zeros((len(CENTRE_CLASSES), height, width), np.float32)
    for (x, y), c, s in zip(points, classes, sizes):
        c = int(round(c))
        if not 1 <= c <= 3:
            continue
        cx, cy = int(round(x)), int(round(y))
        if not (0 <= cx < width and 0 <= cy < height):
            continue
        sigma = max(1.0, sigma_frac * float(s))
        r = int(np.ceil(3 * sigma))
        x0, x1, y0, y1 = max(0, cx - r), min(width, cx + r + 1), max(0, cy - r), min(height, cy + r + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2)).astype(np.float32)
        np.maximum(heat[c - 1, y0:y1, x0:x1], g, out=heat[c - 1, y0:y1, x0:x1])
        heat[c - 1, cy, cx] = 1.0
    return heat


class CentreHead(nn.Module):
    """Same shape as the edge branch: 3x3 conv + BN + ReLU, then 1x1 to one logit map per class."""
    def __init__(self, in_channels, n_classes=len(CENTRE_CLASSES), prior=0.01):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(in_channels, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32),
                                  nn.ReLU(inplace=True), nn.Conv2d(32, n_classes, 1))
        # Start with a low centre probability everywhere (CenterNet / RetinaNet prior), so the focal
        # loss is not swamped by the ~65k negative pixels per image at the start of training.
        nn.init.constant_(self.body[-1].bias, float(-np.log((1 - prior) / prior)))

    def forward(self, x):
        return self.body(x)


def centre_focal_loss(logits, target, alpha=2.0, beta=4.0):
    """Penalty-reduced pixel-wise focal loss (CenterNet). logits/target: (B, 3, H, W)."""
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = target.ge(0.999).float()
    neg_w = torch.pow(1 - target, beta)
    pos_loss = torch.log(p) * torch.pow(1 - p, alpha) * pos
    neg_loss = torch.log(1 - p) * torch.pow(p, alpha) * neg_w * (1 - pos)
    n_pos = pos.sum().clamp(min=1.0)
    return -(pos_loss.sum() + neg_loss.sum()) / n_pos


def peak_table(heat, kernel=3, mask=None, floor=0.05, return_yx=False):
    """All local maxima of `heat` (H, W) at or above `floor`, one per plateau (8-connected group of equal
    maxima, located at its centroid): (values, inside-mask flags[, (N, 2) y/x positions]).

    The count for any threshold t >= floor is then sum(values >= t) (and inside the mask if required),
    which makes tuning the threshold cheap. find_peaks / count_centres use the same rule."""
    import cv2
    t = torch.as_tensor(np.asarray(heat, dtype=np.float32))[None, None]
    mx = F.max_pool2d(t, kernel, stride=1, padding=kernel // 2)
    keep = ((t == mx) & (t >= floor))[0, 0].numpy()
    if not keep.any():
        empty = (np.zeros(0, np.float32), np.zeros(0, bool))
        return empty + (np.zeros((0, 2), int),) if return_yx else empty
    h = np.asarray(heat, dtype=np.float32)
    n, lab = cv2.connectedComponents(keep.astype(np.uint8), connectivity=8)
    ys, xs = np.nonzero(keep)
    comp = lab[ys, xs]
    vals = np.zeros(n, np.float32)
    np.maximum.at(vals, comp, h[ys, xs])
    cy = np.bincount(comp, ys, n) / np.maximum(np.bincount(comp, None, n), 1)
    cx = np.bincount(comp, xs, n) / np.maximum(np.bincount(comp, None, n), 1)
    vals, cy, cx = vals[1:], np.rint(cy[1:]).astype(int), np.rint(cx[1:]).astype(int)
    inside = mask.astype(bool)[cy, cx] if mask is not None else np.ones(len(vals), bool)
    return (vals, inside, np.stack([cy, cx], 1)) if return_yx else (vals, inside)


def find_peaks(heat, thresh, kernel=3, mask=None):
    """(N, 2) array of (y, x) centre peaks >= thresh; with a mask, only peaks inside it."""
    vals, inside, yx = peak_table(heat, kernel, mask, floor=min(thresh, 0.05), return_yx=True)
    return yx[(vals >= thresh) & inside]


def count_centres(heat, thresh=0.5, kernel=3, mask=None):
    """Number of centre peaks >= thresh (one per plateau; with a mask, the peak must lie inside it)."""
    return len(find_peaks(heat, thresh, kernel, mask))


def centre_instances(fg, peaks):
    """Instance labels for display: marker-controlled watershed of the class mask from the centre peaks."""
    import cv2
    fg = fg.astype(bool)
    markers = np.zeros(fg.shape, np.int32)
    for i, (y, x) in enumerate(peaks, start=1):
        markers[y, x] = i
    n = len(peaks)
    if n == 0:
        return np.zeros(fg.shape, np.int32)
    markers[~fg] = n + 1
    dist = cv2.distanceTransform(fg.astype(np.uint8), cv2.DIST_L2, 5)
    relief = cv2.normalize(-dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    lab = cv2.watershed(cv2.cvtColor(relief, cv2.COLOR_GRAY2BGR), markers)
    lab[(lab == n + 1) | (lab < 0)] = 0
    return lab
