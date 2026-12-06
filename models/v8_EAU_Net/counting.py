"""Edge-guided distance-transform watershed.

Changes vs. v6 counting:
  * The predicted edge map is subtracted from the foreground before the distance transform,
    so seams the network predicts between touching cells actually split them.
  * Peaks are thresholded relative to each connected blob's own maximum distance, not the
    image-wide maximum (one large WBC/RBC cluster no longer sets the threshold for every cell).
  * Specks smaller than `min_area` pixels are ignored.
  * Optional lens merge (Phase 2): where two red cells overlap, both outlines are often visible
    and the network draws both, so the lens-shaped overlap becomes a piece of its own. A piece
    that touches >= 2 other pieces, has (almost) no real background around it and is no bigger
    than `merge_area` x its smallest neighbour is merged into a neighbour instead of counted.
    Off unless `merge_bg` is given (see docs/BCDD_OVERCOUNT.md).
"""
import cv2
import numpy as np
from scipy import ndimage

CLASS_MAPPING = {1: "RBC", 2: "WBC", 3: "Platelet"}
_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_RING = np.ones((9, 9), np.uint8)  # neighbourhood used by the lens merge (~4 px each side at 256 px)

# Per-class counting parameters, tuned on the TXL-PBC val split at 256x256 (evaluate.py --tune-on val).
# min_area is what stops over-splitting: thin slivers cut off by the edge map otherwise count as cells.
# For reference, median pseudo-mask instance areas at 256x256: RBC ~1900 px, WBC ~6400 px, Platelet ~120 px.
DEFAULT_PARAMS = {
    "RBC": {"edge_thresh": 0.5, "peak_frac": 0.5, "min_area": 500},
    "WBC": {"edge_thresh": 1.01, "peak_frac": 0.3, "min_area": 1500},
    "Platelet": {"edge_thresh": 1.01, "peak_frac": 0.1, "min_area": 40},
}

# Lens-merge settings searched on validation by evaluate.py --lens-merge (None = no merge).
MERGE_GRID = [(None, None)] + [(bg, ar) for bg in (0.0, 0.02, 0.05, 0.1, 0.2) for ar in (0.5, 0.8, 1.0, 1.5)]


def scale_params(params, img_size, ref_size=256):
    """Rescales min_area when running at a resolution other than the one the params were tuned at."""
    f = (img_size / ref_size) ** 2
    return {k: {**v, "min_area": int(round(v["min_area"] * f))} for k, v in params.items()}


def _pieces(fg, edge_prob, edge_thresh, peak_frac, min_area, want_labels):
    """Edge-guided watershed. Returns (count, labels or None)."""
    fg = fg.astype(bool)
    interior = fg & (edge_prob < edge_thresh) if edge_prob is not None else fg
    interior = cv2.morphologyEx(interior.astype(np.uint8), cv2.MORPH_OPEN, _KERNEL)

    n_blobs, blobs = cv2.connectedComponents(interior)
    if n_blobs <= 1:
        return 0, (np.zeros(fg.shape, np.int32) if want_labels else None)

    sizes = np.bincount(blobs.ravel(), minlength=n_blobs)
    keep = sizes >= min_area
    keep[0] = False
    interior = keep[blobs]

    dist = cv2.distanceTransform(interior.astype(np.uint8), cv2.DIST_L2, 5)
    blob_max = np.asarray(ndimage.maximum(dist, blobs, index=np.arange(n_blobs)))
    peaks = interior & (dist >= peak_frac * blob_max[blobs])
    n_markers, markers = cv2.connectedComponents(peaks.astype(np.uint8))
    count = n_markers - 1
    if not want_labels:
        return count, None

    # Grow markers over the full class mask (including predicted edge pixels) for instance labels.
    ws_markers = markers.astype(np.int32)
    ws_markers[~fg] = n_markers  # background marker
    ws_markers[fg & (markers == 0)] = 0  # unknown -> flooded by watershed
    relief = cv2.normalize(-dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    labels = cv2.watershed(cv2.cvtColor(relief, cv2.COLOR_GRAY2BGR), ws_markers)
    labels[(labels == n_markers) | (labels < 0)] = 0
    return count, labels


def lens_info(labels, fg):
    """Per piece: (id, area, background fraction, neighbour ids, smallest neighbour area).

    Background fraction = share of the piece's 4-px surroundings that is real background. The thin
    predicted gaps between pieces are not background: only non-cell pixels farther than ~4 px from
    every other piece count."""
    fg = fg.astype(bool)
    ids = [k for k in np.unique(labels) if k > 0]
    area = {k: int((labels == k).sum()) for k in ids}
    out = []
    for k in ids:
        m = labels == k
        ring = cv2.dilate(m.astype(np.uint8), _RING).astype(bool) & ~m
        near_other = cv2.dilate(((labels > 0) & ~m).astype(np.uint8), _RING).astype(bool)
        nb = set(np.unique(labels[ring]).tolist()) - {0, k}
        bg = float((ring & ~fg & ~near_other).sum()) / max(1, int(ring.sum()))
        out.append((k, area[k], bg, nb, min((area[n] for n in nb), default=0)))
    return out


def lenses(info, merge_bg, merge_area):
    """Ids of pieces that look like an overlap lens under the given settings."""
    if merge_bg is None:
        return []
    return [k for k, a, bg, nb, mn in info if len(nb) >= 2 and bg <= merge_bg and a <= merge_area * mn]


def merge_into_neighbours(labels, lens_ids):
    """Relabels each lens piece as the neighbour it shares the longest border with."""
    labels = labels.copy()
    for k in lens_ids:
        m = labels == k
        ring = cv2.dilate(m.astype(np.uint8), _RING).astype(bool) & ~m
        nb = labels[ring]
        nb = nb[(nb > 0) & (nb != k)]
        if nb.size:
            labels[m] = np.bincount(nb).argmax()
    return labels


def count_instances(fg, edge_prob=None, edge_thresh=0.5, peak_frac=0.5, min_area=8, merge_bg=None, merge_area=None,
                    return_labels=False):
    """fg: bool (H, W) mask of one class. edge_prob: float (H, W) in [0, 1] or None.

    merge_bg / merge_area: lens-merge settings (both None = off, the Presentation 1 counter)."""
    merge = merge_bg is not None
    count, labels = _pieces(fg, edge_prob, edge_thresh, peak_frac, min_area, want_labels=return_labels or merge)
    if merge and count:
        lens_ids = lenses(lens_info(labels, fg), merge_bg, merge_area)
        count -= len(lens_ids)
        if return_labels:
            labels = merge_into_neighbours(labels, lens_ids)
    return (count, labels) if return_labels else count


def count_cells(class_map, edge_prob=None, params=None):
    """class_map: (H, W) argmax prediction. Returns {"RBC": n, "WBC": n, "Platelet": n}."""
    params = params or DEFAULT_PARAMS
    return {name: count_instances(class_map == cid, edge_prob, **params[name]) for cid, name in CLASS_MAPPING.items()}
