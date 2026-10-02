"""Edge-guided distance-transform watershed.

Changes vs. v6 counting:
  * The predicted edge map is subtracted from the foreground before the distance transform,
    so seams the network predicts between touching cells actually split them.
  * Peaks are thresholded relative to each connected blob's own maximum distance, not the
    image-wide maximum (one large WBC/RBC cluster no longer sets the threshold for every cell).
  * Specks smaller than `min_area` pixels are ignored.
"""
import cv2
import numpy as np
from scipy import ndimage

CLASS_MAPPING = {1: "RBC", 2: "WBC", 3: "Platelet"}
_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

# Per-class counting parameters, tuned on the TXL-PBC val split at 256x256 (evaluate.py --tune-on val).
# min_area is what stops over-splitting: thin slivers cut off by the edge map otherwise count as cells.
# For reference, median pseudo-mask instance areas at 256x256: RBC ~1900 px, WBC ~6400 px, Platelet ~120 px.
DEFAULT_PARAMS = {
    "RBC": {"edge_thresh": 0.5, "peak_frac": 0.5, "min_area": 500},
    "WBC": {"edge_thresh": 1.01, "peak_frac": 0.3, "min_area": 1500},
    "Platelet": {"edge_thresh": 1.01, "peak_frac": 0.1, "min_area": 40},
}


def scale_params(params, img_size, ref_size=256):
    """Rescales min_area when running at a resolution other than the one the params were tuned at."""
    f = (img_size / ref_size) ** 2
    return {k: {**v, "min_area": int(round(v["min_area"] * f))} for k, v in params.items()}


def count_instances(fg, edge_prob=None, edge_thresh=0.5, peak_frac=0.5, min_area=8, return_labels=False):
    """fg: bool (H, W) mask of one class. edge_prob: float (H, W) in [0, 1] or None."""
    fg = fg.astype(bool)
    interior = fg & (edge_prob < edge_thresh) if edge_prob is not None else fg
    interior = cv2.morphologyEx(interior.astype(np.uint8), cv2.MORPH_OPEN, _KERNEL)

    n_blobs, blobs = cv2.connectedComponents(interior)
    if n_blobs <= 1:
        return (0, np.zeros(fg.shape, np.int32)) if return_labels else 0

    sizes = np.bincount(blobs.ravel(), minlength=n_blobs)
    keep = sizes >= min_area
    keep[0] = False
    interior = keep[blobs]

    dist = cv2.distanceTransform(interior.astype(np.uint8), cv2.DIST_L2, 5)
    blob_max = np.asarray(ndimage.maximum(dist, blobs, index=np.arange(n_blobs)))
    peaks = interior & (dist >= peak_frac * blob_max[blobs])
    n_markers, markers = cv2.connectedComponents(peaks.astype(np.uint8))
    count = n_markers - 1

    if not return_labels:
        return count

    # Grow markers over the full class mask (including predicted edge pixels) for instance labels.
    ws_markers = markers.astype(np.int32)
    ws_markers[~fg] = n_markers  # background marker
    ws_markers[fg & (markers == 0)] = 0  # unknown -> flooded by watershed
    relief = cv2.normalize(-dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    labels = cv2.watershed(cv2.cvtColor(relief, cv2.COLOR_GRAY2BGR), ws_markers)
    labels[(labels == n_markers) | (labels < 0)] = 0
    return count, labels


def count_cells(class_map, edge_prob=None, params=None):
    """class_map: (H, W) argmax prediction. Returns {"RBC": n, "WBC": n, "Platelet": n}."""
    params = params or DEFAULT_PARAMS
    return {name: count_instances(class_map == cid, edge_prob, **params[name]) for cid, name in CLASS_MAPPING.items()}
