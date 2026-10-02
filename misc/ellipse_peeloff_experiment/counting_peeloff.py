import numpy as np
from scipy.ndimage import label, generate_binary_structure
import cv2
import json
import os
import math

# Load stats lazily
_CELL_STATS = None

def get_cell_stats():
    global _CELL_STATS
    if _CELL_STATS is None:
        stats_path = "data/cell_stats.json"
        if os.path.exists(stats_path):
            with open(stats_path, "r") as f:
                _CELL_STATS = json.load(f)
        else:
            # Fallbacks just in case
            _CELL_STATS = {
                "RBC": {"mean_area": 12239, "std_area": 5631},
                "WBC": {"mean_area": 28156, "std_area": 17551},
                "Platelet": {"mean_area": 1000, "std_area": 500} # Dummy
            }
    return _CELL_STATS

def watershed_count(binary_mask, threshold_mult=0.1):
    # Ensure binary_mask is pure 0 and 1
    binary_mask = (binary_mask > 0).astype(np.uint8) * 255
    
    # Morphological opening to remove noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opening = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Sure background area
    sure_bg = cv2.dilate(opening, kernel, iterations=2)
    
    # Finding sure foreground area using distance transform
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    
    # Threshold distance transform to find cell peaks 
    # Use 0.4 multiplier for finding peak centers reliably (can be tuned)
    max_val = dist_transform.max()
    if max_val == 0: return 0
    
    _, sure_fg = cv2.threshold(dist_transform, threshold_mult * max_val, 255, 0)
    sure_fg = np.uint8(sure_fg)
    
    # Unknown boundary region
    unknown = cv2.subtract(sure_bg, sure_fg)
    
    # Marker labelling of the raw peaks
    _, markers = cv2.connectedComponents(sure_fg)
    
    # Shift labels so background is 1, unknown is 0
    markers = markers + 1
    markers[unknown == 255] = 0
    
    # Apply Watershed
    # Watershed requires a 3-channel 8-bit image to flow on
    dummy_img = cv2.cvtColor(opening, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(dummy_img, markers)
    
    # Extract structural cell count
    # 1 is background, -1 is boundary -> real cells are > 1
    unique_markers = np.unique(markers)
    valid_markers = [m for m in unique_markers if m > 1]
    
    return len(valid_markers)


def evaluate_ellipse(ellipse, stats_class, original_mask):
    center, axes, orientation = ellipse
    major = max(axes)
    minor = min(axes)
    if minor == 0: return False
    
    area = math.pi * (major / 2) * (minor / 2)
    aspect_ratio = major / minor
    
    mean_a = stats_class['mean_area']
    std_a = stats_class['std_area']
    
    if not (mean_a - 2.5*std_a < area < mean_a + 2.5*std_a):
        return False
        
    if aspect_ratio > 4.0: 
        return False
        
    ellipse_mask = np.zeros_like(original_mask)
    cv2.ellipse(ellipse_mask, ellipse, 255, -1)
    
    intersection = np.logical_and(ellipse_mask > 0, original_mask > 0).sum()
    ellipse_area_px = (ellipse_mask > 0).sum()
    
    if ellipse_area_px == 0:
        return False
        
    ioe = intersection / ellipse_area_px
    if ioe < 0.65:
        return False
        
    return True


def iterative_peel_off(mask_blob, stats_class):
    original_mask = mask_blob.copy()
    current_mask = mask_blob.copy()
    fitted_ellipses = []
    
    mean_single_area = stats_class.get('mean_area', 12000)
    
    iteration = 0
    max_iters = 10
    
    while iteration < max_iters:
        iteration += 1
        contours, _ = cv2.findContours(current_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: break
            
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        if area < mean_single_area * 0.3: break
            
        if len(cnt) >= 5:
            full_ellipse = cv2.fitEllipse(cnt)
            if evaluate_ellipse(full_ellipse, stats_class, original_mask):
                fitted_ellipses.append(full_ellipse)
                cv2.ellipse(current_mask, full_ellipse, 0, -1)
                continue
                
        hull = cv2.convexHull(cnt, returnPoints=False)
        if len(hull) < 3: break
            
        defects = cv2.convexityDefects(cnt, hull)
        if defects is None or len(defects) == 0: break
            
        concave_points = []
        for i in range(defects.shape[0]):
            s, e, f, d = defects[i].flatten()
            if d > 1500: # Distance threshold
                concave_points.append(f)
                
        if len(concave_points) < 2: break
            
        concave_points.sort()
        arcs = []
        for i in range(len(concave_points)):
            start_idx = concave_points[i]
            end_idx = concave_points[(i+1) % len(concave_points)]
            if start_idx < end_idx:
                arc = cnt[start_idx:end_idx+1]
            else:
                arc = np.concatenate((cnt[start_idx:], cnt[:end_idx+1]))
            arcs.append(arc)
            
        best_ellipse = None
        best_score = -1
        
        for arc in arcs:
            if len(arc) >= 5:
                ellipse = cv2.fitEllipse(arc)
                if evaluate_ellipse(ellipse, stats_class, original_mask):
                    _, axes, _ = ellipse
                    area_e = math.pi * (axes[0]/2) * (axes[1]/2)
                    score = 1.0 / (abs(area_e - mean_single_area) + 1.0)
                    if score > best_score:
                        best_score = score
                        best_ellipse = ellipse
                        
        if best_ellipse is not None:
            fitted_ellipses.append(best_ellipse)
            cv2.ellipse(current_mask, best_ellipse, 0, -1)
        else:
            break
            
    residual_area = np.count_nonzero(current_mask)
    if residual_area > mean_single_area * 0.5:
        estimated_count = max(1, round(residual_area / mean_single_area))
        return len(fitted_ellipses), estimated_count, True
        
    return len(fitted_ellipses), 0, False


def concave_ellipse_count(binary_mask, class_name, threshold_mult, global_fallback_counter=None):
    stats = get_cell_stats()
    stats_class = stats.get(class_name, stats["RBC"]) # default to RBC stats
    
    binary_mask = (binary_mask > 0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opening = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    
    num_labels, labels = cv2.connectedComponents(opening)
    total_count = 0
    
    for i in range(1, num_labels):
        blob_mask = (labels == i).astype(np.uint8) * 255
        
        ellipses_count, area_fallback_count, triggered_area = iterative_peel_off(blob_mask, stats_class)
        
        # Watershed fallback check
        if ellipses_count == 0:
            ws_count = watershed_count(blob_mask, threshold_mult)
            total_count += ws_count
            if global_fallback_counter is not None:
                global_fallback_counter[0] += 1
        else:
            total_count += ellipses_count + area_fallback_count
            
    return total_count


def process_and_count_cells(seg_output, class_mapping=None, threshold_mult=0.4, confidence_thresh=None, fallback_stats=None):
    """
    Converts model segmentation output to cell counts using Distance Transform Watershed.
    
    Args:
        seg_output (np.ndarray): Pytorch segmentation outputs of shape (B, 4, H, W).
    """
    if class_mapping is None:
        class_mapping = {1: "RBC", 2: "WBC", 3: "Platelet"}
        
    has_batch = len(seg_output.shape) == 4
    if not has_batch:
        seg_output = np.expand_dims(seg_output, axis=0)
        
    unified_masks = np.zeros((seg_output.shape[0], seg_output.shape[2], seg_output.shape[3]), dtype=np.uint8)
    batch_results = []
    
    for i in range(seg_output.shape[0]):
        counts = {}
        
        for class_id, class_name in class_mapping.items():
            prob_map = seg_output[i, class_id, :, :]
            binary_mask = (prob_map >= 0.2).astype(np.uint8)
            unified_masks[i][binary_mask == 1] = class_id
            
            # Count cells
            if fallback_stats is not None and class_name in fallback_stats:
                counter = fallback_stats[class_name]
            else:
                counter = None
                
            num_features = concave_ellipse_count(binary_mask, class_name, threshold_mult, global_fallback_counter=counter)
            counts[class_name] = num_features
            
        batch_results.append(counts)
        
    if not has_batch:
        return batch_results[0], unified_masks[0]
        
    return batch_results, unified_masks
