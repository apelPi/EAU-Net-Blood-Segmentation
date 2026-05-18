import numpy as np
from scipy.ndimage import label, generate_binary_structure
import cv2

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

def process_and_count_cells(seg_output, class_mapping=None, threshold_mult=0.4, confidence_thresh=None):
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
        
    # Standard argmax
    unified_masks = np.argmax(seg_output, axis=1)
    
    # Apply strict confidence thresholds if provided
    if confidence_thresh is not None:
        for b in range(seg_output.shape[0]):
            for cls_id, thresh in confidence_thresh.items():
                prob_map = seg_output[b, cls_id, :, :]
                # If probability is below threshold, revert to background (0)
                unified_masks[b][(unified_masks[b] == cls_id) & (prob_map < thresh)] = 0

    batch_results = []
    
    for i in range(unified_masks.shape[0]):
        mask = unified_masks[i]
        counts = {}
        
        for class_id, class_name in class_mapping.items():
            binary_mask = (mask == class_id).astype(np.uint8)
            
            # Apply our dynamic Watershed separation logic
            num_features = watershed_count(binary_mask, threshold_mult)
            counts[class_name] = num_features
            
        batch_results.append(counts)
        
    if not has_batch:
        return batch_results[0], unified_masks[0]
        
    return batch_results, unified_masks
