import os
import cv2
import glob
import numpy as np
import torch
import torch.nn.functional as F
import math

from models.v6_EAU_Net.model import EAUNet
from models.v6_EAU_Net.counting import watershed_count

def tta_inference(model, images):
    out_base, _ = model(images)
    prob_base = F.softmax(out_base, dim=1)
    # Just standard base for speed in debug, since we just need the same crops
    return prob_base

def extract_crops():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EAUNet(in_channels=3, num_classes=4).to(device)
    model.load_state_dict(torch.load("EAUNet_weights.pth", map_location=device, weights_only=True))
    model.eval()

    img_dir = "data/TXL-PBC_Dataset/TXL-PBC/images/test"
    img_files = sorted(glob.glob(os.path.join(img_dir, "*.*"))) # sort to ensure deterministic order
    
    os.makedirs("test_crops", exist_ok=True)
    crop_idx = 0
    
    with torch.no_grad():
        for img_path in img_files:
            if crop_idx > 10: break
            
            img = cv2.imread(img_path)
            if img is None: continue
            
            img_resized = cv2.resize(img, (256, 256))
            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
            img_tensor = torch.from_numpy(img_rgb).float().permute(2, 0, 1) / 255.0
            
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            img_tensor = (img_tensor - mean) / std
            img_tensor = img_tensor.unsqueeze(0).to(device)
            
            seg_out = tta_inference(model, img_tensor)
            prob_map = seg_out[0, 1, :, :].cpu().numpy()
            
            prob_map_full = cv2.resize(prob_map, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
            binary_mask = (prob_map_full >= 0.2).astype(np.uint8) * 255
            
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
            
            for i in range(1, num_labels):
                area = stats[i, cv2.CC_STAT_AREA]
                if 20000 < area < 60000:
                    x = stats[i, cv2.CC_STAT_LEFT]
                    y = stats[i, cv2.CC_STAT_TOP]
                    w = stats[i, cv2.CC_STAT_WIDTH]
                    h = stats[i, cv2.CC_STAT_HEIGHT]
                    
                    pad = 20
                    x1 = max(0, x - pad)
                    y1 = max(0, y - pad)
                    x2 = min(img.shape[1], x + w + pad)
                    y2 = min(img.shape[0], y + h + pad)
                    
                    crop_img = img[y1:y2, x1:x2]
                    crop_mask = binary_mask[y1:y2, x1:x2]
                    
                    ws_count = watershed_count(crop_mask / 255)
                    if ws_count >= 2:
                        cv2.imwrite(f"test_crops/crop_{crop_idx}_img.png", crop_img)
                        cv2.imwrite(f"test_crops/crop_{crop_idx}_mask.png", crop_mask)
                        crop_idx += 1
                        if crop_idx > 10: break

def evaluate_ellipse(ellipse, stats_class, original_mask, source_type, debug_logger):
    center, axes, orientation = ellipse
    major = max(axes)
    minor = min(axes)
    if minor == 0:
        debug_logger.append(f"  [{source_type}] Rejected: minor axis is 0")
        return False
    
    area = math.pi * (major / 2) * (minor / 2)
    aspect_ratio = major / minor
    
    mean_a = stats_class['mean_area']
    std_a = stats_class['std_area']
    
    # Bug Fix 3: Tighten thresholds
    area_ok = (mean_a - 1.0*std_a < area < mean_a + 1.0*std_a)
    ar_ok = (aspect_ratio <= 1.8)
    
    # Bug Fix 2: Local crop IoE
    # Bounding box of ellipse
    rect = cv2.boundingRect(np.array(cv2.ellipse2Poly((int(center[0]), int(center[1])), (int(axes[0]/2), int(axes[1]/2)), int(orientation), 0, 360, 5)))
    x, y, w, h = rect
    
    # expand by 15%
    pad_w = int(w * 0.15)
    pad_h = int(h * 0.15)
    
    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(original_mask.shape[1], x + w + pad_w)
    y2 = min(original_mask.shape[0], y + h + pad_h)
    
    local_mask = original_mask[y1:y2, x1:x2]
    local_ellipse_mask = np.zeros_like(original_mask)
    cv2.ellipse(local_ellipse_mask, ellipse, 255, -1)
    local_ellipse_mask = local_ellipse_mask[y1:y2, x1:x2]
    
    intersection = np.logical_and(local_ellipse_mask > 0, local_mask > 0).sum()
    ellipse_area_px = (local_ellipse_mask > 0).sum()
    
    ioe = intersection / ellipse_area_px if ellipse_area_px > 0 else 0
    ioe_ok = (ioe >= 0.65)
    
    accepted = area_ok and ar_ok and ioe_ok
    
    debug_logger.append(f"  [{source_type}] Area: {area:.1f} (ok:{area_ok}), AR: {aspect_ratio:.2f} (ok:{ar_ok}), IoE: {ioe:.2f} (ok:{ioe_ok}) -> Accepted: {accepted}")
    
    return accepted

def iterative_peel_off(mask_blob, stats_class, basename):
    original_mask = mask_blob.copy()
    current_mask = mask_blob.copy()
    fitted_ellipses = []
    
    mean_single_area = stats_class.get('mean_area', 12239)
    iteration = 0
    max_iters = 10
    
    debug_log = []
    
    while iteration < max_iters:
        iteration += 1
        debug_log.append(f" Iteration {iteration}:")
        
        contours, _ = cv2.findContours(current_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            debug_log.append("  No contours found.")
            break
            
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        if area < mean_single_area * 0.3:
            debug_log.append("  Contour too small, exiting loop.")
            break
            
        # Bug Fix 1: Convexity defect detection first
        hull = cv2.convexHull(cnt, returnPoints=False)
        has_significant_defects = False
        concave_points = []
        
        if len(hull) >= 3:
            defects = cv2.convexityDefects(cnt, hull)
            if defects is not None and len(defects) > 0:
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i].flatten()
                    if d > 1500: # Distance threshold
                        concave_points.append(f)
                
                if len(concave_points) >= 2:
                    has_significant_defects = True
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
                            if evaluate_ellipse(ellipse, stats_class, original_mask, "Concave Arc", debug_log):
                                _, axes, _ = ellipse
                                area_e = math.pi * (axes[0]/2) * (axes[1]/2)
                                score = 1.0 / (abs(area_e - mean_single_area) + 1.0)
                                if score > best_score:
                                    best_score = score
                                    best_ellipse = ellipse
                                    
                    if best_ellipse is not None:
                        fitted_ellipses.append(best_ellipse)
                        cv2.ellipse(current_mask, best_ellipse, 0, -1)
                        continue # Successfully fitted an arc, go to next iteration
        
        # If no significant defects or no valid arc fit, attempt whole-blob shortcut
        if not has_significant_defects:
            if len(cnt) >= 5:
                full_ellipse = cv2.fitEllipse(cnt)
                if evaluate_ellipse(full_ellipse, stats_class, original_mask, "Whole Blob", debug_log):
                    fitted_ellipses.append(full_ellipse)
                    cv2.ellipse(current_mask, full_ellipse, 0, -1)
                    continue
            debug_log.append("  Whole blob check failed and no defects to split. Exiting loop.")
            break
        else:
            debug_log.append("  Defects found but all arc ellipses rejected. Exiting loop.")
            break
            
    return fitted_ellipses, debug_log

def main():
    if not os.path.exists("test_crops"):
        print("Extracting crops...")
        extract_crops()
        
    stats_rbc = {"mean_area": 12239.0, "std_area": 5631.0}
    os.makedirs("debug_results", exist_ok=True)
    
    target_crops = ["crop_0", "crop_1", "crop_9"]
    
    for basename in target_crops:
        img_file = f"test_crops/{basename}_img.png"
        mask_file = f"test_crops/{basename}_mask.png"
        if not os.path.exists(mask_file): continue
        
        img = cv2.imread(img_file)
        mask = cv2.imread(mask_file, cv2.IMREAD_GRAYSCALE)
        
        num_labels, labels = cv2.connectedComponents(mask)
        out_img = img.copy()
        
        print(f"\n--- Processing {basename} ---")
        
        for i in range(1, num_labels):
            blob_mask = (labels == i).astype(np.uint8) * 255
            print(f"Blob {i}:")
            
            # Draw concave points
            contours, _ = cv2.findContours(blob_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cnt = max(contours, key=cv2.contourArea)
                cv2.drawContours(out_img, [cnt], 0, (0, 255, 0), 1)
                hull = cv2.convexHull(cnt, returnPoints=False)
                if len(hull) >= 3:
                    defects = cv2.convexityDefects(cnt, hull)
                    if defects is not None:
                        for j in range(defects.shape[0]):
                            s, e, f, d = defects[j].flatten()
                            if d > 1500:
                                far = tuple(cnt[f][0])
                                cv2.circle(out_img, far, 3, (0, 0, 255), -1)
            
            fitted_ellipses, debug_log = iterative_peel_off(blob_mask, stats_rbc, basename)
            for log_line in debug_log:
                print(log_line)
                
            for ellipse in fitted_ellipses:
                cv2.ellipse(out_img, ellipse, (255, 0, 0), 2)
                
        cv2.imwrite(f"debug_results/{basename}_out.png", out_img)

if __name__ == "__main__":
    main()
