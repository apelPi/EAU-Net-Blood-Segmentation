import os
import glob
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import label, generate_binary_structure
from models.v6_EAU_Net.model import EAUNet
from models.v6_EAU_Net.counting import process_and_count_cells

def get_notebook_gt_counts(img, label_path):
    height, width = img.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    
    counts = {"RBC": 0, "WBC": 0, "Platelet": 0}
    if not os.path.exists(label_path):
        return counts
        
    class_map = {0: 2, 1: 1, 2: 3}
    
    with open(label_path, 'r') as f:
        lines = f.readlines()
        
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5: continue
            
        class_id = int(parts[0])
        if class_id not in class_map: continue
        target_id = class_map[class_id]
            
        x_center = float(parts[1]) * width
        y_center = float(parts[2]) * height
        w = float(parts[3]) * width
        h = float(parts[4]) * height
            
        xmin = max(0, int(x_center - w/2))
        ymin = max(0, int(y_center - h/2))
        xmax = min(width, int(x_center + w/2))
        ymax = min(height, int(y_center + h/2))
            
        rect_w = xmax - xmin
        rect_h = ymax - ymin
            
        if target_id == 1:
            cv2.ellipse(mask, (int(x_center), int(y_center)), (int(w/2), int(h/2)), 0, 0, 360, color=target_id, thickness=-1)
        else:
            if rect_w > 5 and rect_h > 5:
                rect = (xmin, ymin, rect_w, rect_h)
                bgdModel = np.zeros((1,65),np.float64)
                fgdModel = np.zeros((1,65),np.float64)
                gc_mask = np.zeros((height, width), np.uint8)
                try:
                    cv2.grabCut(img, gc_mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
                    obj_mask = np.where((gc_mask==1) | (gc_mask==3), target_id, 0).astype('uint8')
                    mask = np.maximum(mask, obj_mask)
                except:
                    cv2.ellipse(mask, (int(x_center), int(y_center)), (int(w/2), int(h/2)), 0, 0, 360, color=target_id, thickness=-1)
            else:
                cv2.ellipse(mask, (int(x_center), int(y_center)), (int(w/2), int(h/2)), 0, 0, 360, color=target_id, thickness=-1)

    for cls_id, cls_name in {1:"RBC", 2:"WBC", 3:"Platelet"}.items():
        _, num = label(mask == cls_id, structure=generate_binary_structure(2, 2))
        counts[cls_name] = num
        
    return counts

def tta_inference(model, images):
    out_base, _ = model(images)
    prob_base = F.softmax(out_base, dim=1)

    # 3 rotations
    images_rot90 = torch.rot90(images, k=1, dims=[2, 3])
    out_rot90, _ = model(images_rot90)
    prob_rot90 = torch.rot90(F.softmax(out_rot90, dim=1), k=-1, dims=[2, 3])

    images_rot180 = torch.rot90(images, k=2, dims=[2, 3])
    out_rot180, _ = model(images_rot180)
    prob_rot180 = torch.rot90(F.softmax(out_rot180, dim=1), k=-2, dims=[2, 3])

    images_rot270 = torch.rot90(images, k=3, dims=[2, 3])
    out_rot270, _ = model(images_rot270)
    prob_rot270 = torch.rot90(F.softmax(out_rot270, dim=1), k=-3, dims=[2, 3])

    # reflections
    images_hf = torch.flip(images, dims=[3])
    out_hf, _ = model(images_hf)
    prob_hf = torch.flip(F.softmax(out_hf, dim=1), dims=[3])

    images_vf = torch.flip(images, dims=[2])
    out_vf, _ = model(images_vf)
    prob_vf = torch.flip(F.softmax(out_vf, dim=1), dims=[2])

    images_hf_rot90 = torch.rot90(torch.flip(images, dims=[3]), k=1, dims=[2, 3])
    out_hf_rot90, _ = model(images_hf_rot90)
    prob_hf_rot90 = torch.flip(torch.rot90(F.softmax(out_hf_rot90, dim=1), k=-1, dims=[2, 3]), dims=[3])

    images_vf_rot90 = torch.rot90(torch.flip(images, dims=[2]), k=1, dims=[2, 3])
    out_vf_rot90, _ = model(images_vf_rot90)
    prob_vf_rot90 = torch.flip(torch.rot90(F.softmax(out_vf_rot90, dim=1), k=-1, dims=[2, 3]), dims=[2])

    return (prob_base + prob_rot90 + prob_rot180 + prob_rot270 + prob_hf + prob_vf + prob_hf_rot90 + prob_vf_rot90) / 8.0

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = EAUNet(in_channels=3, num_classes=4).to(device)
    weight_path = "EAUNet_weights.pth"
    if os.path.exists(weight_path):
        try:
            state_dict = torch.load(weight_path, map_location=device, weights_only=True)
            model.load_state_dict(state_dict)
            print("Loaded EAUNet weights successfully.")
        except Exception as e:
            print(f"Error loading weights: {e}")
            return
    else:
        print(f"Weights not found at {weight_path}")
        return
        
    model.eval()
    
    img_dir = "data/TXL-PBC_Dataset/TXL-PBC/images/test"
    label_dir = "data/TXL-PBC_Dataset/TXL-PBC/labels/test"
    
    img_files = glob.glob(os.path.join(img_dir, "*.*"))
    print(f"Evaluating on {len(img_files)} images.")
    
    total_mae = 0
    total_cells = 0
    total_mae_cls = {"RBC": 0, "WBC": 0, "Platelet": 0}
    total_cells_cls = {"RBC": 0, "WBC": 0, "Platelet": 0}
    
    fallback_stats = {"RBC": [0], "WBC": [0], "Platelet": [0]}
    
    with torch.no_grad():
        for img_path in img_files:
            filename = os.path.basename(img_path)
            label_name = os.path.splitext(filename)[0] + ".txt"
            label_path = os.path.join(label_dir, label_name)
            
            img = cv2.imread(img_path)
            if img is None:
                continue
                
            gt_counts = get_notebook_gt_counts(img, label_path)
            gt_total = sum(gt_counts.values())
                
            # Resize for model (256x256)
            img_resized = cv2.resize(img, (256, 256))
            
            # Convert BGR to RGB and normalize to tensor
            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
            img_tensor = torch.from_numpy(img_rgb).float().permute(2, 0, 1) / 255.0
            
            # ImageNet normalization
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            img_tensor = (img_tensor - mean) / std
            
            img_tensor = img_tensor.unsqueeze(0).to(device)
            
            # Forward pass with TTA
            seg_out = tta_inference(model, img_tensor)
            
            # Convert to numpy format expected by process_and_count_cells
            seg_np = seg_out.cpu().numpy() # Shape: (1, 4, H, W)
            
            pred_counts_list, _ = process_and_count_cells(seg_np, threshold_mult=0.2, fallback_stats=fallback_stats) # Notebook optimized to 0.2
            pred_counts = pred_counts_list[0]
            
            pred_total = sum(pred_counts.values())
            mae = abs(pred_total - gt_total)
            
            total_mae += mae
            total_cells += gt_total
            
            for cls in ["RBC", "WBC", "Platelet"]:
                total_mae_cls[cls] += abs(pred_counts[cls] - gt_counts[cls])
                total_cells_cls[cls] += gt_counts[cls]
            
    if len(img_files) > 0:
        avg_mae = total_mae / len(img_files)
        print(f"Baseline Mean Absolute Error (Total Cells): {avg_mae:.2f}")
        print(f"Total GT Cells: {total_cells}")
        for cls in ["RBC", "WBC", "Platelet"]:
            avg_cls_mae = total_mae_cls[cls] / len(img_files)
            print(f"{cls} MAE: {avg_cls_mae:.2f} (Total GT: {total_cells_cls[cls]}) | Fallback Blob Count: {fallback_stats[cls][0]}")

if __name__ == "__main__":
    main()
