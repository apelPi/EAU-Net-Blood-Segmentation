import json
import os

def create_notebook():
    notebook = {
        "cells": [],
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "name": "EAUNet_Colab.ipynb",
                "provenance": []
            },
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 0
    }

    def add_code_cell(source):
        notebook["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" if not line.endswith("\n") else line for line in source.split("\n")]
        })

    def add_markdown_cell(source):
        notebook["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" if not line.endswith("\n") else line for line in source.split("\n")]
        })

    add_markdown_cell("# EAU-Net Colab Training Notebook\n\nThis notebook sets up the EAU-Net model for segmentation of blood cells using the Google Drive dataset.")

    add_markdown_cell("## 1. Mount Google Drive")
    add_code_cell("from google.colab import drive\ndrive.mount('/content/drive')")

    add_markdown_cell("## 2. Extract Dataset\nWe extract it to the local Colab disk to speed up IO bounds during dataloader fetch.")
    add_code_cell("import os\n!mkdir -p /content/dataset\n!unzip -q \"/content/drive/MyDrive/MTP-IV/Datasets/TXL-PBC.zip\" -d /content/dataset\n!pip install albumentations")

    add_markdown_cell("## 3. Setup Dependencies")
    add_code_cell("import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\nfrom torch.utils.data import Dataset, DataLoader\nimport albumentations as A\nfrom albumentations.pytorch import ToTensorV2\nfrom PIL import Image\nimport numpy as np\nimport glob\nfrom scipy.ndimage import label, generate_binary_structure\nimport matplotlib.pyplot as plt\nimport os")

    add_markdown_cell("## 4. Define EAU-Net Model Architecture")
    with open("model.py", "r") as f:
        add_code_cell(f.read())

    add_markdown_cell("## 5. Define Counting Logic")
    with open("counting.py", "r") as f:
        add_code_cell(f.read())

    add_markdown_cell("## 5.5 Generate Pseudo-Segmentation Masks\\nTXL-PBC Dataset contains YOLO txt files. We must generate pixel masks to train the segmentation map.")
    add_code_cell("""import cv2
import glob
import os
import numpy as np

def generate_pseudo_masks(base_dir):
    # Base dir for TXL-PBC should have 'images' and 'labels' folders with 'train', 'val', 'test' inside
    for split in ['train', 'val']:
        images_dir = os.path.join(base_dir, 'images', split)
        labels_dir = os.path.join(base_dir, 'labels', split)
        mask_dir = os.path.join(base_dir, 'SegmentationClass', split)
        os.makedirs(mask_dir, exist_ok=True)
        
        txt_files = glob.glob(os.path.join(labels_dir, '*.txt'))
        
        # TXL-PBC classes: 0 -> WBC, 1 -> RBC, 2 -> Platelets
        # EAU-Net targets: 1 -> RBC, 2 -> WBC, 3 -> Platelets
        class_map = {0: 2, 1: 1, 2: 3}
        
        generated = 0
        for txt_file in txt_files:
            img_name_base = os.path.basename(txt_file).replace('.txt', '')
            img_path = os.path.join(images_dir, img_name_base + '.jpg')
            if not os.path.exists(img_path):
                img_path = os.path.join(images_dir, img_name_base + '.png')
                
            if not os.path.exists(img_path): continue
                
            img = cv2.imread(img_path)
            if img is None: continue
            
            height, width = img.shape[:2]
            mask = np.zeros((height, width), dtype=np.uint8)
            
            try:
                with open(txt_file, 'r') as f:
                    lines = f.readlines()
            except:
                continue
                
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
                
                # Bounding box coords
                xmin = max(0, int(x_center - w/2))
                ymin = max(0, int(y_center - h/2))
                xmax = min(width, int(x_center + w/2))
                ymax = min(height, int(y_center + h/2))
                
                rect_w = xmax - xmin
                rect_h = ymax - ymin
                
                # HYBRID SYNTHESIS LOGIC (V6)
                if target_id == 1:
                    # RBCs: Strictly use geometric Ellipses to prevent homogeneous boundary melting
                    cv2.ellipse(mask, (int(x_center), int(y_center)), (int(w/2), int(h/2)), 0, 0, 360, color=target_id, thickness=-1)
                else:
                    # WBCs & Platelets: Use organic GrabCut algorithm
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
                
            mask_path = os.path.join(mask_dir, os.path.basename(txt_file).replace('.txt', '.png'))
            cv2.imwrite(mask_path, mask)
            generated += 1
            
        print(f"Generated {generated} masks successfully for '{split}' split in {mask_dir}")

# Dynamically locate TXL-PBC root assuming it was unzipped inside dataset
dataset_base = ""
for dirpath, dirnames, filenames in os.walk('/content/dataset'):
    if 'images' in dirnames and 'labels' in dirnames:
        dataset_base = dirpath
        break

if dataset_base:
    generate_pseudo_masks(dataset_base)
else:
    print("TXL-PBC folders not found. Cannot generate masks.")
""")

    add_markdown_cell("## 6. Dataset and DataLoader\nUpdated to fetch natively from TXL-PBC train split folders.")
    add_code_cell("""class YOLO_Segmentation_Dataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        self.root_dir = root_dir
        # Locate the subfolder generated by unzip
        dataset_base = ""
        for dirpath, dirnames, filenames in os.walk(root_dir):
            if 'images' in dirnames and 'labels' in dirnames:
                dataset_base = dirpath
                break
                
        self.image_dir = os.path.join(dataset_base, 'images', split)
        self.mask_dir = os.path.join(dataset_base, 'SegmentationClass', split) 
        self.transform = transform
        
        if os.path.exists(self.image_dir):
            self.images = sorted(glob.glob(os.path.join(self.image_dir, '*')))
            self.images = [f for f in self.images if f.endswith('.jpg') or f.endswith('.png')]
        else:
            self.images = []

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load mask if it exists
        mask_path = os.path.join(self.mask_dir, os.path.basename(img_path).rsplit('.', 1)[0] + '.png')
        if os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        else:
            # Create a dummy mask if not found (0 Background)
            mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
            
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask_tensor = augmented['mask'].long()
        else:
            mask_tensor = torch.tensor(mask, dtype=torch.long)
        
        # Calculate edge map pseudo-labels: boundaries of the mask
        edge_map = (mask_tensor != torch.roll(mask_tensor, shifts=1, dims=0)) | \\
                   (mask_tensor != torch.roll(mask_tensor, shifts=1, dims=1))
        edge_map = edge_map.float().unsqueeze(0)
            
        return image, mask_tensor, edge_map

# Normalization via Albumentations
transform = A.Compose([
    A.Resize(256, 256),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.HorizontalFlip(p=0.5),
    A.ElasticTransform(p=0.2),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

dataset = YOLO_Segmentation_Dataset(root_dir='/content/dataset', split='train', transform=transform)
print(f"Loaded {len(dataset)} images.")
if len(dataset) > 0:
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
else:
    print("Warning: Dataset not found in expected split path. Check zip contents.")
""")

    add_markdown_cell("## 7. Training Loop")
    add_code_cell("""device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EAUNet(in_channels=3, num_classes=4).to(device)

class DiceLoss(nn.Module):
    def forward(self, inputs, targets, smooth=1):
        inputs = F.softmax(inputs, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=inputs.shape[1]).permute(0, 3, 1, 2).float()
        intersection = (inputs * targets_one_hot).sum(dim=(2, 3))
        cardinality = inputs.sum(dim=(2, 3)) + targets_one_hot.sum(dim=(2, 3))
        dice = (2. * intersection + smooth) / (cardinality + smooth)
        return 1 - dice.mean()

criterion_seg = DiceLoss()
criterion_edge = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

num_epochs = 50
weights_path = '/content/drive/MyDrive/MTP-IV/Models/EAU-Net_IV(6)/EAUNet_weights.pth'

if os.path.exists(weights_path):
    print("🧠 Existing Trained Weights detected in Drive! Skipping 50-Epoch training block and loading directly into memory...")
    model.load_state_dict(torch.load(weights_path, map_location=device))
else:
    print("Starting intensive training (50 epochs)...")
    !mkdir -p "/content/drive/MyDrive/MTP-IV/Models/EAU-Net_IV(6)"
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        if len(dataset) == 0:
            print("No data to train on! Please check Dataset Paths.")
            break
            
        for images, masks, edges in dataloader:
            images = images.to(device)
            masks = masks.to(device)
            edges = edges.to(device)
            
            optimizer.zero_grad()
            
            seg_out, edge_out = model(images)
            
            loss_seg = criterion_seg(seg_out, masks)
            loss_edge = criterion_edge(edge_out, edges)
            loss = loss_seg + 0.5 * loss_edge
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        scheduler.step()
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss/len(dataloader):.4f}, LR: {scheduler.get_last_lr()[0]:.6f}")
        
        # Save model checkpoint LIVE to Google Drive after every single epoch
        torch.save(model.state_dict(), weights_path)
    
    print("Training Complete. Final Model Saved!")
""")

    add_markdown_cell("## 8. Evaluation Metrics")
    add_code_cell("""def tta_inference(model, images):
    out_base, _ = model(images)
    prob_base = F.softmax(out_base, dim=1)
    
    images_hf = torch.flip(images, dims=[3])
    out_hf, _ = model(images_hf)
    prob_hf = torch.flip(F.softmax(out_hf, dim=1), dims=[3])
    
    images_vf = torch.flip(images, dims=[2])
    out_vf, _ = model(images_vf)
    prob_vf = torch.flip(F.softmax(out_vf, dim=1), dims=[2])
    
    return (prob_base + prob_hf + prob_vf) / 3.0

def evaluate_model(model, dataloader, device):
    model.eval()
    
    # Segmentation Metrics accumulators
    ious = {1: [], 2: [], 3: []} # RBC, WBC, Platelet
    dices = {1: [], 2: [], 3: []}
    
    # Counting Metrics accumulators
    mae_diffs = {1: [], 2: [], 3: []}
    
    with torch.no_grad():
        for images, masks, _ in dataloader:
            images = images.to(device)
            masks = masks.to(device)
            
            seg_out = tta_inference(model, images)
            preds = torch.argmax(seg_out, dim=1) # (B, H, W)
            
            # Move to CPU for numpy operations
            preds_np = preds.cpu().numpy()
            masks_np = masks.cpu().numpy()
            seg_out_np = seg_out.cpu().numpy()
            
            batch_counts, _ = process_and_count_cells(seg_out_np)
            
            for i in range(images.size(0)):
                pred = preds_np[i]
                target = masks_np[i]
                
                # Ground truth count
                gt_counts = {}
                for cls_id, cls_name in {1:"RBC", 2:"WBC", 3:"Platelet"}.items():
                    _, num = label(target == cls_id, structure=generate_binary_structure(2, 2))
                    gt_counts[cls_name] = num
                    
                    # MAE
                    pred_count = batch_counts[i][cls_name]
                    mae_diffs[cls_id].append(abs(gt_counts[cls_name] - pred_count))
                    
                    # IoU & Dice
                    pred_mask = (pred == cls_id)
                    target_mask = (target == cls_id)
                    
                    intersection = np.logical_and(pred_mask, target_mask).sum()
                    union = np.logical_or(pred_mask, target_mask).sum()
                    
                    if union > 0:
                        iou = intersection / union
                        ious[cls_id].append(iou)
                        
                    sum_masks = pred_mask.sum() + target_mask.sum()
                    if sum_masks > 0:
                        dice = (2. * intersection) / sum_masks
                        dices[cls_id].append(dice)
                        
    print("--- Evaluation Results ---")
    metrics_str = "--- Evaluation Results ---" + chr(10)
    for cls_id, cls_name in {1:"RBC", 2:"WBC", 3:"Platelet"}.items():
        mean_iou = np.mean(ious[cls_id]) if ious[cls_id] else 0.0
        mean_dice = np.mean(dices[cls_id]) if dices[cls_id] else 0.0
        mean_mae = np.mean(mae_diffs[cls_id]) if mae_diffs[cls_id] else 0.0
        
        eval_str = f"Class {cls_name}: IoU={mean_iou:.4f}, Dice={mean_dice:.4f}, Count MAE={mean_mae:.4f}"
        print(eval_str)
        metrics_str += eval_str + chr(10)
        
    mIoU = np.mean([np.mean(ious[c]) for c in [1,2,3] if ious[c]])
    mDice = np.mean([np.mean(dices[c]) for c in [1,2,3] if dices[c]])
    print(f"Overall mIoU: {mIoU:.4f}, mDice: {mDice:.4f}")
    metrics_str += f"Overall mIoU: {mIoU:.4f}, mDice: {mDice:.4f}" + chr(10)
        
    with open("/content/drive/MyDrive/MTP-IV/Models/EAU-Net_IV(6)/evaluation_results.txt", "w") as f:
        f.write(metrics_str)
    print("Metrics saved to Drive!")

evaluate_model(model, dataloader, device)
""")

    add_markdown_cell("## 9. Hyperparameter Sweep for RBC MAE\nLet's test adjusting the distance-transform threshold dynamically over the validation set without retraining!")
    add_code_cell("""print("--- Starting RBC MAE Tuning Sweep ---")
model.eval()

# We only care about RBC MAE for this sweep
thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
best_mae = float('inf')
best_thresh = 0.4

for t in thresholds:
    mae_acc = []
    with torch.no_grad():
        for images, masks, _ in dataloader:
            images = images.to(device)
            masks = masks.to(device)
            
            seg_out = tta_inference(model, images)
            seg_out_np = seg_out.cpu().numpy()
            masks_np = masks.cpu().numpy()
            
            # Pass our dynamic threshold
            batch_counts, _ = process_and_count_cells(seg_out_np, threshold_mult=t)
            
            for i in range(images.size(0)):
                target = masks_np[i]
                
                # Ground truth count for RBC (Class 1)
                _, gt_num = label(target == 1, structure=generate_binary_structure(2, 2))
                
                pred_count = batch_counts[i]["RBC"]
                mae_acc.append(abs(gt_num - pred_count))
                
    mean_mae = np.mean(mae_acc) if mae_acc else 0.0
    print(f"Threshold: {t:.1f} | RBC MAE: {mean_mae:.4f}")
    
    if mean_mae < best_mae:
        best_mae = mean_mae
        best_thresh = t

print(f"\\n=> The exact optimal threshold is {best_thresh:.1f} with MAE {best_mae:.4f}")
""")

    with open("EAUNet_Colab.ipynb", "w") as f:
        json.dump(notebook, f, indent=1)
    print("EAUNet_Colab.ipynb generated successfully!")

if __name__ == "__main__":
    create_notebook()
