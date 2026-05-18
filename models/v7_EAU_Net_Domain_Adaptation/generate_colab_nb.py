import json
import os

def create_notebook():
    notebook = {
        "cells": [],
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "name": "EAUNet_Domain_Adaptation.ipynb",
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

    add_markdown_cell("# EAU-Net Domain Adaptation Notebook (V7)\n\nThis notebook trains the model simultaneously on TXL-PBC and BCCD to achieve Color Invariance.")

    add_markdown_cell("## 1. Mount Google Drive")
    add_code_cell("from google.colab import drive\ndrive.mount('/content/drive')")

    add_markdown_cell("## 2. Extract Dual Datasets\nWe extract both TXL-PBC and BCCD to local Colab disk.")
    add_code_cell("""import os
!mkdir -p /content/dataset/txl
!mkdir -p /content/dataset/bccd
!unzip -q "/content/drive/MyDrive/MTP-IV/Datasets/TXL-PBC.zip" -d /content/dataset/txl
!unzip -q "/content/drive/MyDrive/MTP-IV/Datasets/BCCD_Dataset.zip" -d /content/dataset/bccd
!pip install albumentations""")

    add_markdown_cell("## 3. Setup Dependencies")
    add_code_cell("import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\nfrom torch.utils.data import Dataset, DataLoader\nimport albumentations as A\nfrom albumentations.pytorch import ToTensorV2\nfrom PIL import Image\nimport numpy as np\nimport glob\nfrom scipy.ndimage import label, generate_binary_structure\nimport matplotlib.pyplot as plt\nimport os\nimport xml.etree.ElementTree as ET\nimport cv2\nimport shutil\nfrom tqdm import tqdm")

    add_markdown_cell("## 4. Define EAU-Net Model Architecture")
    with open("model.py", "r") as f:
        add_code_cell(f.read())

    add_markdown_cell("## 5. Define Counting Logic")
    with open("counting.py", "r") as f:
        add_code_cell(f.read())

    add_markdown_cell("## 5.5 Dual Hybrid Ground-Truth Synthesis\nGenerates Organic GrabCut masks for WBC/Platelets and rigid Ellipses for RBCs across BOTH datasets.")
    add_code_cell("""def generate_txl_masks(base_dir):
    drive_base_mask_dir = '/content/drive/MyDrive/MTP-IV/Datasets/TXL_SegmentationClass'
    for split in ['train', 'val']:
        images_dir = os.path.join(base_dir, 'images', split)
        labels_dir = os.path.join(base_dir, 'labels', split)
        local_mask_dir = os.path.join(base_dir, 'SegmentationClass', split)
        drive_mask_dir = os.path.join(drive_base_mask_dir, split)
        
        os.makedirs(local_mask_dir, exist_ok=True)
        os.makedirs(drive_mask_dir, exist_ok=True)
        
        txt_files = glob.glob(os.path.join(labels_dir, '*.txt'))
        class_map = {0: 2, 1: 1, 2: 3}
        generated = 0
        
        for txt_file in tqdm(txt_files, desc=f"TXL-PBC {split} masks"):
            mask_filename = os.path.basename(txt_file).replace('.txt', '.png')
            drive_mask_path = os.path.join(drive_mask_dir, mask_filename)
            local_mask_path = os.path.join(local_mask_dir, mask_filename)
            
            if os.path.exists(drive_mask_path):
                if not os.path.exists(local_mask_path):
                    shutil.copy(drive_mask_path, local_mask_path)
                generated += 1
                continue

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
                with open(txt_file, 'r') as f: lines = f.readlines()
            except: continue
                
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
                
            cv2.imwrite(local_mask_path, mask)
            cv2.imwrite(drive_mask_path, mask)
            generated += 1
            
        print(f"Verified/Generated {generated} masks successfully for TXL '{split}'")

def generate_bccd_masks(base_dir):
    annotations_dir = os.path.join(base_dir, 'Annotations')
    images_dir = os.path.join(base_dir, 'JPEGImages')
    local_mask_dir = os.path.join(base_dir, 'SegmentationClass')
    drive_mask_dir = '/content/drive/MyDrive/MTP-IV/Datasets/BCCD_SegmentationClass'
    
    os.makedirs(local_mask_dir, exist_ok=True)
    os.makedirs(drive_mask_dir, exist_ok=True)
    
    xml_files = glob.glob(os.path.join(annotations_dir, '*.xml'))
    if len(xml_files) == 0:
        annotations_dir = os.path.join(base_dir, 'BCCD', 'Annotations')
        images_dir = os.path.join(base_dir, 'BCCD', 'JPEGImages')
        local_mask_dir = os.path.join(base_dir, 'BCCD', 'SegmentationClass')
        os.makedirs(local_mask_dir, exist_ok=True)
        xml_files = glob.glob(os.path.join(annotations_dir, '*.xml'))
        
    class_map = {'RBC': 1, 'WBC': 2, 'Platelets': 3}
    generated = 0
    
    for xml_file in tqdm(xml_files, desc="BCCD masks"):
        mask_filename = os.path.basename(xml_file).replace('.xml', '.png')
        drive_mask_path = os.path.join(drive_mask_dir, mask_filename)
        local_mask_path = os.path.join(local_mask_dir, mask_filename)
        
        if os.path.exists(drive_mask_path):
            if not os.path.exists(local_mask_path):
                shutil.copy(drive_mask_path, local_mask_path)
            generated += 1
            continue
            
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        img_name = root.find('filename').text
        img_path = os.path.join(images_dir, img_name)
        if not os.path.exists(img_path): continue
            
        img = cv2.imread(img_path)
        if img is None: continue
        
        height, width = img.shape[:2]
        mask = np.zeros((height, width), dtype=np.uint8)
        
        for obj in root.findall('object'):
            name = obj.find('name').text
            if name not in class_map: continue
            target_id = class_map[name]
            
            bndbox = obj.find('bndbox')
            xmin = int(float(bndbox.find('xmin').text))
            ymin = int(float(bndbox.find('ymin').text))
            xmax = int(float(bndbox.find('xmax').text))
            ymax = int(float(bndbox.find('ymax').text))
            
            w = xmax - xmin
            h = ymax - ymin
            x_center = xmin + w/2
            y_center = ymin + h/2
            
            rect_w = w
            rect_h = h
            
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
            
        cv2.imwrite(local_mask_path, mask)
        cv2.imwrite(drive_mask_path, mask)
        generated += 1
            
    print(f"Verified/Generated {generated} masks successfully for BCCD.")

# Discover TXL-PBC
txl_base = ""
for dirpath, dirnames, filenames in os.walk('/content/dataset/txl'):
    if 'images' in dirnames and 'labels' in dirnames:
        txl_base = dirpath
        break
if txl_base:
    generate_txl_masks(txl_base)

# Discover BCCD
bccd_base = ""
for dirpath, dirnames, filenames in os.walk('/content/dataset/bccd'):
    if 'Annotations' in dirnames and 'JPEGImages' in dirnames:
        bccd_base = dirpath
        break
if bccd_base:
    generate_bccd_masks(bccd_base)
""")

    add_markdown_cell("## 6. Combined Unified DataLoader\nShuffles BCCD and TXL-PBC images together into the same batches to mathematically force color invariance.")
    add_code_cell("""class Combined_Segmentation_Dataset(Dataset):
    def __init__(self, txl_root, bccd_root, transform=None):
        self.transform = transform
        self.items = []
        
        # Load TXL (Train Split)
        if txl_root:
            txl_img_dir = os.path.join(txl_root, 'images', 'train')
            txl_mask_dir = os.path.join(txl_root, 'SegmentationClass', 'train')
            if os.path.exists(txl_img_dir):
                for img_path in sorted(glob.glob(os.path.join(txl_img_dir, '*.jpg'))) + sorted(glob.glob(os.path.join(txl_img_dir, '*.png'))):
                    mask_path = os.path.join(txl_mask_dir, os.path.basename(img_path).rsplit('.', 1)[0] + '.png')
                    self.items.append((img_path, mask_path))
                    
        # Load BCCD (All Images)
        if bccd_root:
            bccd_img_dir = os.path.join(bccd_root, 'JPEGImages')
            bccd_mask_dir = os.path.join(bccd_root, 'SegmentationClass')
            # Check if inside BCCD folder
            if not os.path.exists(bccd_img_dir):
                bccd_img_dir = os.path.join(bccd_root, 'BCCD', 'JPEGImages')
                bccd_mask_dir = os.path.join(bccd_root, 'BCCD', 'SegmentationClass')
                
            if os.path.exists(bccd_img_dir):
                for img_path in sorted(glob.glob(os.path.join(bccd_img_dir, '*.jpg'))):
                    mask_path = os.path.join(bccd_mask_dir, os.path.basename(img_path).rsplit('.', 1)[0] + '.png')
                    self.items.append((img_path, mask_path))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_path, mask_path = self.items[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        else:
            mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
            
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask_tensor = augmented['mask'].long()
        else:
            mask_tensor = torch.tensor(mask, dtype=torch.long)
        
        edge_map = (mask_tensor != torch.roll(mask_tensor, shifts=1, dims=0)) | \\
                   (mask_tensor != torch.roll(mask_tensor, shifts=1, dims=1))
        edge_map = edge_map.float().unsqueeze(0)
            
        return image, mask_tensor, edge_map

transform = A.Compose([
    A.Resize(256, 256),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.5), # Crucial for color invariance
    A.HorizontalFlip(p=0.5),
    A.ElasticTransform(p=0.2),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

dataset = Combined_Segmentation_Dataset(txl_root=txl_base, bccd_root=bccd_base, transform=transform)
print(f"Loaded {len(dataset)} Total Images for Domain Adaptation.")
if len(dataset) > 0:
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
else:
    print("Warning: No datasets found. Check extraction.")
""")

    add_markdown_cell("## 7. Domain Adaptation Training Loop")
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
weights_path = '/content/drive/MyDrive/MTP-IV/Models/EAU-Net_IV(7)/EAUNet_weights.pth'

if os.path.exists(weights_path):
    print("🧠 Version 7 Domain Adaptation Weights loaded directly from Drive!")
    model.load_state_dict(torch.load(weights_path, map_location=device))
else:
    print("Starting intensive Domain Adaptation training (50 epochs)...")
    !mkdir -p "/content/drive/MyDrive/MTP-IV/Models/EAU-Net_IV(7)"
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        if len(dataset) == 0:
            print("No data to train on!")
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
        
        torch.save(model.state_dict(), weights_path)
    
    print("Training Complete. Final Domain-Invariant Model Saved!")
""")

    add_markdown_cell("## 8. Universal Validation Evaluation (TTA)")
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
    
    ious = {1: [], 2: [], 3: []} 
    dices = {1: [], 2: [], 3: []}
    mae_diffs = {1: [], 2: [], 3: []}
    
    with torch.no_grad():
        for images, masks, _ in dataloader:
            images = images.to(device)
            masks = masks.to(device)
            
            seg_out = tta_inference(model, images)
            preds = torch.argmax(seg_out, dim=1)
            
            preds_np = preds.cpu().numpy()
            masks_np = masks.cpu().numpy()
            seg_out_np = seg_out.cpu().numpy()
            
            batch_counts, _ = process_and_count_cells(seg_out_np)
            
            for i in range(images.size(0)):
                pred = preds_np[i]
                target = masks_np[i]
                
                gt_counts = {}
                for cls_id, cls_name in {1:"RBC", 2:"WBC", 3:"Platelet"}.items():
                    _, num = label(target == cls_id, structure=generate_binary_structure(2, 2))
                    gt_counts[cls_name] = num
                    
                    pred_count = batch_counts[i][cls_name]
                    mae_diffs[cls_id].append(abs(gt_counts[cls_name] - pred_count))
                    
                    pred_mask = (pred == cls_id)
                    target_mask = (target == cls_id)
                    
                    intersection = np.logical_and(pred_mask, target_mask).sum()
                    union = np.logical_or(pred_mask, target_mask).sum()
                    
                    if union > 0:
                        ious[cls_id].append(intersection / union)
                        
                    sum_masks = pred_mask.sum() + target_mask.sum()
                    if sum_masks > 0:
                        dices[cls_id].append((2. * intersection) / sum_masks)
                        
    print("--- UNIVERSAL DOMAIN ADAPTATION RESULTS ---")
    metrics_str = "--- UNIVERSAL DOMAIN ADAPTATION RESULTS ---" + chr(10)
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
        
    with open("/content/drive/MyDrive/MTP-IV/Models/EAU-Net_IV(7)/domain_adaptation_results.txt", "w") as f:
        f.write(metrics_str)
    print("Metrics saved to Drive!")

# Using the training dataloader just to verify general convergence across domains.
# To do a pure holdout test, you would load just the BCCD or TXL test sets!
evaluate_model(model, dataloader, device)
""")

    with open("EAUNet_Domain_Adaptation.ipynb", "w") as f:
        json.dump(notebook, f, indent=1)
    print("EAUNet_Domain_Adaptation.ipynb generated successfully!")

if __name__ == "__main__":
    create_notebook()
