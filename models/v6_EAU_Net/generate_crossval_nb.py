import json
import os

def create_notebook():
    notebook = {
        "cells": [],
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "name": "EAUNet_BCCD_CrossVal.ipynb",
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

    add_markdown_cell("# EAU-Net BCCD Cross-Validation Notebook\n\nThis notebook evaluates the Version 6 EAU-Net weights against the unseen BCCD dataset to prove domain generalization.")

    add_markdown_cell("## 1. Mount Google Drive")
    add_code_cell("from google.colab import drive\ndrive.mount('/content/drive')")

    add_markdown_cell("## 2. Extract BCCD Dataset\nEnsure you have the BCCD dataset zipped in your Drive at the path below.")
    add_code_cell("import os\n!mkdir -p /content/dataset\n# Update this zip path if your BCCD dataset is named differently!\n!unzip -q \"/content/drive/MyDrive/MTP-IV/Datasets/BCCD_Dataset.zip\" -d /content/dataset\n!pip install albumentations")

    add_markdown_cell("## 3. Setup Dependencies")
    add_code_cell("import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\nfrom torch.utils.data import Dataset, DataLoader\nimport albumentations as A\nfrom albumentations.pytorch import ToTensorV2\nfrom PIL import Image\nimport numpy as np\nimport glob\nfrom scipy.ndimage import label, generate_binary_structure\nimport matplotlib.pyplot as plt\nimport os\nimport xml.etree.ElementTree as ET\nimport cv2")

    add_markdown_cell("## 4. Define EAU-Net Model Architecture")
    with open("model.py", "r") as f:
        add_code_cell(f.read())

    add_markdown_cell("## 5. Define Counting Logic")
    with open("counting.py", "r") as f:
        add_code_cell(f.read())

    add_markdown_cell("## 5.5 Generate BCCD Pseudo-Segmentation Masks\nBCCD uses Pascal VOC XML files. We parse them into Hybrid Pseudo-masks to calculate Cross-Dataset IoU/Dice.")
    add_code_cell("""import cv2
import glob
import os
import numpy as np
import xml.etree.ElementTree as ET
from tqdm import tqdm
import shutil

def generate_pseudo_masks(base_dir):
    annotations_dir = os.path.join(base_dir, 'Annotations')
    images_dir = os.path.join(base_dir, 'JPEGImages')
    mask_dir = os.path.join(base_dir, 'SegmentationClass')
    os.makedirs(mask_dir, exist_ok=True)
    
    xml_files = glob.glob(os.path.join(annotations_dir, '*.xml'))
    if len(xml_files) == 0:
        # Sometimes BCCD wraps it in another folder
        annotations_dir = os.path.join(base_dir, 'BCCD', 'Annotations')
        images_dir = os.path.join(base_dir, 'BCCD', 'JPEGImages')
        mask_dir = os.path.join(base_dir, 'BCCD', 'SegmentationClass')
        os.makedirs(mask_dir, exist_ok=True)
        xml_files = glob.glob(os.path.join(annotations_dir, '*.xml'))
        
    class_map = {'RBC': 1, 'WBC': 2, 'Platelets': 3}
    generated = 0
    
    for xml_file in tqdm(xml_files, desc="Generating BCCD masks"):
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
            
            # HYBRID SYNTHESIS LOGIC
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
            
        mask_path = os.path.join(mask_dir, os.path.basename(xml_file).replace('.xml', '.png'))
        cv2.imwrite(mask_path, mask)
        generated += 1
            
    print(f"Generated {generated} masks successfully for BCCD.")

dataset_base = ""
for dirpath, dirnames, filenames in os.walk('/content/dataset'):
    if 'Annotations' in dirnames and 'JPEGImages' in dirnames:
        dataset_base = dirpath
        break

if dataset_base:
    generate_pseudo_masks(dataset_base)
else:
    print("BCCD folders not found. Please ensure zip contains Annotations and JPEGImages folders.")
""")

    add_markdown_cell("## 6. Dataset and DataLoader")
    add_code_cell("""class BCCD_Segmentation_Dataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        dataset_base = ""
        for dirpath, dirnames, filenames in os.walk(root_dir):
            if 'Annotations' in dirnames and 'JPEGImages' in dirnames:
                dataset_base = dirpath
                break
                
        self.image_dir = os.path.join(dataset_base, 'JPEGImages')
        self.mask_dir = os.path.join(dataset_base, 'SegmentationClass') 
        self.transform = transform
        
        if os.path.exists(self.image_dir):
            self.images = sorted(glob.glob(os.path.join(self.image_dir, '*.jpg')))
        else:
            self.images = []

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        mask_path = os.path.join(self.mask_dir, os.path.basename(img_path).rsplit('.', 1)[0] + '.png')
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

# Evaluation Normalization (NO AUGMENTATIONS FOR INFERENCE)
transform = A.Compose([
    A.Resize(256, 256),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

dataset = BCCD_Segmentation_Dataset(root_dir='/content/dataset', transform=transform)
print(f"Loaded {len(dataset)} BCCD images for Cross-Validation.")
if len(dataset) > 0:
    dataloader = DataLoader(dataset, batch_size=4, shuffle=False)
else:
    print("Warning: Dataset not found in expected split path.")
""")

    add_markdown_cell("## 7. Load Version 6 Weights (NO TRAINING)")
    add_code_cell("""device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = EAUNet(in_channels=3, num_classes=4).to(device)

weights_path = '/content/drive/MyDrive/MTP-IV/Models/EAU-Net_IV(6)/EAUNet_weights.pth'

if os.path.exists(weights_path):
    print("🧠 Version 6 TXL-PBC Weights detected in Drive! Loading into memory for Cross-Validation...")
    model.load_state_dict(torch.load(weights_path, map_location=device))
else:
    print("❌ ERROR: V6 Weights not found at expected path! Cannot run Cross-Validation.")
    print("Make sure you have placed the weights at:", weights_path)
""")

    add_markdown_cell("## 8. Cross-Dataset Evaluation Metrics (TTA)")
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
                        
    print("--- CROSS-DATASET EVALUATION RESULTS (BCCD) ---")
    metrics_str = "--- CROSS-DATASET EVALUATION RESULTS (BCCD) ---" + chr(10)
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
        
    with open("/content/drive/MyDrive/MTP-IV/Models/EAU-Net_IV(6)/BCCD_crossval_results.txt", "w") as f:
        f.write(metrics_str)
    print("Cross-Validation Metrics saved to Drive!")

evaluate_model(model, dataloader, device)
""")

    with open("EAUNet_BCCD_CrossVal.ipynb", "w") as f:
        json.dump(notebook, f, indent=1)
    print("EAUNet_BCCD_CrossVal.ipynb generated successfully!")

if __name__ == "__main__":
    create_notebook()
