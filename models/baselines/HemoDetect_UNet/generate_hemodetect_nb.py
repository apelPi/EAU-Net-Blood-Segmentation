import json
import os

def create_notebook():
    notebook = {
        "cells": [],
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "name": "HemoDetect_Baseline_Colab.ipynb",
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

    add_markdown_cell("# HemoDetect Standard U-Net Baseline\n\nThis notebook implements the standard U-Net architecture from the paper *Leveraging U-Net for Efficient Blood Cell Segmentation and Classification*. It is designed to act as a comparative baseline against EAU-Net.")

    add_markdown_cell("## 1. Mount Google Drive")
    add_code_cell("from google.colab import drive\ndrive.mount('/content/drive')")

    add_markdown_cell("## 2. Extract Dataset\nWe extract TXL-PBC dataset to the local Colab disk to speed up IO bounds during dataloader fetch.")
    add_code_cell("import os\n!mkdir -p /content/dataset\n!unzip -q \"/content/drive/MyDrive/MTP-IV/Datasets/TXL-PBC.zip\" -d /content/dataset\n!pip install albumentations")

    add_markdown_cell("## 3. Setup Dependencies")
    add_code_cell("import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\nfrom torch.utils.data import Dataset, DataLoader\nimport albumentations as A\nfrom albumentations.pytorch import ToTensorV2\nfrom PIL import Image\nimport numpy as np\nimport glob\nfrom scipy.ndimage import label, generate_binary_structure\nimport cv2\nimport os")

    add_markdown_cell("## 4. Define Standard U-Net Architecture (HemoDetect)\nThis is a standard vanilla U-Net without Attention Gates, AWARE blocks, or custom edge map supervision.")
    add_code_cell("""class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=4):
        super(UNet, self).__init__()
        
        self.enc1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.enc3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.enc4 = DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.bottleneck = DoubleConv(512, 1024)
        
        self.up4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(1024, 512)
        
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(128, 64)
        
        self.final_conv = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        
        b = self.bottleneck(self.pool4(e4))
        
        d4 = self.up4(b)
        d4 = torch.cat((e4, d4), dim=1)
        d4 = self.dec4(d4)
        
        d3 = self.up3(d4)
        d3 = torch.cat((e3, d3), dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)
        d2 = torch.cat((e2, d2), dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        d1 = torch.cat((e1, d1), dim=1)
        d1 = self.dec1(d1)
        
        out = self.final_conv(d1)
        return out
""")

    add_markdown_cell("## 5. Generate Pseudo-Segmentation Masks\nTXL-PBC Dataset contains YOLO bounding boxes. We generate masks using GrabCut to maintain exact data parity with the EAU-Net evaluation.")
    add_code_cell("""def generate_pseudo_masks(base_dir):
    for split in ['train', 'val', 'test']:
        images_dir = os.path.join(base_dir, 'images', split)
        labels_dir = os.path.join(base_dir, 'labels', split)
        mask_dir = os.path.join(base_dir, 'SegmentationClass', split)
        os.makedirs(mask_dir, exist_ok=True)
        
        txt_files = glob.glob(os.path.join(labels_dir, '*.txt'))
        class_map = {0: 2, 1: 1, 2: 3} # Match EAU-Net target mapping
        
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
                rect_w, rect_h = xmax - xmin, ymax - ymin
                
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
        print(f"Generated {generated} masks for '{split}'")

dataset_base = ""
for dirpath, dirnames, filenames in os.walk('/content/dataset'):
    if 'images' in dirnames and 'labels' in dirnames:
        dataset_base = dirpath
        break

if dataset_base:
    generate_pseudo_masks(dataset_base)
else:
    print("TXL-PBC folders not found.")
""")

    add_markdown_cell("## 6. Dataset and DataLoader")
    add_code_cell("""class YOLO_Segmentation_Dataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        dataset_base = ""
        for dirpath, dirnames, filenames in os.walk(root_dir):
            if 'images' in dirnames and 'labels' in dirnames:
                dataset_base = dirpath
                break
                
        self.image_dir = os.path.join(dataset_base, 'images', split)
        self.mask_dir = os.path.join(dataset_base, 'SegmentationClass', split) 
        self.transform = transform
        
        if os.path.exists(self.image_dir):
            self.images = sorted(glob.glob(os.path.join(self.image_dir, '*.*')))
            self.images = [f for f in self.images if f.endswith('.jpg') or f.endswith('.png')]
        else:
            self.images = []

    def __len__(self): return len(self.images)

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
        
        return image, mask_tensor

transform = A.Compose([
    A.Resize(256, 256),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.HorizontalFlip(p=0.5),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

dataset_train = YOLO_Segmentation_Dataset(root_dir='/content/dataset', split='train', transform=transform)
dataset_val = YOLO_Segmentation_Dataset(root_dir='/content/dataset', split='val', transform=transform)
dataloader_train = DataLoader(dataset_train, batch_size=4, shuffle=True)
dataloader_val = DataLoader(dataset_val, batch_size=4, shuffle=False)
print(f"Loaded {len(dataset_train)} train and {len(dataset_val)} val images.")
""")

    add_markdown_cell("## 7. Training Loop\nWe use a standard CrossEntropy and Dice Loss combination without the edge supervision.")
    add_code_cell("""device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet(in_channels=3, num_classes=4).to(device)

class DiceLoss(nn.Module):
    def forward(self, inputs, targets, smooth=1):
        inputs = F.softmax(inputs, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=inputs.shape[1]).permute(0, 3, 1, 2).float()
        intersection = (inputs * targets_one_hot).sum(dim=(2, 3))
        cardinality = inputs.sum(dim=(2, 3)) + targets_one_hot.sum(dim=(2, 3))
        dice = (2. * intersection + smooth) / (cardinality + smooth)
        return 1 - dice.mean()

criterion_ce = nn.CrossEntropyLoss()
criterion_dice = DiceLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

num_epochs = 50
os.makedirs("/content/drive/MyDrive/MTP-IV/Baseline", exist_ok=True)
weights_path = '/content/drive/MyDrive/MTP-IV/Baseline/hemodetect_weights.pth'

if os.path.exists(weights_path):
    print("🧠 Existing Trained Weights detected in Drive! Loading directly into memory...")
    model.load_state_dict(torch.load(weights_path, map_location=device))
else:
    print("Starting intensive training (50 epochs)...")
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        
        for images, masks in dataloader_train:
            images = images.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            seg_out = model(images)
            
            loss_ce = criterion_ce(seg_out, masks)
            loss_dice = criterion_dice(seg_out, masks)
            loss = loss_ce + loss_dice
            
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        scheduler.step()
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss/len(dataloader_train):.4f}, LR: {scheduler.get_last_lr()[0]:.6f}")
        torch.save(model.state_dict(), weights_path)
    print("Training Complete. Final Model Saved to Baseline Folder!")
""")

    add_markdown_cell("## 8. Evaluation Metrics\nFor evaluation, we deliberately avoid advanced TTA and Watershed splitting. We use standard argmax and simple connected components for counting. This will show how much counting accuracy is lost on overlapping cells compared to EAU-Net.")
    add_code_cell("""def evaluate_model(model, dataloader, device):
    model.eval()
    ious, dices = {1: [], 2: [], 3: []}, {1: [], 2: [], 3: []}
    mae_diffs = {1: [], 2: [], 3: []}
    
    with torch.no_grad():
        for images, masks in dataloader:
            images = images.to(device)
            masks = masks.to(device)
            
            seg_out = model(images)
            preds = torch.argmax(F.softmax(seg_out, dim=1), dim=1)
            
            preds_np = preds.cpu().numpy()
            masks_np = masks.cpu().numpy()
            
            for i in range(images.size(0)):
                pred = preds_np[i]
                target = masks_np[i]
                
                gt_counts = {}
                for cls_id, cls_name in {1:"RBC", 2:"WBC", 3:"Platelet"}.items():
                    _, num_gt = label(target == cls_id, structure=generate_binary_structure(2, 2))
                    _, num_pred = label(pred == cls_id, structure=generate_binary_structure(2, 2))
                    
                    mae_diffs[cls_id].append(abs(num_gt - num_pred))
                    
                    pred_mask = (pred == cls_id)
                    target_mask = (target == cls_id)
                    
                    intersection = np.logical_and(pred_mask, target_mask).sum()
                    union = np.logical_or(pred_mask, target_mask).sum()
                    if union > 0: ious[cls_id].append(intersection / union)
                        
                    sum_masks = pred_mask.sum() + target_mask.sum()
                    if sum_masks > 0: dices[cls_id].append((2. * intersection) / sum_masks)
                        
    metrics_str = "--- HemoDetect Baseline Evaluation Results ---\\n"
    print(metrics_str)
    for cls_id, cls_name in {1:"RBC", 2:"WBC", 3:"Platelet"}.items():
        mean_iou = np.mean(ious[cls_id]) if ious[cls_id] else 0.0
        mean_dice = np.mean(dices[cls_id]) if dices[cls_id] else 0.0
        mean_mae = np.mean(mae_diffs[cls_id]) if mae_diffs[cls_id] else 0.0
        
        eval_str = f"Class {cls_name}: IoU={mean_iou:.4f}, Dice={mean_dice:.4f}, Count MAE={mean_mae:.4f}"
        print(eval_str)
        metrics_str += eval_str + "\\n"
        
    mIoU = np.mean([np.mean(ious[c]) for c in [1,2,3] if ious[c]])
    mDice = np.mean([np.mean(dices[c]) for c in [1,2,3] if dices[c]])
    print(f"Overall mIoU: {mIoU:.4f}, mDice: {mDice:.4f}")
    metrics_str += f"\\nOverall mIoU: {mIoU:.4f}, mDice: {mDice:.4f}\\n"
        
    with open("/content/drive/MyDrive/MTP-IV/Baseline/evaluation_results.txt", "w") as f:
        f.write(metrics_str)
    print("Metrics successfully saved to Drive!")

evaluate_model(model, dataloader_val, device)
""")

    with open("HemoDetect_Baseline_Colab.ipynb", "w") as f:
        json.dump(notebook, f, indent=1)
    print("HemoDetect_Baseline_Colab.ipynb generated successfully!")

if __name__ == "__main__":
    create_notebook()
