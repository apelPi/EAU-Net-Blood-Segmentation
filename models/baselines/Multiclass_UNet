import json
import os

def create_notebook():
    notebook = {
        "cells": [],
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "name": "Multiclass_Baseline_Colab.ipynb",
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

    add_markdown_cell("# Multiclass Semantic Segmentation Baseline\n\nResumable training with pre-generated masks loaded from Google Drive, featuring dynamic Morphological Boundary extraction to create a 5-class segmentation target (Background, RBC Interior, WBC Interior, Platelet Interior, Boundary).")

    add_markdown_cell("## 1. Mount Google Drive")
    add_code_cell("from google.colab import drive\ndrive.mount('/content/drive')")

    add_markdown_cell("## 2. Extract Dataset & Restore Masks")
    add_code_cell("""import os
!mkdir -p /content/dataset
!unzip -q "/content/drive/MyDrive/MTP-IV/Datasets/TXL-PBC.zip" -d /content/dataset
!pip install -q albumentations

DRIVE_MASKS_ZIP = '/content/drive/MyDrive/MTP-IV/Baseline/SegmentationClass.zip'

dataset_base = ''
for dirpath, dirnames, filenames in os.walk('/content/dataset'):
    if 'images' in dirnames and 'labels' in dirnames:
        dataset_base = dirpath
        break

seg_class_dir = os.path.join(dataset_base, 'SegmentationClass')

if os.path.exists(DRIVE_MASKS_ZIP):
    print('✅ Pre-generated masks found on Drive. Restoring...')
    os.makedirs(seg_class_dir, exist_ok=True)
    !unzip -q "{DRIVE_MASKS_ZIP}" -d "{dataset_base}"
    print('Masks restored!')
else:
    print('⚙️ No cached masks found. Will generate in next cell.')
""")

    add_markdown_cell("## 3. Generate Masks (Skip if Already Restored)")
    add_code_cell("""import cv2, glob, numpy as np

def generate_pseudo_masks(base_dir):
    for split in ['train', 'val', 'test']:
        images_dir = os.path.join(base_dir, 'images', split)
        labels_dir = os.path.join(base_dir, 'labels', split)
        mask_dir   = os.path.join(base_dir, 'SegmentationClass', split)
        os.makedirs(mask_dir, exist_ok=True)
        class_map  = {0: 2, 1: 1, 2: 3}
        txt_files  = glob.glob(os.path.join(labels_dir, '*.txt'))
        generated  = 0
        for txt_file in txt_files:
            stem     = os.path.basename(txt_file).replace('.txt', '')
            img_path = os.path.join(images_dir, stem + '.jpg')
            if not os.path.exists(img_path):
                img_path = os.path.join(images_dir, stem + '.png')
            if not os.path.exists(img_path): continue
            img = cv2.imread(img_path)
            if img is None: continue
            H, W = img.shape[:2]
            mask = np.zeros((H, W), dtype=np.uint8)
            try:
                lines = open(txt_file).readlines()
            except: continue
            for line in lines:
                p = line.strip().split()
                if len(p) != 5: continue
                cid = int(p[0])
                if cid not in class_map: continue
                tid = class_map[cid]
                xc, yc = float(p[1])*W, float(p[2])*H
                bw, bh = float(p[3])*W, float(p[4])*H
                x1 = max(0, int(xc-bw/2)); y1 = max(0, int(yc-bh/2))
                x2 = min(W, int(xc+bw/2)); y2 = min(H, int(yc+bh/2))
                rw, rh = x2-x1, y2-y1
                if rw > 5 and rh > 5:
                    bgd = np.zeros((1,65), np.float64)
                    fgd = np.zeros((1,65), np.float64)
                    gc  = np.zeros((H,W),  np.uint8)
                    try:
                        cv2.grabCut(img, gc, (x1,y1,rw,rh), bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
                        mask = np.maximum(mask, np.where((gc==1)|(gc==3), tid, 0).astype('uint8'))
                    except:
                        cv2.ellipse(mask,(int(xc),int(yc)),(int(bw/2),int(bh/2)),0,0,360,tid,-1)
                else:
                    cv2.ellipse(mask,(int(xc),int(yc)),(int(bw/2),int(bh/2)),0,0,360,tid,-1)
            cv2.imwrite(os.path.join(mask_dir, stem+'.png'), mask)
            generated += 1
        print(f"Generated {generated} masks for '{split}'")

if not os.path.exists(DRIVE_MASKS_ZIP):
    print('⚙️ Running GrabCut mask generation (this takes ~2 hrs)...')
    generate_pseudo_masks(dataset_base)
    print('💾 Saving masks to Drive for future runs...')
    os.makedirs('/content/drive/MyDrive/MTP-IV/Baseline', exist_ok=True)
    !cd "{dataset_base}" && zip -rq "{DRIVE_MASKS_ZIP}" SegmentationClass/
    print('✅ Masks saved to Drive!')
else:
    print('✅ Masks already restored from Drive. Skipping GrabCut.')
""")

    add_markdown_cell("## 4. Setup Dependencies")
    add_code_cell("""import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from scipy.ndimage import label, generate_binary_structure
import albumentations as A
from albumentations.pytorch import ToTensorV2
print('Dependencies ready. GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')
""")

    add_markdown_cell("## 5. Multiclass U-Net Architecture (5 Classes)")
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
    def forward(self, x): return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=5):
        super(UNet, self).__init__()
        self.enc1 = DoubleConv(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(512, 1024)
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = DoubleConv(1024, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = DoubleConv(128, 64)
        self.final_conv = nn.Conv2d(64, num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        b = self.bottleneck(self.pool4(e4))
        d4 = self.dec4(torch.cat((e4, self.up4(b)), dim=1))
        d3 = self.dec3(torch.cat((e3, self.up3(d4)), dim=1))
        d2 = self.dec2(torch.cat((e2, self.up2(d3)), dim=1))
        d1 = self.dec1(torch.cat((e1, self.up1(d2)), dim=1))
        return self.final_conv(d1)
""")

    add_markdown_cell("## 6. Multiclass Dataset (Dynamic Boundary Extraction)")
    add_code_cell("""class MulticlassBoundaryDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):
        base = ''
        for dp, dn, _ in os.walk(root_dir):
            if 'images' in dn and 'labels' in dn: base = dp; break
        self.image_dir = os.path.join(base, 'images', split)
        self.mask_dir  = os.path.join(base, 'SegmentationClass', split)
        self.transform = transform
        self.images = sorted([f for f in glob.glob(os.path.join(self.image_dir, '*.*'))
                              if f.endswith(('.jpg', '.png'))]) if os.path.exists(self.image_dir) else []

    def __len__(self): return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        mask_path = os.path.join(self.mask_dir, os.path.basename(img_path).rsplit('.', 1)[0] + '.png')
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(mask_path) else np.zeros(image.shape[:2], np.uint8)

        # Create a dynamic 5-class target
        # 0: Background, 1: RBC Interior, 2: WBC Interior, 3: Platelet Interior, 4: Boundary
        boundary_width = 3
        kernel = np.ones((boundary_width, boundary_width), np.uint8)
        
        # Dilate all cells to find overall coverage
        all_cells = (mask > 0).astype(np.uint8)
        dilated_cells = cv2.dilate(all_cells, kernel, iterations=1)
        eroded_cells = cv2.erode(all_cells, kernel, iterations=1)
        
        # The boundary is the difference between dilated and eroded
        boundary_mask = (dilated_cells - eroded_cells) > 0
        
        # Construct final mask
        # Start with original labels but shrink them to just the interior
        final_mask = np.copy(mask)
        final_mask[~eroded_cells.astype(bool)] = 0 # Clear everything outside interior
        
        # Overlay the boundary class (ID 4)
        final_mask[boundary_mask] = 4

        if self.transform:
            augmented = self.transform(image=image, mask=final_mask)
            image = augmented['image']
            final_mask = augmented['mask'].long()
        else:
            final_mask = torch.tensor(final_mask, dtype=torch.long)
            
        return image, final_mask

tfm = A.Compose([
    A.Resize(256, 256),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.HorizontalFlip(p=0.5),
    A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ToTensorV2()
])
tfm_val = A.Compose([
    A.Resize(256, 256),
    A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ToTensorV2()
])

dl_train = DataLoader(MulticlassBoundaryDataset('/content/dataset','train',tfm), batch_size=4, shuffle=True)
dl_val   = DataLoader(MulticlassBoundaryDataset('/content/dataset','val',tfm_val), batch_size=4, shuffle=False)
print(f'Train: {len(dl_train.dataset)} | Val: {len(dl_val.dataset)}')
""")

    add_markdown_cell("## 7. Resumable Training Loop")
    add_code_cell("""device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model  = UNet(in_channels=3, num_classes=5).to(device) # 5 classes now!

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
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

CKPT_PATH    = '/content/drive/MyDrive/MTP-IV/Baseline/multiclass_unet_checkpoint.pth'
WEIGHTS_PATH = '/content/drive/MyDrive/MTP-IV/Baseline/multiclass_unet_weights.pth'
os.makedirs('/content/drive/MyDrive/MTP-IV/Baseline', exist_ok=True)

start_epoch = 0
num_epochs  = 50

if os.path.exists(CKPT_PATH):
    print('🔄 Resuming from checkpoint...')
    ckpt = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    optimizer.load_state_dict(ckpt['optimizer_state'])
    lr_scheduler.load_state_dict(ckpt['scheduler_state'])
    start_epoch = ckpt['epoch'] + 1
    print(f'   ↳ Resumed from epoch {start_epoch}/{num_epochs}')
elif os.path.exists(WEIGHTS_PATH):
    print('✅ Final weights found. Loading for evaluation only.')
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    start_epoch = num_epochs

if start_epoch < num_epochs:
    print(f'🚀 Training from epoch {start_epoch+1} to {num_epochs}...')
    for epoch in range(start_epoch, num_epochs):
        model.train()
        epoch_loss = 0
        for images, masks in dl_train:
            images = images.to(device)
            masks  = masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            
            loss = criterion_ce(outputs, masks) + criterion_dice(outputs, masks)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        lr_scheduler.step()
        avg_loss = epoch_loss / len(dl_train)
        print(f'Epoch [{epoch+1}/{num_epochs}] Loss: {avg_loss:.4f} LR: {lr_scheduler.get_last_lr()[0]:.6f}')
        torch.save({'epoch': epoch, 'model_state': model.state_dict(),
                    'optimizer_state': optimizer.state_dict(),
                    'scheduler_state': lr_scheduler.state_dict()}, CKPT_PATH)
    torch.save(model.state_dict(), WEIGHTS_PATH)
    print('✅ Training complete. Final weights saved to Drive!')
else:
    print('✅ Training already complete.')
""")

    add_markdown_cell("## 8. Evaluation Metrics\nBecause boundaries are predicted as Class 4, the interior predictions for clustered cells naturally separate. We run simple connected components on the interiors.")
    add_code_cell("""def evaluate_model(model, dataloader, device):
    model.eval()
    ious = {1:[],2:[],3:[]}; dices = {1:[],2:[],3:[]}; mae_diffs = {1:[],2:[],3:[]}
    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(device)
            targets = targets.cpu().numpy()
            outputs = model(images)
            preds = torch.argmax(F.softmax(outputs, dim=1), dim=1).cpu().numpy()
            
            for i in range(len(images)):
                pred = preds[i]
                target = targets[i]
                
                for cid, cn in {1:'RBC',2:'WBC',3:'Platelet'}.items():
                    # Count MAE on interiors!
                    _, num_gt = label(target == cid, structure=generate_binary_structure(2, 2))
                    _, num_pred = label(pred == cid, structure=generate_binary_structure(2, 2))
                    mae_diffs[cid].append(abs(num_gt - num_pred))
                    
                    # Compute IoU/Dice mapping boundary back to class temporarily, or just comparing interiors
                    # The paper evaluates segmentation accuracy on the interiors.
                    p_mask = (pred == cid)
                    t_mask = (target == cid)
                    
                    inter = np.logical_and(p_mask, t_mask).sum()
                    union = np.logical_or(p_mask, t_mask).sum()
                    if union > 0: ious[cid].append(inter/union)
                    if (p_mask.sum()+t_mask.sum()) > 0: dices[cid].append(2.*inter/(p_mask.sum()+t_mask.sum()))
                    
    out = '--- Multiclass Boundary U-Net Baseline Results ---\\n'
    for cid, cn in {1:'RBC',2:'WBC',3:'Platelet'}.items():
        s = f'Class {cn}: IoU={np.mean(ious[cid]):.4f}, Dice={np.mean(dices[cid]):.4f}, Count MAE={np.mean(mae_diffs[cid]):.4f}'
        print(s); out += s + '\\n'
        
    mIoU = np.mean([np.mean(ious[c]) for c in [1,2,3] if ious[c]])
    mDice = np.mean([np.mean(dices[c]) for c in [1,2,3] if dices[c]])
    print(f"Overall mIoU: {mIoU:.4f}, mDice: {mDice:.4f}")
    out += f"\\nOverall mIoU: {mIoU:.4f}, mDice: {mDice:.4f}\\n"
        
    with open('/content/drive/MyDrive/MTP-IV/Baseline/multiclass_evaluation_results.txt', 'w') as f: f.write(out)
    print('Metrics saved to Drive!')

evaluate_model(model, dl_val, device)
""")

    with open("Multiclass_Baseline_Colab.ipynb", "w") as f:
        json.dump(notebook, f, indent=1)
    print("Multiclass_Baseline_Colab.ipynb generated successfully!")

if __name__ == "__main__":
    create_notebook()
