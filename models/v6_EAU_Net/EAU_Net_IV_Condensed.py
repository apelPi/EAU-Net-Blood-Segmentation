from google.colab import drive
drive.mount('/content/drive')

import os
!mkdir -p /content/dataset
!unzip -q "/content/drive/MyDrive/MTP-IV/Datasets/TXL-PBC.zip" -d /content/dataset
!pip install albumentations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import numpy as np
import glob
from scipy.ndimage import label, generate_binary_structure
import matplotlib.pyplot as plt
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class SEBlock(nn.Module):
    """Squeeze-and-Excitation Block for channel attention"""
    def __init__(self, channel, reduction=16):
        super().__init__()
        # A workaround for when channel//reduction is 0
        reduced_dim = max(1, channel // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, reduced_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced_dim, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class AWAREContextBlock(nn.Module):
    """AWARE Context Block (Bottleneck)
    Multi-scale Dilated Convolutions + Global Context + Channel Attention
    """
    def __init__(self, in_channels):
        super().__init__()
        # Parallel Multi-scale Dilated Convolutions (rates 1, 6, 12)
        # Using in_channels // 3 to maintain the aggregate feature size approximately
        reduced_c = max(1, in_channels // 3)
        self.conv1 = nn.Conv2d(in_channels, reduced_c, kernel_size=3, padding=1, dilation=1, bias=False)
        self.conv2 = nn.Conv2d(in_channels, reduced_c, kernel_size=3, padding=6, dilation=6, bias=False)
        self.conv3 = nn.Conv2d(in_channels, reduced_c, kernel_size=3, padding=12, dilation=12, bias=False)

        concat_channels = reduced_c * 3

        self.bn = nn.BatchNorm2d(concat_channels)
        self.relu = nn.ReLU(inplace=True)

        # Channel Attention Mechanism capturing Global and Local dependencies
        self.se = SEBlock(concat_channels)

        # Fusion down to the original bottleneck dimension
        self.fusion = nn.Conv2d(concat_channels, in_channels, kernel_size=1)

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)

        out = torch.cat([x1, x2, x3], dim=1)
        out = self.bn(out)
        out = self.relu(out)

        out = self.se(out)
        out = self.fusion(out)
        return out

class AttentionGate(nn.Module):
    """Attention Gate for filtering features between Encoder and Decoder"""
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )

        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        """
        g: gating signal (from decoder)
        x: features extracted (from encoder)
        """
        g1 = self.W_g(g)
        x1 = self.W_x(x)

        # In case the spatial dimensions don't match, match them
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode='bilinear', align_corners=True)

        psi = self.relu(g1 + x1)
        psi = self.psi(psi)

        # multiply feature map with attention filter
        return x * psi

class EAUNet(nn.Module):
    """Edge-Aware Attention U-Net
    Semantic segmentation of Blood Smear cells into 4 classes
    0 -> Background
    1 -> RBC
    2 -> WBC
    3 -> Platelet
    """
    def __init__(self, in_channels=3, num_classes=4):
        super().__init__()

        # --- Encoder ---
        self.enc1 = DoubleConv(in_channels, 32)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = DoubleConv(32, 64)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = DoubleConv(64, 128)
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = DoubleConv(128, 256)
        self.pool4 = nn.MaxPool2d(2)

        # --- Bottleneck ---
        self.enc5 = DoubleConv(256, 512)
        self.aware = AWAREContextBlock(512)

        # --- Decoder ---
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.ag4 = AttentionGate(F_g=256, F_l=256, F_int=128)
        self.dec4 = DoubleConv(512, 256) # 256 + 256

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.ag3 = AttentionGate(F_g=128, F_l=128, F_int=64)
        self.dec3 = DoubleConv(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.ag2 = AttentionGate(F_g=64, F_l=64, F_int=32)
        self.dec2 = DoubleConv(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.ag1 = AttentionGate(F_g=32, F_l=32, F_int=16)
        self.dec1 = DoubleConv(64, 32)

        # --- Outputs ---
        # Final segmentation mask: 4 channels
        self.final_seg = nn.Conv2d(32, num_classes, kernel_size=1)

        # Edge-Aware Branch: Predicts edge map from original RGB image
        self.edge_branch = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
            # Model predicts probabilities of edge pixels
            nn.Sigmoid()
        )

    def forward(self, x):
        # 1. Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        # 2. Bottleneck + AWARE Block
        e5 = self.enc5(self.pool4(e4))
        e5_aware = self.aware(e5)

        # 3. Decoder with Attention Gates
        d4 = self.up4(e5_aware)
        x4 = self.ag4(g=d4, x=e4)
        d4 = torch.cat([x4, d4], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        x3 = self.ag3(g=d3, x=e3)
        d3 = torch.cat([x3, d3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        x2 = self.ag2(g=d2, x=e2)
        d2 = torch.cat([x2, d2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        x1 = self.ag1(g=d1, x=e1)
        d1 = torch.cat([x1, d1], dim=1)
        d1 = self.dec1(d1)

        # 4. Outputs
        seg_out = self.final_seg(d1)
        edge_out = self.edge_branch(x)

        return seg_out, edge_out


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

def process_and_count_cells(seg_output, class_mapping=None, threshold_mult=0.1):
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

    unified_masks = np.argmax(seg_output, axis=1)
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


import cv2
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


class YOLO_Segmentation_Dataset(Dataset):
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
        edge_map = (mask_tensor != torch.roll(mask_tensor, shifts=1, dims=0)) | \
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


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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


def tta_inference(model, images):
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


print("--- Starting RBC MAE Tuning Sweep ---")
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

print(f"\n=> The exact optimal threshold is {best_thresh:.1f} with MAE {best_mae:.4f}")

