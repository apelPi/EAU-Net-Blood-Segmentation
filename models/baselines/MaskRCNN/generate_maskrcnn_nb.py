import json
import os

def create_notebook():
    notebook = {
        "cells": [],
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "name": "MaskRCNN_Baseline_Colab.ipynb",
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

    add_markdown_cell("# Attention-Enhanced Mask R-CNN Baseline\n\nThis notebook implements the Attention-Enhanced Mask R-CNN architecture from the 2026 IEEE paper. It is designed to act as an instance-segmentation baseline against EAU-Net.")

    add_markdown_cell("## 1. Mount Google Drive")
    add_code_cell("from google.colab import drive\ndrive.mount('/content/drive')")

    add_markdown_cell("## 2. Extract Dataset\nWe extract TXL-PBC dataset to the local Colab disk.")
    add_code_cell("import os\n!mkdir -p /content/dataset\n!unzip -q \"/content/drive/MyDrive/MTP-IV/Datasets/TXL-PBC.zip\" -d /content/dataset\n!pip install albumentations pycocotools")

    add_markdown_cell("## 3. Setup Dependencies")
    add_code_cell("import torch\nimport torch.nn as nn\nimport torch.nn.functional as F\nfrom torch.utils.data import Dataset, DataLoader\nimport torchvision\nfrom torchvision.models.detection import MaskRCNN\nfrom torchvision.models.detection.anchor_utils import AnchorGenerator\nfrom torchvision.models.detection.backbone_utils import resnet_fpn_backbone\nimport albumentations as A\nfrom albumentations.pytorch import ToTensorV2\nfrom PIL import Image\nimport numpy as np\nimport glob\nfrom scipy.ndimage import label, generate_binary_structure\nimport cv2\nimport os")

    add_markdown_cell("## 4. Define Attention-Enhanced Architecture (CBAM + Mask R-CNN)\nWe integrate a Convolutional Block Attention Module (CBAM) into the FPN-based ResNet50 backbone.")
    add_code_cell("""class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        out = x * self.ca(x)
        out = out * self.sa(out)
        return out

def get_model_instance_segmentation(num_classes):
    # Standard Mask R-CNN with ResNet50 backbone
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)
    
    # Inject Attention into the FPN feature maps
    # In torchvision, FPN is accessible via model.backbone.fpn
    # We will wrap the FPN to apply CBAM on the output features
    original_fpn_forward = model.backbone.fpn.forward
    
    cbam_layers = nn.ModuleDict({
        str(i): CBAM(256) for i in range(5)
    })
    
    def fpn_with_attention(x):
        features = original_fpn_forward(x)
        # Apply CBAM to each level of the FPN (P2, P3, P4, P5, pool)
        # Note: torchvision FPN returns a dict or list depending on version
        if isinstance(features, dict):
            for k in features:
                features[k] = cbam_layers[str(k) if str(k) in cbam_layers else '0'](features[k])
        return features

    model.backbone.fpn.forward = fpn_with_attention
    model.backbone.add_module("cbam", cbam_layers) # Ensure layers are registered

    # Get number of input features for the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    # Replace the pre-trained head with a new one
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # Now get the number of input features for the mask classifier
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    # And replace the mask predictor with a new one
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)

    return model
""")

    add_markdown_cell("## 5. Generate Pseudo-Segmentation Masks\nSame logic as EAU-Net to maintain data parity.")
    add_code_cell("""def generate_pseudo_masks(base_dir):
    for split in ['train', 'val', 'test']:
        images_dir = os.path.join(base_dir, 'images', split)
        labels_dir = os.path.join(base_dir, 'labels', split)
        mask_dir = os.path.join(base_dir, 'SegmentationClass', split)
        os.makedirs(mask_dir, exist_ok=True)
        
        txt_files = glob.glob(os.path.join(labels_dir, '*.txt'))
        class_map = {0: 2, 1: 1, 2: 3} # 1:RBC, 2:WBC, 3:Platelets
        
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

    add_markdown_cell("## 6. Instance Segmentation Dataset\nWe convert semantic masks into instance targets for Mask R-CNN.")
    add_code_cell("""class BloodCellInstanceDataset(Dataset):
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
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(mask_path) else np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
        
        obj_ids = np.unique(mask)
        obj_ids = obj_ids[obj_ids > 0] # Remove background
        
        masks = []
        labels = []
        boxes = []
        
        for obj_id in obj_ids:
            # We treat each semantic blob of a class as an instance
            # In a real instance dataset we'd have unique IDs per cell, 
            # here we use connected components on each class mask.
            class_mask = (mask == obj_id)
            labeled_array, num_features = label(class_mask)
            
            for i in range(1, num_features + 1):
                instance_mask = (labeled_array == i)
                pos = np.where(instance_mask)
                xmin = np.min(pos[1])
                xmax = np.max(pos[1])
                ymin = np.min(pos[0])
                ymax = np.max(pos[0])
                
                if xmax - xmin > 1 and ymax - ymin > 1:
                    masks.append(instance_mask)
                    labels.append(obj_id)
                    boxes.append([xmin, ymin, xmax, ymax])
        
        num_objs = len(labels)
        if num_objs == 0:
            # Handle empty images
            target = {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "masks": torch.zeros((0, image.shape[0], image.shape[1]), dtype=torch.uint8),
                "image_id": torch.tensor([idx]),
                "area": torch.zeros((0,), dtype=torch.float32),
                "iscrowd": torch.zeros((0,), dtype=torch.int64)
            }
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            masks = torch.as_tensor(np.array(masks), dtype=torch.uint8)
            image_id = torch.tensor([idx])
            area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
            iscrowd = torch.zeros((num_objs,), dtype=torch.int64)

            target = {
                "boxes": boxes,
                "labels": labels,
                "masks": masks,
                "image_id": image_id,
                "area": area,
                "iscrowd": iscrowd
            }

        if self.transform:
            # Basic transform for Mask R-CNN (resize/normalize)
            # Albumentations for masks requires some care for instance segmentation
            augmented = self.transform(image=image)
            image = augmented['image']
            
            # Simple resize for targets
            h, w = image.shape[-2:]
            orig_h, orig_w = mask.shape
            target['boxes'][:, [0, 2]] *= (w / orig_w)
            target['boxes'][:, [1, 3]] *= (h / orig_h)
            
            # Resize masks
            new_masks = []
            for m in target['masks']:
                m_np = m.numpy()
                m_resized = cv2.resize(m_np, (w, h), interpolation=cv2.INTER_NEAREST)
                new_masks.append(m_resized)
            target['masks'] = torch.as_tensor(np.array(new_masks), dtype=torch.uint8) if new_masks else torch.zeros((0, h, w), dtype=torch.uint8)

        return image, target

def collate_fn(batch):
    return tuple(zip(*batch))

transform = A.Compose([
    A.Resize(512, 512),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])

dataset_train = BloodCellInstanceDataset(root_dir='/content/dataset', split='train', transform=transform)
dataset_val = BloodCellInstanceDataset(root_dir='/content/dataset', split='val', transform=transform)
dataloader_train = DataLoader(dataset_train, batch_size=2, shuffle=True, collate_fn=collate_fn)
dataloader_val = DataLoader(dataset_val, batch_size=2, shuffle=False, collate_fn=collate_fn)
""")

    add_markdown_cell("## 7. Training Loop\nWe use the standard Mask R-CNN training procedure.")
    add_code_cell("""device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = get_model_instance_segmentation(num_classes=4).to(device)

params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

num_epochs = 50
os.makedirs("/content/drive/MyDrive/MTP-IV/Baseline", exist_ok=True)
weights_path = '/content/drive/MyDrive/MTP-IV/Baseline/maskrcnn_weights.pth'

if os.path.exists(weights_path):
    print("🧠 Loading existing weights...")
    model.load_state_dict(torch.load(weights_path, map_location=device))
else:
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        for images, targets in dataloader_train:
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            epoch_loss += losses.item()
            
        lr_scheduler.step()
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss/len(dataloader_train):.4f}")
        torch.save(model.state_dict(), weights_path)
""")

    add_markdown_cell("## 8. Evaluation Metrics\nWe evaluate instance segmentation results using the same logic as EAU-Net.")
    add_code_cell("""def evaluate_model(model, dataloader, device):
    model.eval()
    ious, dices = {1: [], 2: [], 3: []}, {1: [], 2: [], 3: []}
    mae_diffs = {1: [], 2: [], 3: []}
    
    with torch.no_grad():
        for images, targets in dataloader:
            images = list(image.to(device) for image in images)
            outputs = model(images)
            
            for i in range(len(images)):
                # Filter results by confidence
                high_conf = outputs[i]['scores'] > 0.5
                pred_labels = outputs[i]['labels'][high_conf].cpu().numpy()
                pred_masks = outputs[i]['masks'][high_conf].cpu().numpy()
                
                target_labels = targets[i]['labels'].cpu().numpy()
                target_masks = targets[i]['masks'].cpu().numpy()
                
                for cls_id, cls_name in {1:"RBC", 2:"WBC", 3:"Platelet"}.items():
                    # Count MAE
                    num_gt = np.sum(target_labels == cls_id)
                    num_pred = np.sum(pred_labels == cls_id)
                    mae_diffs[cls_id].append(abs(num_gt - num_pred))
                    
                    # Merge instances for IoU/Dice comparison
                    t_mask = np.zeros(images[0].shape[-2:], dtype=np.uint8)
                    for m in target_masks[target_labels == cls_id]:
                        t_mask = np.maximum(t_mask, m)
                    
                    p_mask = np.zeros(images[0].shape[-2:], dtype=np.uint8)
                    for m in pred_masks[pred_labels == cls_id]:
                        # pred masks are probabilities, threshold at 0.5
                        p_mask = np.maximum(p_mask, (m[0] > 0.5).astype(np.uint8))
                    
                    intersection = np.logical_and(p_mask, t_mask).sum()
                    union = np.logical_or(p_mask, t_mask).sum()
                    if union > 0: ious[cls_id].append(intersection / union)
                    
                    sum_masks = p_mask.sum() + t_mask.sum()
                    if sum_masks > 0: dices[cls_id].append((2. * intersection) / sum_masks)
                        
    metrics_str = "--- Attention Mask R-CNN Baseline Results ---\\n"
    for cls_id, cls_name in {1:"RBC", 2:"WBC", 3:"Platelet"}.items():
        mean_iou = np.mean(ious[cls_id]) if ious[cls_id] else 0.0
        mean_dice = np.mean(dices[cls_id]) if dices[cls_id] else 0.0
        mean_mae = np.mean(mae_diffs[cls_id]) if mae_diffs[cls_id] else 0.0
        
        eval_str = f"Class {cls_name}: IoU={mean_iou:.4f}, Dice={mean_dice:.4f}, Count MAE={mean_mae:.4f}"
        print(eval_str)
        metrics_str += eval_str + "\\n"
        
    with open("/content/drive/MyDrive/MTP-IV/Baseline/maskrcnn_evaluation_results.txt", "w") as f:
        f.write(metrics_str)
    print("Metrics saved!")

evaluate_model(model, dataloader_val, device)
""")

    with open("MaskRCNN_Baseline_Colab.ipynb", "w") as f:
        json.dump(notebook, f, indent=1)
    print("MaskRCNN_Baseline_Colab.ipynb generated successfully!")

if __name__ == "__main__":
    create_notebook()
