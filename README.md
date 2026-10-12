# EAU-Net: Edge-Aware Attention U-Net for Blood Cell Segmentation

[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Mobile-based AI-powered CBC Analyzer for Point-of-Care Diagnostics**

This repository contains the official implementation of **EAU-Net (Edge-Aware Attention U-Net)**, developed as part of the MTP-IV thesis. The project introduces a novel approach to blood cell segmentation and counting, shifting the evaluation paradigm from traditional object detection metrics (like mAP and IoU) to clinically relevant counting metrics, primarily **Mean Absolute Error (MAE)**.

---
![Qualitative Results](models/v6_EAU_Net/qualitative_pipeline_results.png)
*Figure: EAU-Net Qualitative Segmentation and Counting Results*
---

## 📌 Project Overview
Traditional object detection networks often struggle with overlapping blood cells and dense clusters. EAU-Net addresses this by utilizing an Edge-Aware Attention mechanism to precisely segment complex cell morphologies. 

Key highlights of this research include:
- **EAU-Net (v6)**: The core segmentation architecture utilizing edge-aware attention mechanisms.
- **Domain Adaptive EAU-Net (v7)**: An advanced pipeline featuring zero-shot Cross-Dataset Validation (CDV) to ensure generalization across disparate hospital datasets and varying illumination conditions.
- **Distance-Transform Watershed**: A customized counting mechanism tailored for overlapping RBCs, WBCs, and Platelets.

## 📂 Repository Structure

The repository is structured to provide an "apples-to-apples" comparison between EAU-Net and state-of-the-art literature baselines (The Tri-Pillar Comparison Strategy).

```text
EAU-Net-Blood-Segmentation/
│
├── models/
│   ├── v6_EAU_Net/                      # Core EAU-Net Architecture
│   │   ├── model.py                     # PyTorch model definitions
│   │   ├── counting.py                  # Distance-Transform Watershed logic
│   │   └── EAUNet_Colab.ipynb           # Training/inference notebook
│   │
│   ├── v7_EAU_Net_Domain_Adaptation/    # Domain Adaptive Architecture (CDV)
│   │
│   ├── v8_EAU_Net/                      # Thesis-faithful rewrite + held-out evaluation (MTP-V)
│   │   ├── model.py                     # Edge branch on D1, AWARE r={1,6,12,18}
│   │   ├── pseudo_masks.py              # Hybrid GT + per-cell instance maps
│   │   ├── dataset.py                   # Instance-aware edge targets, box-count GT
│   │   ├── losses.py                    # CE + Dice + weighted edge BCE
│   │   ├── counting.py                  # Edge-guided watershed
│   │   ├── inference.py                 # 1/3/8-fold TTA
│   │   ├── train.py / evaluate.py
│   │
│   └── baselines/                       # State-of-the-art Replications
│       ├── HemoDetect_UNet/             # Standard U-Net Baseline
│       ├── MaskRCNN/                    # Attention-Enhanced Mask R-CNN
│       ├── Multiclass_UNet/             # Multiclass Semantic Segmentation
│       └── YOLOv8/                      # YOLOv8 detector + count-MAE evaluation (count_eval.py)
│
├── experiments/                         # Feasibility studies (SAM pseudo-masks) and figure scripts
├── report/
│   ├── EAUNet_Report/                   # LaTeX mid-term report (institute template)
│   └── EAUNet_Slides/                   # LaTeX Beamer slides for Presentation 1
├── docs/                                # ADVANCEMENTS, literature review, Q&A, to-do, figures
├── checkpoints/                         # Weights and eval JSONs (git-ignored)
├── data/TXL-PBC_Dataset/                # Dataset (git-ignored)
└── misc/                                # Earlier side experiments (ellipse peel-off, SINet)
```

## 🔧 v8: running locally

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/python -m pip install -r requirements.txt

.venv/Scripts/python -m models.v8_EAU_Net.pseudo_masks             # once, ~6 min
.venv/Scripts/python -m models.v8_EAU_Net.train --epochs 50
.venv/Scripts/python -m models.v8_EAU_Net.evaluate --arch v8 --weights checkpoints/v8/final.pth
```

`evaluate.py` picks the counting threshold on `val` and reports on `test`. The count ground truth is the
number of annotated boxes per image. Re-evaluate the predecessor's weights with
`--arch v6 --weights checkpoints/v6_EAUNet_weights.pth --tta 3`.

## ⚖️ Tri-Pillar Comparison Strategy
To rigorously validate the superiority of EAU-Net, this repository includes replicated baselines tested under identical conditions:
1. **Semantic Segmentation**: Standard U-Net and Multiclass U-Net models to benchmark raw pixel-level classification.
2. **Instance Segmentation**: Mask R-CNN to contrast bounding-box localization against semantic edge-awareness.
3. **Object Detection**: YOLOv8 (CBC-TXLNet) to demonstrate why direct counting (MAE) outperforms traditional object detectors (mAP) in dense clinical environments.

## 🚀 Getting Started

The easiest way to explore and run these models is via the provided Google Colab notebooks.

1. Navigate to any of the model directories (e.g., `models/v6_EAU_Net/`).
2. Open the `.ipynb` file (e.g., `EAUNet_Colab.ipynb`).
3. Click the **"Open in Colab"** button (or upload it directly to your Google Drive).
4. Run the cells sequentially to initialize the environment, load the weights, and execute the pipeline.

*(Note: Pre-trained weights `.pth` are excluded from this repository due to size constraints. Instructions to download or generate these weights are provided within the notebooks.)*

## 📊 Evaluation Metrics
This project emphasizes **Mean Absolute Error (MAE)** over Mean Average Precision (mAP). In clinical hematology, the absolute count of Red Blood Cells (RBCs), White Blood Cells (WBCs), and Platelets is critical for diagnosis. MAE directly reflects the clinical counting discrepancy, whereas mAP penalizes localization errors that do not affect the final cell count.

## 📝 Citation
If you find this code useful in your research, please consider citing this thesis work:

```bibtex
@article{Lokesh2026EAUNet,
  title={EAU-Net: Edge-Aware Attention U-Net for Blood Cell Segmentation},
  author={Lokesh},
  journal={MTP-IV Thesis, IIITM-G},
  year={2026}
}
```

## 📜 License
This project is open-source and available under the [MIT License](LICENSE).
