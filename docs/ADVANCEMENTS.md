# EAU-Net: Advancements over the MTP-IV Baseline

**Scope:** continuation of the MTP-IV thesis *Edge-Aware Attention U-Net (EAU-Net) for Efficient Blood Cell Segmentation and Counting* (report in [`Lokesh_MTP_IV_Report_Final.pdf`](Lokesh_MTP_IV_Report_Final.pdf)).
**Dataset:** TXL-PBC: 882 train / 252 val / 126 test images, with YOLO bounding boxes for WBC, RBC and Platelet.
**Code:** [`models/v8_EAU_Net/`](../models/v8_EAU_Net/). The predecessor's code is in [`models/v6_EAU_Net/`](../models/v6_EAU_Net/).

---

## 1. Summary

| | What changed |
|---|---|
| **Audit** | Re-read the v6 code against the thesis. Found that the reported metrics came from the training split, the edge branch never influenced segmentation, and the count ground truth undercounted RBCs by roughly half. |
| **Architecture** | Built v8, which implements what the thesis describes: edge branch on decoder features, AWARE rates {1, 6, 12, 18}, thesis channel widths, and the composite loss with a weighted edge term. |
| **Supervision** | Edge targets now come from per-cell instance maps, so the seam between touching RBCs is labelled. |
| **Evaluation** | Counting parameters are tuned on val and reported once on test, with no augmentation. Count ground truth is the number of annotated boxes. |
| **Counting** | Edge-guided watershed with per-blob peak thresholds and per-class fragment filtering. This fixed over-splitting. |
| **Results** | Test RBC count MAE 1.119 (bias +0.10), WBC 0.071, Platelet 0.032, mIoU 0.823, all on held-out data. |
| **Ablation** | 512×512 input does not beat 256×256, so the model stays at 256. |
| **Engineering** | Local CUDA training on an RTX 2050 (4 GB), checkpoint resume, gradient accumulation, and a reorganised repository. |

---

## 2. Audit of the v6 implementation

The thesis text was compared line by line with the code that produced its numbers ([`EAU_Net_IV_Condensed.py`](../models/v6_EAU_Net/EAU_Net_IV_Condensed.py), identical to `EAU_Net_IV(6).ipynb`).

### 2.1 Issues that change the reported results

| # | Issue | Evidence | Consequence |
|---|---|---|---|
| 1 | **Metrics were computed on the training set.** Only `split='train'` is loaded. `evaluate_model` and the watershed threshold sweep both use that same loader, with random augmentation still active. | `evaluate_model(model, dataloader, device)` and the sweep loop | The thesis's mIoU 82.47% and RBC MAE 0.9376 are training-set numbers, with the threshold also tuned on training data. |
| 2 | **The edge branch is disconnected from segmentation.** `edge_branch` takes the raw RGB input `x`, not the decoder output `D1` (thesis Eq. 3.16). | `edge_out = self.edge_branch(x)` | The edge loss sends no gradient to the encoder or decoder. The paper's central innovation had no effect on the segmentation output, and its prediction was never used at inference. |
| 3 | **Edge targets miss the RBC–RBC seam.** Edges were computed on the *semantic* mask, where touching RBCs share label 1, so no boundary exists between them. `torch.roll` also wraps around, adding false edges on image borders. | `mask != torch.roll(mask, 1, dims)` | The supervision never contains the separating valleys the method claims to learn. |
| 4 | **The count ground truth undercounts.** GT counts were connected components of the pseudo-mask, and overlapping ellipses merge into single components. | `label(target == cls_id, ...)` | On test, CC finds **6.19 RBCs per image vs 13.48 annotated boxes**. MAE against this target rewards undercounting. |

### 2.2 Differences between the thesis text and the code

| Thesis | v6 code |
|---|---|
| AWARE rates {1, 6, 12, 18}; concat → 1×1 fusion → SE | Rates {1, 6, 12}; concat → BN/ReLU → SE → 1×1 |
| Channels 64 → 1024 | 32 → 512 |
| Loss: BCE + Dice + edge BCE (w_pos = 10) | Dice + 0.5 × unweighted BCE |
| Edge labels via dilation − erosion (Eq. 3.17) | XOR with `torch.roll` |
| 8-fold TTA | 3-fold (identity, horizontal flip, vertical flip) |

### 2.3 The v6 checkpoint under honest evaluation

Re-evaluated with the v8 protocol (test split, threshold tuned on val, box-count GT, 3-fold TTA as in v6):

| Class | Dice | IoU | Count MAE | Bias |
|---|---|---|---|---|
| RBC | 0.565 | 0.468 | 7.111 | −7.05 |
| WBC | 0.667 | 0.547 | 1.016 | +0.95 |
| Platelet | 0.306 | 0.222 | 0.190 | −0.06 |
| **mIoU / mDice** | | | **0.412 / 0.513** | |

> **Caveat:** this checkpoint scores RBC Dice ≈ 0.52 *even on its own training images*, and changing the input normalisation does not help. It is therefore probably not the checkpoint behind the thesis numbers. The original weights from the predecessor's Drive (`MTP-IV/Models/EAU-Net_IV(6)/`) are needed for a definitive comparison. Until then, treat this row as indicative.

---

## 3. v8: thesis-faithful architecture

| Component | v8 implementation | File |
|---|---|---|
| Encoder–decoder | 4-stage U-Net, channels 64 → 1024 (42.0M params), `--base 32` for v6 width | [`model.py`](../models/v8_EAU_Net/model.py) |
| AWARE bottleneck | Parallel 3×3 atrous branches r ∈ {1, 6, 12, 18} (each conv-BN-ReLU) → concat → 1×1 fusion → SE recalibration | `model.py` |
| Attention gates | Additive spatial AGs on all four skip connections | `model.py` |
| **Edge branch** | **Reads the final decoder features D1** (3×3 conv-BN-ReLU → 1×1), so edge supervision shapes the shared representation. Verified: the edge loss alone produces non-zero encoder gradients. | `model.py` |
| Loss | L = CE + Dice (foreground classes, batch-accumulated) + BCE-with-logits on edges, `pos_weight = 10` | [`losses.py`](../models/v8_EAU_Net/losses.py) |
| TTA | Full 8-fold dihedral group (4 rotations × flip). Inverse transforms verified exact. | [`inference.py`](../models/v8_EAU_Net/inference.py) |

---

## 4. Pseudo-masks with instance-aware edges

[`pseudo_masks.py`](../models/v8_EAU_Net/pseudo_masks.py) keeps the hybrid recipe (algebraic ellipses for RBCs, GrabCut for WBCs and platelets) but writes **two maps per image**:

- `*_sem.png`: semantic class map (0 background, 1 RBC, 2 WBC, 3 Platelet)
- `*_inst.png`: uint16 instance map with one ID per annotated box

Edge targets are the morphological gradient of the **instance** map (Eq. 3.17 applied per cell), computed after augmentation:

```
edge = dilate(inst, 3×3 disk) != erode(inst, 3×3 disk)
```

This labels the seam between touching cells, which the semantic-map version cannot do. On a sample val image, the instance edges contain 3,748 px against 2,190 px for v6's version.

Other changes:
- Masks are generated once for **train, val and test** (v6 skipped test).
- GrabCut runs on a cropped ROI around each box, with a fixed RNG seed for reproducibility.
- Paint order is RBC → WBC → Platelet, so small platelets are not overwritten.

---

## 5. Held-out evaluation

[`evaluate.py`](../models/v8_EAU_Net/evaluate.py):

1. **Split hygiene.** Counting parameters are tuned on `val`. Results are reported **once** on `test`, which neither training nor tuning has seen.
2. **No augmentation** at evaluation: resize and normalise only.
3. **Count GT = number of annotated boxes per image.** The CC-based count v6 used is still reported, labelled "legacy", for comparison.
4. Reports per class: IoU and Dice (per-image mean, as in v6, and dataset-level), count MAE, and **signed bias**, which separates under- from over-counting.
5. Works for both architectures (`--arch v6 | v8`), so the same protocol scores old and new models.

**How much headroom the counter has:** feeding the *ground-truth* masks and edges through the v8 counter gives RBC MAE **0.107** on val. Without edges it gives 3.26, and the CC method v6 used gives 6.70. The counting stage is sound when the boundaries are right, so remaining error comes from the network's predictions.

---

## 6. Counting: fixing over-splitting

[`counting.py`](../models/v8_EAU_Net/counting.py) replaces v6's watershed:

1. **Edge subtraction.** Pixels with predicted edge probability ≥ `edge_thresh` are removed from the class mask before the distance transform, so predicted seams split cells.
2. **Per-blob peak threshold.** Markers are pixels above `peak_frac` × *that blob's own* maximum distance. v6 used the image-wide maximum, so one large cluster set the threshold for every cell.
3. **Fragment filtering.** Blobs smaller than `min_area` are discarded.

After training, the epoch-50 model **over-counted** (RBC bias +1.92, WBC +1.10). A parameter search on val showed the cause: the edge map shaves thin slivers off cell borders, and each sliver was counted as a cell. A per-class minimum area removed almost all of the error without any retraining.

| Class | `edge_thresh` | `peak_frac` | `min_area` (px at 256²) | Median cell area |
|---|---|---|---|---|
| RBC | 0.5 | 0.5 | 500 | ~1,900 |
| WBC | 1.01 (edges off) | 0.3 | 1,500 | ~6,400 |
| Platelet | 1.01 (edges off) | 0.1 | 40 | ~120 |

For WBCs and platelets, the tuned optimum ignores the edge map entirely. **The edge branch's value is concentrated in separating touching RBCs**, which is exactly the problem it was designed for.

Checkpoint selection in [`train.py`](../models/v8_EAU_Net/train.py) now uses the **summed count MAE over all classes**. Selecting on RBC MAE alone had picked epoch 3, before platelets were learned (platelet Dice 0.19).

---

## 7. Results

### 7.1 Main result: TXL-PBC test set (126 images, 256×256, 8-fold TTA)

| Model | RBC MAE (bias) | WBC MAE | PLT MAE | RBC Dice | WBC Dice | PLT Dice | mIoU | mDice |
|---|---|---|---|---|---|---|---|---|
| v6 checkpoint (re-evaluated)* | 7.111 (−7.05) | 1.016 | 0.190 | 0.565 | 0.667 | 0.306 | 0.412 | 0.513 |
| v8 epoch 3 (RBC-MAE selection) | 1.159 (−0.27) | 0.079 | 0.325 | 0.931 | 0.922 | 0.185 | 0.624 | 0.680 |
| v8 epoch 50, before fragment filter | 2.492 (+1.92) | 1.151 | 0.079 | 0.950 | 0.933 | 0.743 | 0.823 | 0.875 |
| **v8 epoch 50, final** | **1.119 (+0.10)** | **0.071** | **0.032** | **0.950** | **0.933** | **0.743** | **0.823** | **0.875** |

\*See the caveat in §2.3. Count MAE is per image against annotated boxes (mean per image: RBC 13.48, WBC 1.06, Platelet 0.39). Dice and IoU are measured against pseudo-masks.

For context, the thesis reports RBC MAE 0.9376 and mIoU 82.47%. Those were computed on training data against CC ground truth, so they are not comparable with the table above.

### 7.2 Ablation: input resolution (test set)

At 256×256 the AWARE bottleneck is only 16×16, so the r = 12 and r = 18 branches sample mostly padding. At 512×512 it is 32×32. Both runs use an effective batch size of 4 (512: batch 2 × 2 accumulation steps), with the same learning rate, loss and augmentation.

| Input | Checkpoint | RBC MAE (bias) | WBC MAE | PLT MAE | mIoU | mDice |
|---|---|---|---|---|---|---|
| **256²** | epoch 50 | **1.119 (+0.10)** | 0.071 | **0.032** | **0.823** | **0.875** |
| 512² | epoch 42 (val-best) | 1.214 (−0.41) | **0.048** | 0.071 | 0.815 | 0.864 |
| 512² | epoch 50 | 1.159 (−0.29) | 0.087 | 0.095 | 0.809 | 0.858 |

**Conclusion:** doubling the resolution gives no gain, and on validation the 256 model is also slightly better (summed tuned count MAE 1.06 vs 1.14). Resolution, and with it the receptive field of the AWARE block, is not the bottleneck, so 256² is kept at roughly a quarter of the compute. The tuned RBC `min_area` at 512 (2,600 px, or 650 px at 256-equivalent) is close to the 256 value (500 px), which suggests the fragment filter reflects real cell size rather than something tuned to one resolution.

Caveats: 3×3 edge targets are relatively thinner at 512. The 512 run was paused and resumed at epoch 43 with reset Adam moments, which does not affect the epoch-42 checkpoint.

---

## 8. Engineering

- **Local GPU training.** The system Python had CPU-only PyTorch. A project `.venv` (Python 3.12, PyTorch 2.14 + CUDA 12.6) runs on the RTX 2050 (4 GB). With mixed precision:
  - 256²: batch 4, 1.5 GB peak, ~78 s/epoch including validation.
  - 512²: batch 2, 2.4 GB peak, ~5–7 min/epoch.
- **Gradient accumulation** (`--accum`) keeps the effective batch size constant when memory forces smaller batches.
- **Resumable training** (`--resume`). `last.pth` stores model, optimizer, scheduler and AMP-scaler state plus the best score. Checkpoints are written atomically (temp file + rename). Older weight-only checkpoints resume with a fast-forwarded cosine schedule. *(Not yet committed.)*
- **Training log** (`log.csv`): per-epoch loss components, val mDice and per-class count MAE.
- **Repository cleanup:**
  - `docs/`: thesis report and context pages.
  - `misc/ellipse_peeloff_experiment/`: an earlier counting experiment, including the uncommitted v6 `counting.py` changes, preserved as `counting_peeloff.py`.
  - `misc/sinet_experiment/`: SINet experiment (git-ignored).
  - `checkpoints/`: weights and evaluation JSONs (git-ignored).
  - `models/v6_EAU_Net/counting.py` restored to the predecessor's committed version.

---

## 9. Limitations

1. **No true pixel ground truth.** Dice and IoU are measured against ellipse/GrabCut pseudo-masks, so segmentation scores partly measure agreement with the pseudo-labelling heuristic. Count MAE against boxes is the more reliable metric.
2. **The v6 comparison depends on an unverified checkpoint** (§2.3). The original weights, or retraining v6 under the new protocol, would make the comparison definitive.
3. **Single seed, small test set** (126 images). Differences of about 0.1 count MAE are likely within run-to-run and sampling noise. Bootstrap confidence intervals and multi-seed runs are needed before claiming small gains.
4. **Ellipse bias for RBCs** remains. Non-convex pathological cells (e.g. sickle cells) are still mis-shaped in the training targets.
5. **Counting is still non-differentiable.** Watershed parameters are tuned rather than learned.

---

## 10. Additions for Presentation 1

### 10.1 Original implementation, retrained under the held-out protocol
The v6 code was retrained from scratch as written ([`train_reference.py`](../models/v6_EAU_Net/train_reference.py): v6 model, loss, roll-based edges, augmentation, final epoch kept) and evaluated with 3-fold TTA, its own watershed tuned on val:

| Test set (126 images) | RBC MAE [95% CI] | Bias | WBC MAE | PLT MAE | mIoU |
|---|---|---|---|---|---|
| EAU-Net, original implementation | 3.81 [3.18, 4.41] | −3.78 | 0.127 | 0.063 | 0.824 |
| **EAU-Net v8 (this work)** | **1.12 [0.86, 1.44]** | +0.10 | **0.071** | **0.032** | 0.823 |

Segmentation quality is the same (mIoU 0.82; the thesis reported 82.47%, so that part reproduces). The **3.4× lower RBC count error comes from the corrected edge supervision and counting**, not from better segmentation. This retrained model replaces the unverifiable `v6_EAUNet_weights.pth` row in §2.3.

### 10.2 Confidence intervals and label noise
`evaluate.py` now reports 2,000-sample bootstrap 95% intervals and per-image errors. Main model: RBC 1.119 [0.857, 1.444], WBC 0.071 [0.032, 0.127], Platelet 0.032 [0.008, 0.063].
TXL-PBC has **59 near-duplicate box pairs in 6 images** (same class, IoU > 0.8). One test image carries 14 of them; excluding it, RBC MAE is 1.040. The protocol keeps it, and reports this as a sensitivity check.

### 10.3 Error by source (test split, final model)
| Source | Images | RBCs / image | RBC MAE [95% CI] |
|---|---|---|---|
| BCDD | 14 | 16.4 | 2.93 [1.64, 4.64] |
| BCCD | 18 | 20.9 | 1.28 [0.67, 1.94] |
| PBC | 50 | 12.7 | 0.96 [0.56, 1.50] |
| Raabin-WBC | 44 | 10.4 | 0.66 [0.46, 0.86] |

Error rises with overlap. BCDD has only 2.9 connected RBC regions per image for 16.4 cells.

### 10.4 Feasibility: SAM pseudo-masks (P2)
[`experiments/feasibility/sam_pseudomasks.py`](../experiments/feasibility/sam_pseudomasks.py) prompts MobileSAM with every annotated box on 60 val images and compares outlines to the current pseudo-masks with a label-free edge-alignment score (mean image gradient on the outline ÷ image mean):

| Class (cells) | Edge alignment: current | Edge alignment: SAM | SAM better aligned | IoU SAM vs current |
|---|---|---|---|---|
| RBC (886) | 1.33 | **2.43** | **96.5%** | 0.74 |
| WBC (61) | 6.42 | 4.97 | 14.8% | 0.81 |
| Platelet (15) | 5.78 | 3.92 | 0% | 0.68 |

For RBCs, SAM follows real (often non-round) membranes and keeps touching cells apart. For WBCs, the score favours GrabCut because nuclei have the strongest edges; visually each method sometimes captures only the nucleus or only the cell body. Proposal: SAM for RBCs, GrabCut kept for WBCs and platelets. MobileSAM takes about 1 s per image on the RTX 2050.

### 10.5 Baselines and ablations (test, 126 images, same protocol)
| Model | RBC MAE [95% CI] | Bias | WBC | PLT | mIoU |
|---|---|---|---|---|---|
| U-Net (no AWARE, no gates, no edge loss) | 3.10 [2.57, 3.66] | −2.79 | 0.111 | 0.056 | 0.809 |
| v8 without edge loss | 3.27 [2.69, 3.86] | −2.76 | 0.167 | 0.071 | 0.735 |
| EAU-Net original code (retrained) | 3.81 [3.18, 4.41] | −3.78 | 0.127 | 0.063 | 0.824 |
| YOLOv8s, default conf 0.25 / IoU 0.7 | 3.52 | +3.37 | 0.016 | 0.095 | mAP50 0.986 |
| YOLOv8s, conf and IoU tuned on val | 1.36 | +0.44 | 0.016 | 0.048 | mAP50 0.986 |
| **EAU-Net v8** | **1.12 [0.86, 1.44]** | +0.10 | 0.071 | 0.032 | 0.823 |

- **Edge supervision is the key component.** Without it, the same network counts RBCs about 3× worse.
- **A tuned detector is a strong counting baseline.** EAU-Net vs YOLOv8s: paired-bootstrap difference 0.23 [−0.09, 0.51] (p ≈ 0.08), not significant. EAU-Net's advantage is masks (morphology) plus lower bias.
- **NMS was not the bottleneck on TXL-PBC.** YOLO val RBC MAE stays at 1.19–1.25 for NMS IoU 0.3–0.9. The confidence threshold drives count error: 5.6 at 0.05, 3.5 at the default 0.25, 1.3 at 0.75–0.8 (`checkpoints/yolov8/conf_sweep_test.json`, figure `figures/yolo_conf_sensitivity.png`). The predecessor's "NMS undercounting" claim is not reproduced here.

### 10.6 Leave-one-source-out (feasibility for P3)
Trained without any BCCD-derived image (781 train images). Counting parameters tuned on non-BCCD val, then scored on all 160 BCCD images:

| Model | RBC MAE [95% CI] | Bias | WBC | PLT | mIoU |
|---|---|---|---|---|---|
| BCCD unseen | 3.29 [2.94, 3.64] | −3.14 | 0.069 | 0.719 | 0.615 |
| BCCD seen (main model; trained on 101 of these images) | 1.87 [1.62, 2.13] | −1.43 | 0.044 | 0.113 | 0.816 |

### 10.7 Literature
- [REFERENCE_AUDIT.md](REFERENCE_AUDIT.md): all 40 of the predecessor's references checked. 28 are correct, 8 have wrong metadata, and 4 could not be found, including the two cited as Tier-1 baseline sources.
- [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md): a 62-reference review with DOIs, a taxonomy and gaps G1–G6. References [56]–[62] (colour normalisation, continual learning, on-device models) were added for the supervisor's new objectives.

### 10.8 Objectives (updated after supervisor review, October 2026)
| # | Objective | Status |
|---|---|---|
| 1 | Formulate counting from box-annotated smears with a held-out, count-based protocol | Done |
| 2 | Implement the base method (EAU-Net) with instance-aware edges and edge-guided counting | Done |
| 3 | Compare with segmentation and detection baselines; ablations | Done |
| 4 | Improve counting of overlapping cells: learned instance separation (P1), SAM pseudo-masks (P2) | Presentations 2–3 |
| 5 | **Improve cross-dataset performance via colour normalisation or continual learning** (P3) | Presentations 2–3 |
| 6 | **Develop a mobile application for the proposed framework** (P4) | Presentation 4 |

Objectives 5 and 6 were added by the supervisor. P3 now compares colour normalisation (Reinhard, Macenko/Vahadane) with continual learning (EWC, LwF) on leave-one-source-out splits; it replaces the earlier domain-adversarial plan. P4 needs model compression (half-width variant ≈10.5M parameters, INT8 quantisation) and is measured by count error after compression, latency and memory on a mid-range phone.

### 10.9 Report and slides
- `report/EAUNet_Report/`: mid-term report in the institute LaTeX template (`pkmthesis.cls`), 41 pages, half-page abstract, 45 references.
- `report/EAUNet_Slides/`: 16:9 Beamer deck, 25 slides.
- Both compile with pdfLaTeX (report: `pdflatex`, `bibtex`, `pdflatex` ×2). They are kept fast for Overleaf's free plan: 1600 px JPEG figures, the logo as PDF instead of EPS, and a prebuilt `.bbl`. Clean builds take about 6 s and 3 s locally.
- Upload-ready zips are generated in `report/overleaf/` (git-ignored).

---

## 11. Reproducing the results

```bash
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv/Scripts/python -m pip install -r requirements.txt

# once (~6 min): pseudo-masks + instance maps for train/val/test
.venv/Scripts/python -m models.v8_EAU_Net.pseudo_masks

# train (256², ~65 min on an RTX 2050)
.venv/Scripts/python -m models.v8_EAU_Net.train --epochs 50 --out checkpoints/v8

# 512² ablation
.venv/Scripts/python -m models.v8_EAU_Net.train --epochs 50 --img-size 512 --batch-size 2 --accum 2 --out checkpoints/v8_512

# held-out evaluation (tunes counting on val, reports on test)
.venv/Scripts/python -m models.v8_EAU_Net.evaluate --arch v8 --weights checkpoints/v8/final.pth
.venv/Scripts/python -m models.v8_EAU_Net.evaluate --arch v6 --weights checkpoints/v6_EAUNet_weights.pth --tta 3
```
