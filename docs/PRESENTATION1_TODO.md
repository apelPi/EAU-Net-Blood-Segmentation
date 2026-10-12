# Presentation 1: To-Do

Goal: establish the problem, implement the base method under a sound evaluation protocol, propose next steps, and show they are feasible.

## A. Experiments (GPU)
- [x] A1. Reproduce the base method: original EAU-Net (v6) code retrained and evaluated under the held-out protocol. RBC MAE 3.81 [3.18, 4.41], mIoU 0.824
- [x] A2. Standard U-Net baseline: RBC MAE 3.10 [2.57, 3.66]
- [x] A3. v8 without edge supervision: RBC MAE 3.27 (vs 1.12 with edges)
- [x] A4. YOLOv8s: tuned RBC MAE 1.36 (default 3.52), mAP50 0.986; gap to EAU-Net not significant
- [x] A5. Bootstrap 95% CIs for every reported metric (built into `evaluate.py`)

## B. Feasibility of the proposed approaches
- [x] B1. Learned instance separation: oracle-boundary bound (RBC MAE 0.107 on val)
- [x] B2. Better pseudo-masks: box-prompted MobileSAM vs ellipse (SAM better edge-aligned for 96.5% of 886 RBCs)
- [x] B3. Leave-BCCD-out: RBC MAE 3.29 unseen vs 1.87 seen; platelets 0.72 vs 0.11. BCCD itself is not usable as an external set: TXL-PBC contains 160 of its 364 images.

## C. Literature review
- [x] C1. Verified every reference from the predecessor's report: [REFERENCE_AUDIT.md](REFERENCE_AUDIT.md)
- [x] C2. Verified review with 55 references and DOIs: [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md)
- [x] C3. Taxonomy and gap analysis (G1–G6; G6 = point-of-care deployment)

## D. Figures
- [x] D1. Pipeline diagram (built into the deck)
- [x] D2. Qualitative overlays: `figures/qualitative_v8.png`
- [x] D3. Detector confidence-threshold sensitivity: `figures/yolo_conf_sensitivity.png` (replaces the planned undercount example, which the data did not support)
- [x] D4. Before/after fragment filter: `figures/fragment_filter.png`
- [x] D5. Training curves: `figures/training_curves.png`

## E. Deliverables
- [x] E1. Slide deck: web deck (20 slides) and LaTeX Beamer deck, `report/EAUNet_Slides/` (25 slides)
- [x] E1b. LaTeX mid-term report in the institute template, `report/EAUNet_Report/` (41 pages, half-page abstract)
- [x] E1c. Overleaf-ready builds (fast compile on the free plan)
- [x] E1d. Objectives updated per supervisor: cross-dataset performance (colour normalisation or continual learning) and a mobile application
- [x] E2. Speaker notes (in each slide)
- [x] E3. Q&A sheet: [PRESENTATION1_QA.md](PRESENTATION1_QA.md)
- [x] E4. Commit code, results and docs

## Extra findings along the way
- TXL-PBC label noise: 59 near-duplicate box pairs in 6 images, one in test (excluding it: RBC MAE 1.04)
- Error rises with crowding: BCDD source RBC MAE 2.93 vs 0.66 on Raabin-WBC
- NMS overlap threshold barely affects YOLO counts on TXL-PBC; the confidence threshold does (default over-counts by 3.4 RBCs per image)
