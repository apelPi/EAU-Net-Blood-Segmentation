# Presentation 1: Likely Questions and Answers

Short answers to say aloud, with the supporting detail underneath.

---

### Problem and metrics

**Q1. Why MAE on counts instead of mAP?**
The clinical output is a count, not a box. Our YOLOv8s baseline shows why mAP is not enough: it scores mAP50 0.986, yet at its default confidence threshold it over-counts by 3.4 RBCs per image. Only with the threshold tuned on val does its error fall to 1.36.

**Q2. What exactly is the ground truth for counting?**
The number of annotated boxes per image. Counting regions in a pixel mask would undercount: on the test split there are 6.2 regions per image against 13.5 annotated RBCs.

**Q3. How do you measure segmentation without pixel labels?**
Dice and IoU are against pseudo-masks, so they partly measure agreement with the pseudo-labelling recipe. That is why count MAE is the primary metric. For mask quality itself, P2 uses a label-free edge-alignment measure and plans a small hand-annotated check set.

### Method

**Q4. What is new compared with a U-Net?**
Three things that work together: an edge branch supervised on cell borders (including the seam between touching cells), a multi-scale atrous bottleneck with channel attention, and attention gates on skip connections. Counting uses a watershed that cuts along the predicted edges. The baselines, including a plain U-Net, quantify each part.

**Q5. Isn't the edge branch just DCAN?**
The idea of a contour branch comes from DCAN (gland segmentation, CVPR 2016), and we cite it. What differs here: the edge targets come from box-derived instance maps (no pixel labels needed), and the edges feed a counting step on blood smears. The ablation shows the edges matter for RBCs only.

**Q6. How were the counting thresholds chosen? Isn't that tuning on test?**
No. Edge cutoff, peak fraction and minimum fragment size are searched per class on the validation split only. Test is evaluated once with those settings. Checkpoint selection also uses val only.

**Q7. Why did a minimum-area filter help so much?**
The edge map is sharp enough to shave thin slivers off cell borders, and each sliver was counted as a cell (over-counting, bias +1.9). Ignoring pieces below about a quarter of a median RBC area removed them. The tuned value scales correctly with resolution (500 px at 256², about 650 px-equivalent at 512²).

**Q8. Why 256×256? Wouldn't higher resolution help?**
We tested 512×512. It did not improve counting (RBC MAE 1.21 vs 1.12) or mIoU (0.815 vs 0.823), so 256 is kept at a quarter of the compute.

### Results

**Q9a. Does EAU-Net beat a detector?**
Not significantly on counting alone. Tuned YOLOv8s gets 1.36 against 1.12; the paired bootstrap difference is 0.23 [−0.09, 0.51], p ≈ 0.08. The claims are: (1) equal or better counts, with less bias (+0.10 vs +0.44); (2) EAU-Net also gives each cell's mask, which morphology needs and a detector cannot provide; (3) 3.4× lower error than segmentation without proper edge supervision.

**Q9b. Doesn't NMS make detectors undercount?**
Not on TXL-PBC. The NMS IoU threshold barely changed YOLO's val RBC error (1.19–1.25 over 0.3–0.9). The confidence threshold is what matters. Say this openly; it is a finding.

**Q9. Is 1.12 RBCs per image good?**
It is about 8% of the 13.5 RBCs per image, with a 95% interval of 0.86–1.44 and almost no bias (+0.10). WBC and platelet counts are nearly exact (0.07 and 0.03). The baselines on the same protocol give the comparison. Error is highest on the most crowded source (BCDD, 2.9), which is exactly where P1 aims.

**Q10. How does this compare with the predecessor's reported numbers?**
They were obtained under a different protocol, so they are not directly comparable. Under the held-out protocol here, the original implementation was retrained and evaluated, and that row is on the results slide.
*(If pressed: the original evaluation used the training split and counted pseudo-mask regions as ground truth. State this factually; do not volunteer it.)*

**Q11. How reliable is the test set?**
126 images; intervals are bootstrapped over images. One test image has duplicated annotations (14 duplicate boxes). Excluding it gives RBC MAE 1.04. The protocol keeps it in, for transparency.

**Q12. Are the per-source numbers meaningful?**
Indicative only: 14–50 test images per source. The trend (error rises with crowding) is consistent with the problem statement.

### Proposals

**Q13. Why SAM for RBCs but not WBCs?**
On 886 RBCs, SAM outlines sit on stronger image edges for 96.5% of cells, and ellipses ignore real shapes. For WBCs it is mixed: GrabCut sometimes keeps only the nucleus, SAM sometimes only the cell body.

**Q14. What does the 0.11 "upper bound" mean?**
Feeding label-derived masks and borders into the same counter gives RBC MAE 0.11 on val. The counting machinery works when borders are right, so better instance prediction (P1) is where the remaining gain is.

**Q15. Why leave-one-source-out instead of an external dataset?**
BCCD, the obvious external set, is partly inside TXL-PBC (160 of 364 images), and its other images were excluded for quality problems. Leaving one source out of training gives a real acquisition shift with consistent labels. Result: on the 160 BCCD images, RBC MAE 3.29 [2.94, 3.64] unseen vs 1.87 [1.62, 2.13] seen; platelets 0.72 vs 0.11. Caveat: the "seen" model trained on 101 of those 160 images.

**Q16. Why not just use a tuned detector?**
For counts alone it is a strong, cheap option, and we report it as such. The project's direction needs cell shapes (non-round, sickle and other abnormal RBCs), which boxes cannot give. Soft-NMS is not needed here, since NMS was not the bottleneck on this dataset.

**Q16b. Which component matters most?**
Edge supervision. The same network trained without the edge loss counts RBCs at 3.27 against 1.12; a plain U-Net gets 3.10.

### New objectives (cross-dataset, mobile)

**Q19. Colour normalisation or continual learning: which will you use?**
Both will be compared on the same leave-one-source-out splits. Colour normalisation (Reinhard, Macenko) is cheap and needs no retraining when a new laboratory is added, but it only fixes colour. Continual learning (EWC, LwF) can also adapt to shape and focus differences, but needs a few labelled images from each new site and must not forget earlier sites. The starting gap to close: RBC error 3.29 on an unseen source against 1.87 when seen.

**Q20. Is a mobile application realistic for a 42M-parameter model?**
Yes, with compression. The half-width network has about 10.5M parameters, INT8 quantisation cuts memory by about 4×, and the counting stage is simple image processing that runs on a phone. The questions to answer are how much count error increases after compression, and the latency on a mid-range phone. Phone-camera images are also a new domain, which links objective 6 to objective 5.

### Data and integrity

**Q17. Are all references verified?**
Yes. Every reference was checked against Crossref, arXiv or the publisher (docs/LITERATURE_REVIEW.md lists DOIs).

**Q18. Is the code reproducible?**
Yes: one command each for pseudo-masks, training and evaluation, fixed seeds, and resumable checkpoints (README and docs/ADVANCEMENTS.md).
