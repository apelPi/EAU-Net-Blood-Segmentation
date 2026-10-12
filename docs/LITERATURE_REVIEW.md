# Literature Review: Automated Blood Cell Segmentation and Counting

Every reference below was checked against Crossref (DOI), arXiv or the publisher's site on 2026-10-04.
Numbers in brackets refer to the reference list at the end. Summaries describe what each paper does; they do not reproduce its results.

---

## 1. Problem context

A Complete Blood Count (CBC) reports the numbers of red blood cells (RBCs), white blood cells (WBCs) and platelets. Image-based analysis of peripheral blood smears is attractive for low-resource and point-of-care settings, but **counting is hard where RBCs touch or overlap.** At these densities, a method that localises cells well can still miscount them.

## 2. Taxonomy of approaches

### 2.1 Classical image processing
Thresholding (Otsu [1]), colour-space analysis, mathematical morphology and watershed segmentation (Vincent & Soille [2]) were the first automated counters. Examples include blob detection [3], fuzzy segmentation [4], masking plus watershed for RBCs [5], morphology-based RBC counting and characterisation [6], combined WBC/RBC/platelet counting [7], and fetal/maternal RBC counting [8].
**Limitations:** hand-tuned thresholds are fragile under stain and illumination changes, and touching cells need ad-hoc splitting rules.

### 2.2 Object detection
Detectors predict one box per cell and count the boxes:
- Faster R-CNN [9] and YOLO [10] are the general frameworks. Blood-cell variants include YOLO on BCCD [11], RetinaNet [12], improved YOLOv5 [13, 14], SDE-YOLO (YOLOv5s with a Swin Transformer) [15], improved YOLOv8 [16] and YOLOv11 [17].
- The **TXL-PBC** dataset [18] (1,260 images, 18,143 boxes, curated from BCCD, BCDD, PBC and Raabin-WBC) reports detector baselines including YOLOv5s/v8s/v11s, SSD, Faster R-CNN and RetinaNet.

**Limitation:** detectors remove duplicate boxes with non-maximum suppression (NMS), which cannot tell a duplicate detection from a genuinely overlapping neighbour. This failure mode is well documented for crowded scenes; Soft-NMS [19] and Repulsion Loss [20] were proposed for exactly this case. Papers in this field mostly report **mAP**, which says little about the **count error** of each image.

### 2.3 Semantic segmentation
- FCN [21] and **U-Net** [22] established pixel-wise segmentation. U-Net remains the biomedical standard, and nnU-Net [23] automates its configuration.
- Building blocks used in this work: atrous convolution / ASPP from DeepLab [24], channel attention from Squeeze-and-Excitation [25], and attention gates from Attention U-Net [26].
- Blood-cell applications: semantic segmentation of blood cell images [27], U-Net for segmentation and classification [28], SE-UNet for WBCs [29], DeepLabv3+ for WBCs [30], multiclass segmentation targeting close boundaries and overlap [31], a comparative study of segmentation models [32], and a deep-learning counting framework [33]. U-Net++ has been combined with YOLOv5 for counting [34].

**Limitation:** area-based losses (cross-entropy, Dice) give little weight to the thin boundary between touching cells, so adjacent cells merge into one connected region and are counted once.

### 2.4 Boundary-aware and instance segmentation
- **DCAN** [35] added a contour branch to separate touching glands. **HoVer-Net** [36] regresses horizontal and vertical distance maps to split touching nuclei. These are the direct precedents for an **edge-aware branch**.
- **StarDist** [37] predicts star-convex polygons per pixel. **Cellpose** [38] predicts gradient flows that are followed to cell centres. Mask R-CNN [39] predicts per-box masks and has been used for blood cell counting [40].
- A recent nnU-Net plus watershed pipeline separates overlapping, sickling RBCs in microfluidic assays [41]. Classical image processing has also been combined with deep learning to segment overlapping RBCs [42].
- Edge/boundary modelling for leukaemia-cell segmentation [43] and attention-enhanced Mask R-CNN for blood cells [44] are recent conference work.

**Limitation:** these methods need **pixel-level instance labels**, which large blood-smear datasets such as TXL-PBC do not provide (boxes only).

### 2.5 Learning from boxes, and foundation models
- GrabCut [45] turns a box into a foreground mask. **BoxInst** [46] learns instance masks from box annotations alone.
- **SAM** [47] segments from box prompts; MedSAM [48] adapts it to medical images, and MobileSAM [49] is a lightweight version. In cell imaging, **BoxCell** [50] uses SAM with box prompts to create pseudo-masks for training, and BC-SAM [51] adapts SAM (LoRA) for blood cell classification across domains. A boundary-aware SAM adaptation for medical images was presented at BIBM 2024 [52].

**Limitation:** heuristic pseudo-masks (e.g. ellipses) impose a fixed shape, while foundation-model pseudo-masks are rarely evaluated for blood-cell counting.

### 2.6 Counting without instances
Density-map regression (e.g. CSRNet [53]) estimates counts without delineating cells. It handles crowding but gives no per-cell morphology, which is needed to tell cell types apart and to flag abnormal cells.

### 2.7 Robustness across datasets
Stain, scanner and preparation differences cause domain shift. Most blood-cell papers evaluate on a single dataset. Three families of remedies apply:
- **Colour (stain) normalisation** maps every image to a reference appearance, by matching colour statistics in Lab space (Reinhard [56]) or by estimating stain vectors (Macenko [57]; structure-preserving, Vahadane [58]).
- **Domain-adversarial training** (DANN [54]) learns features that do not reveal the domain.
- **Continual learning** adapts a model to data from a new site while limiting catastrophic forgetting of earlier data, e.g. elastic weight consolidation [59] or learning without forgetting [60].

### 2.8 On-device deployment
Mobile-efficient architectures such as MobileNetV2 [62] and integer quantisation [61] let convolutional networks run on phones, which is what makes image-based counting practical at the point of care. Blood-cell methods are almost always evaluated on workstation GPUs.

---

## 3. Research gaps

| # | Gap | Evidence |
|---|---|---|
| G1 | **Detector counts are rarely evaluated:** papers report mAP, but counts depend on an untuned confidence threshold, and NMS can drop overlapping cells | §2.2, [19, 20] |
| G2 | **Semantic segmentation merges touching cells:** area losses ignore inter-cell boundaries | §2.3; boundary-aware precedents [35, 36] come from histopathology, not blood smears |
| G3 | **No pixel labels at scale:** instance methods [36–39] need masks, while blood datasets offer boxes [18] | §2.4, §2.5 |
| G4 | **Weak evaluation practice:** count error is rarely reported against the annotated cell count on a held-out split | §2.2, §2.3 |
| G5 | **Single-dataset evaluation:** robustness to stain shift is rarely tested | §2.7 |
| G6 | **No point-of-care deployment:** methods run on workstation GPUs, not on the low-cost devices that motivate image-based counting | §2.8 |

## 4. Positioning of this work

EAU-Net (J. Lokesh, M.Tech thesis, ABV-IIITM Gwalior, 2026, unpublished) combines:
- the **attention U-Net** family [22, 25, 26] with an **atrous multi-scale bottleneck** [24];
- a **DCAN-style edge branch** [35] for G2;
- **box-derived pseudo-masks** (ellipse fitting for RBCs, GrabCut [45] for WBCs and platelets) for G3;
- **watershed** post-processing [2] for instance counting, addressing G1.

The present work adds a held-out, count-based evaluation protocol (G4), instance-aware edge supervision, and a corrected counting stage. It proposes learned instance separation [37, 38] and box-prompted SAM pseudo-masks [47, 50] (G2, G3), cross-dataset performance through colour normalisation [56–58] or continual learning [59, 60] (G5), and a mobile application with a compressed model [61, 62] (G6) as next steps.

---

## References

[1] N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Trans. Syst., Man, Cybern.*, vol. 9, no. 1, pp. 62–66, 1979. doi:10.1109/TSMC.1979.4310076
[2] L. Vincent and P. Soille, "Watersheds in digital spaces: an efficient algorithm based on immersion simulations," *IEEE TPAMI*, vol. 13, no. 6, pp. 583–598, 1991. doi:10.1109/34.87344
[3] S. Sathya et al., "Performance evaluation of blob detection techniques using image processing," *ICSES*, 2024. doi:10.1109/ICSES63445.2024.10763362
[4] V. H. Desai and N. Velani, "An automated blood cell segmentation using fuzzy based system," *ICCCNT*, 2017. doi:10.1109/ICCCNT.2017.8203971
[5] J. M. Sharif et al., "Red blood cell segmentation using masking and watershed algorithm: A preliminary study," *ICoBE*, 2012. doi:10.1109/ICoBE.2012.6179016
[6] Maji et al., "An automated method for counting and characterizing red blood cells using mathematical morphology," *ICAPR*, 2015. doi:10.1109/ICAPR.2015.7050674
[7] Cruz et al., "Determination of blood components (WBCs, RBCs, and platelets) count in microscopic images using image processing and analysis," *HNICEM*, 2017. doi:10.1109/HNICEM.2017.8269515
[8] J. Ge et al., "A system for counting fetal and maternal red blood cells," *IEEE TBME*, vol. 61, no. 12, pp. 2823–2829, 2014. doi:10.1109/TBME.2014.2327198
[9] S. Ren, K. He, R. Girshick, and J. Sun, "Faster R-CNN: Towards real-time object detection with region proposal networks," *IEEE TPAMI*, vol. 39, no. 6, 2017. doi:10.1109/TPAMI.2016.2577031
[10] J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, "You only look once: Unified, real-time object detection," *CVPR*, 2016. doi:10.1109/CVPR.2016.91
[11] M. M. Alam and M. T. Islam, "Machine learning approach of automatic identification and counting of blood cells," *Healthcare Technology Letters*, 2019. doi:10.1049/htl.2018.5098
[12] G. Drałus, D. Mazur, and A. Czmil, "Automatic detection and counting of blood cells in smear images using RetinaNet," *Entropy*, vol. 23, no. 11, 2021. doi:10.3390/e23111522
[13] Y. Guo and M. Zhang, "Blood cell detection method based on improved YOLOv5," *IEEE Access*, vol. 11, 2023. doi:10.1109/ACCESS.2023.3290905
[14] J. Zhao, Y. Cheng, and X. Ma, "A real time intelligent detection and counting method of cells based on YOLOv5," *EEBDA*, 2022. doi:10.1109/EEBDA53927.2022.9744842
[15] Y. Wu et al., "SDE-YOLO: A novel method for blood cell detection," *Biomimetics*, vol. 8, no. 5, 2023. doi:10.3390/biomimetics8050404
[16] J. Wei et al., "Complete blood cell detection based on improved YOLOv8," *ICSESS*, 2024. doi:10.1109/ICSESS62520.2024.10719382
[17] M. Abou Ali et al., "YOLOv11-based object detection for peripheral blood cell classification toward scalable and clinically granular smear analysis," *ICABME*, 2025. doi:10.1109/ICABME66883.2025.11211755
[18] L. Gan, X. Li, and X. Wang, "A curated and re-annotated peripheral blood cell dataset integrating four public resources (TXL-PBC)," arXiv:2407.13214, 2024.
[19] N. Bodla, B. Singh, R. Chellappa, and L. S. Davis, "Soft-NMS — Improving object detection with one line of code," *ICCV*, 2017. doi:10.1109/ICCV.2017.593
[20] X. Wang et al., "Repulsion loss: Detecting pedestrians in a crowd," *CVPR*, 2018. doi:10.1109/CVPR.2018.00811
[21] J. Long, E. Shelhamer, and T. Darrell, "Fully convolutional networks for semantic segmentation," *CVPR*, 2015. doi:10.1109/CVPR.2015.7298965
[22] O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," *MICCAI*, LNCS 9351, 2015. doi:10.1007/978-3-319-24574-4_28
[23] F. Isensee et al., "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation," *Nature Methods*, vol. 18, 2021. doi:10.1038/s41592-020-01008-z
[24] L.-C. Chen et al., "DeepLab: Semantic image segmentation with deep convolutional nets, atrous convolution, and fully connected CRFs," *IEEE TPAMI*, vol. 40, no. 4, 2018. doi:10.1109/TPAMI.2017.2699184
[25] J. Hu, L. Shen, and G. Sun, "Squeeze-and-excitation networks," *CVPR*, 2018. doi:10.1109/CVPR.2018.00745
[26] O. Oktay et al., "Attention U-Net: Learning where to look for the pancreas," *MIDL*, 2018. arXiv:1804.03999
[27] T. Tran et al., "Blood cell images segmentation using deep learning semantic segmentation," *ICECOME*, 2018. doi:10.1109/ICECOME.2018.8644754
[28] K. B. Kirtak et al., "Leveraging U-Net for efficient blood cell segmentation and classification," *CICT*, 2024. doi:10.1109/CICT64037.2024.10899443
[29] A. Abhishek et al., "Enhancing white blood cell segmentation with SE-UNet: A channel-wise attention approach," *NCC*, 2025. doi:10.1109/NCC63735.2025.10982815
[30] V. C. Joshi and M. A. Mehta, "White blood cell segmentation using DeepLabv3+ for improved hematological disease detection," *TENSYMP*, 2023. doi:10.1109/TENSYMP55890.2023.10223628
[31] I. Benaissa, A. Zitouni, and S. Sbaa, "Using multiclass semantic segmentation for close boundaries and overlapping blood cells," *ISPA*, 2024. doi:10.1109/ISPA59904.2024.10536744
[32] I. N. Margret and K. Rajakumar, "Comparative analysis of deep learning-based models for blood cell image segmentation," *ICCSP*, 2025. doi:10.1109/ICCSP64183.2025.11089274
[33] A. Bera et al., "Deep learning aided automated blood cell counting framework using microscopic blood smear images," *ASPCON*, 2025. doi:10.1109/ASPCON66877.2025.11389526
[34] H. Bai et al., "Blood cell counting based on U-Net++ and YOLOv5," *Optoelectronics Letters*, 2023. doi:10.1007/s11801-023-2165-3
[35] H. Chen, X. Qi, L. Yu, and P.-A. Heng, "DCAN: Deep contour-aware networks for accurate gland segmentation," *CVPR*, 2016. doi:10.1109/CVPR.2016.273
[36] S. Graham et al., "HoVer-Net: Simultaneous segmentation and classification of nuclei in multi-tissue histology images," *Medical Image Analysis*, vol. 58, 2019. doi:10.1016/j.media.2019.101563
[37] U. Schmidt, M. Weigert, C. Broaddus, and G. Myers, "Cell detection with star-convex polygons," *MICCAI*, LNCS 11071, 2018. doi:10.1007/978-3-030-00934-2_30
[38] C. Stringer, T. Wang, M. Michaelos, and M. Pachitariu, "Cellpose: a generalist algorithm for cellular segmentation," *Nature Methods*, vol. 18, 2021. doi:10.1038/s41592-020-01018-x
[39] K. He, G. Gkioxari, P. Dollár, and R. Girshick, "Mask R-CNN," *ICCV*, 2017. doi:10.1109/ICCV.2017.322
[40] N. Dhieb, H. Ghazzai, H. Besbes, and Y. Massoud, "An automated blood cells counting and classification framework using Mask R-CNN deep learning model," *ICM*, 2019. doi:10.1109/ICM48031.2019.9021862
[41] N. Kadivar et al., "An AI-enabled tool for quantifying overlapping red blood cell sickling dynamics in microfluidic assays," arXiv:2601.17703, 2026.
[42] N. Brünggel, P. Vallotton, and P. Conway, "Segmenting overlapping red blood cells with classical image processing and deep learning," *Workshop on Scarce Data in AI for Healthcare*, 2022. doi:10.5220/0011537000003523
[43] Karthiga et al., "Dynamic edge-modulated dual-branch network for leukemia cell segmentation," *ICIMIA*, 2025. doi:10.1109/ICIMIA67127.2025.11200635
[44] V. Sandhiya and A. Anitha, "Attention-enhanced Mask R-CNN for accurate blood cell segmentation and classification," *AICAPS*, 2026. doi:10.1109/AICAPS68631.2026.11453114
[45] C. Rother, V. Kolmogorov, and A. Blake, "GrabCut: Interactive foreground extraction using iterated graph cuts," *ACM TOG*, vol. 23, no. 3, 2004. doi:10.1145/1015706.1015720
[46] Z. Tian, C. Shen, X. Wang, and H. Chen, "BoxInst: High-performance instance segmentation with box annotations," *CVPR*, 2021. doi:10.1109/CVPR46437.2021.00540
[47] A. Kirillov et al., "Segment anything," *ICCV*, 2023. doi:10.1109/ICCV51070.2023.00371
[48] J. Ma et al., "Segment anything in medical images," *Nature Communications*, vol. 15, 2024. doi:10.1038/s41467-024-44824-z
[49] C. Zhang et al., "Faster segment anything: Towards lightweight SAM for mobile applications," arXiv:2306.14289, 2023.
[50] A. K. Tyagi et al., "BoxCell: Leveraging SAM for cell segmentation with box supervision," *Scientific Reports*, 2025. doi:10.1038/s41598-025-26789-1
[51] Y. Li et al., "Towards cross-domain single blood cell image classification via large-scale LoRA-based segment anything model," arXiv:2408.06716, 2024.
[52] Y. Chen, X. Xiong, H. Fang, and Y. Xu, "BA-SAM: Boundary-aware adaptation of segment anything model for medical image segmentation," *BIBM*, 2024. doi:10.1109/BIBM62325.2024.10822711
[53] Y. Li, X. Zhang, and D. Chen, "CSRNet: Dilated convolutional neural networks for understanding the highly congested scenes," *CVPR*, 2018. doi:10.1109/CVPR.2018.00120
[54] Y. Ganin et al., "Domain-adversarial training of neural networks," *JMLR*, vol. 17, no. 59, pp. 1–35, 2016.
[55] BCCD Dataset, https://github.com/Shenggan/BCCD_Dataset (364 annotated blood smear images, MIT licence).
[56] E. Reinhard, M. Adhikhmin, B. Gooch, and P. Shirley, "Color transfer between images," *IEEE Computer Graphics and Applications*, vol. 21, no. 4, pp. 34–41, 2001. doi:10.1109/38.946629
[57] M. Macenko et al., "A method for normalizing histology slides for quantitative analysis," *ISBI*, pp. 1107–1110, 2009. doi:10.1109/ISBI.2009.5193250
[58] A. Vahadane et al., "Structure-preserving color normalization and sparse stain separation for histological images," *IEEE TMI*, vol. 35, no. 8, pp. 1962–1971, 2016. doi:10.1109/TMI.2016.2529665
[59] J. Kirkpatrick et al., "Overcoming catastrophic forgetting in neural networks," *PNAS*, vol. 114, no. 13, pp. 3521–3526, 2017. doi:10.1073/pnas.1611835114
[60] Z. Li and D. Hoiem, "Learning without forgetting," *IEEE TPAMI*, vol. 40, no. 12, pp. 2935–2947, 2018. doi:10.1109/TPAMI.2017.2773081
[61] B. Jacob et al., "Quantization and training of neural networks for efficient integer-arithmetic-only inference," *CVPR*, pp. 2704–2713, 2018. doi:10.1109/CVPR.2018.00286
[62] M. Sandler et al., "MobileNetV2: Inverted residuals and linear bottlenecks," *CVPR*, pp. 4510–4520, 2018. doi:10.1109/CVPR.2018.00474
