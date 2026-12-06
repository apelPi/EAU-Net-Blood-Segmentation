# Phase 2 Results (so far)

Single seed per configuration unless stated (section 1 has 3 seeds). All counting parameters tuned on validation images that exclude the held-out source.

## 1. SAM pseudo-masks for red cells (objective 4, P2)

TXL-PBC test split (126 images), same protocol as Presentation 1:

| Training masks | RBC MAE [95% CI] | RBC bias | WBC MAE | PLT MAE |
|---|---|---|---|---|
| Ellipse RBCs (Presentation 1) | 1.12 [0.86, 1.44] | +0.10 | 0.071 | 0.032 |
| SAM RBCs | 1.12 [0.83, 1.46] | −0.02 | 0.151 | 0.071 |

### Three seeds (seeds 0, 1, 2)

| Training masks | RBC MAE per seed | RBC mean ± sd | WBC mean | PLT mean | RBC IoU* |
|---|---|---|---|---|---|
| Ellipse RBCs | 1.12, 1.00, 0.98 | 1.03 ± 0.08 | 0.087 | 0.082 | 0.91 |
| SAM RBCs | 1.12, 1.12, 1.17 | 1.14 ± 0.03 | 0.188 | 0.061 | 0.93 |

*IoU against each model's own training masks, so not comparable across rows.

- **Red cells:** SAM masks do not improve counting; if anything the ellipse model is about 0.1 better. Paired difference over the three seeds: +0.101 [−0.053, +0.259], so no established difference.
- **White cells: no established difference** (corrected 22 Nov). The SAM mean is higher on all three seeds, but one image (`7f825dd3…`, 1 annotated WBC, 11–12 extra counted by every SAM run) supplies most of the gap. Paired difference +0.101 [+0.005, +0.251] with it, +0.040 [−0.003, +0.091] without it. An earlier version of this file called the effect real and blamed SAM mask borders; neither is supported.
- **Platelets:** no consistent difference.
- SAM changes cell *shape*, which counts do not measure.
- Whether SAM shapes are better needs the hand-traced check set (`docs/ANNOTATION_GUIDE.md`). Dice against pseudo-masks cannot answer it.

## 2. Leave-one-source-out: no normalisation, Reinhard, colour augmentation (objective 5, P3)

Each held-out model never saw its source in training. It is evaluated on all of that source's images (train + val + test). "Seen" is the main model, which trained on that source's training images.

| Source (images, RBCs/img) | Model | RBC MAE [95% CI] | RBC bias | WBC MAE | PLT MAE |
|---|---|---|---|---|---|
| BCCD (160, 19.9) | seen | 1.87 [1.62, 2.13] | −1.43 | 0.044 | 0.113 |
| | unseen | 3.29 [2.94, 3.64] | −3.14 | 0.069 | 0.719 |
| | unseen + Reinhard | 3.52 [3.14, 3.91] | −3.35 | 0.062 | **0.312** |
| | unseen + colour aug | 3.84 [3.43, 4.25] | −3.77 | 0.037 | 0.625 |
| BCDD (100, 16.3) | seen | 3.17 [2.59, 3.74] | +2.35 | 0.830 | 0.020 |
| | unseen | 1.78 [1.47, 2.13] | +1.26 | 0.390 | 0.170 |
| | unseen + Reinhard | 1.77 [1.53, 2.02] | +0.01 | 0.410 | 0.100 |
| | unseen + colour aug | **1.29 [1.08, 1.53]** | +0.59 | 0.270 | **0.080** |
| PBC (500, 12.7) | seen | 0.77 [0.67, 0.89] | +0.12 | 0.078 | 0.052 |
| | unseen | 0.83 [0.72, 0.96] | −0.12 | 0.068 | 0.150 |
| | unseen + Reinhard | 0.98 [0.86, 1.11] | −0.35 | 0.036 | 0.116 |
| | unseen + colour aug | 0.88 [0.78, 1.00] | −0.11 | 0.060 | **0.090** |
| Raabin-WBC (500, 10.3) | seen | 0.66 [0.58, 0.74] | +0.01 | 0.022 | 0.030 |
| | unseen | 2.03 [1.85, 2.23] | +1.77 | 0.072 | 0.082 |
| | unseen + Reinhard | 1.00 [0.92, 1.08] | +0.33 | 0.196 | 0.134 |
| | unseen + colour aug | **0.87 [0.79, 0.96]** | +0.45 | 0.082 | 0.162 |

Colour augmentation = random hue/saturation/value, RGB shift and gamma during training (no change at test time).

**Caveat:** in the table above, "seen" is partly scored on its own training images (~70% of each source), which flatters it. The table below fixes that.

### Same table, test-split images only (fair comparison)

All 16 models and their counting parameters are unchanged. Every model is scored on the same held-out test images of each source (`experiments/loso_test_only.py`). Paired differences are bootstrapped over those images; a negative value means fewer errors.

| Source (test images) | Seen | Unseen | + Reinhard | + Colour aug | Unseen − seen | Reinhard − unseen | Colour aug − unseen |
|---|---|---|---|---|---|---|---|
| BCCD (18) | **2.61** | 4.17 | 4.83 | 4.67 | +1.56 [+0.72, +2.44] | +0.67 [−0.06, +1.44] | +0.50 [−0.17, +1.28] |
| BCDD (14) | 3.57 | 2.07 | 1.43 | **1.00** | −1.50 [−3.29, +0.07] | −0.64 [−1.36, 0.00] | **−1.07 [−1.79, −0.36]** |
| PBC (50) | **0.96** | **0.96** | 1.20 | 1.06 | 0.00 [−0.20, +0.20] | +0.24 [−0.04, +0.52] | +0.10 [−0.12, +0.34] |
| Raabin-WBC (44) | **0.59** | 2.16 | 1.02 | 0.75 | +1.57 [+1.00, +2.16] | **−1.14 [−1.89, −0.50]** | **−1.41 [−2.07, −0.82]** |

- **The conclusions hold.** An unseen source costs a lot on BCCD and Raabin-WBC and nothing on PBC. Colour methods clearly help Raabin-WBC and (colour aug) BCDD, do nothing measurable for PBC, and don't rescue BCCD.
- **BCDD:** the seen model is worse here too, though with 14 images the gap is not significant.
- **Small samples:** 14–18 images for BCCD and BCDD give wide intervals, so these rows are indicative only.

### Reading

- **The cost of an unseen source depends on the source.** It is large for Raabin-WBC (0.66 → 2.03) and BCCD (1.87 → 3.29), and small for PBC (0.77 → 0.83).
- **Reinhard helps where the shift is about colour.** Raabin-WBC red-cell error halves (2.03 → 1.00) and BCCD platelet error more than halves (0.72 → 0.31).
- **It does not help where the problem is crowding.** BCCD red cells stay at about 3.3–3.5 with strong undercounting. Colour is not the issue there; separating dense cells is (P1).
- **It can hurt.** PBC red cells get slightly worse (0.83 → 0.98), and Raabin-WBC white cells get worse (0.07 → 0.20), possibly because normalisation changes the nucleus colour that WBC detection relies on.
- **Colour augmentation is mixed, not uniformly better** (corrected 22 Nov; single seed; paired bootstrap against no normalisation).
  - Red cells: better on Raabin-WBC (−1.16 [−1.35, −0.97]) and BCDD (−0.49 [−0.85, −0.14]), no difference on PBC (+0.05 [−0.02, +0.13]), **worse on BCCD** (+0.55 [+0.27, +0.83]).
  - Platelets: better on BCCD, BCDD and PBC, **worse on Raabin-WBC** (0.082 → 0.162). Reinhard is clearly better than augmentation for BCCD platelets (0.31 vs 0.63).
  - White cells: no clear change on any source.
- **BCCD red cells are not helped by either colour method** and are undercounted. Crowding is the leading hypothesis (BCCD has the most red cells per image), but it has not been tested directly.
- **BCDD is an anomaly to investigate.** The model that *saw* BCDD counts it worse (3.17, over-counting by 2.35) than the model that never saw it (1.78). Possible causes: incomplete BCDD box annotations (cells present but not boxed would look like over-counting), or single-seed noise. To check: visual inspection of BCDD images, plus multi-seed runs.

### BCDD anomaly: diagnosed

> **Updated 7 Dec 2026:** the explanation below was superseded. The over-count lies in clumps of 5+
> overlapping cells, the arcs are visible in the image (translucent cells), the outer-outline label fix
> failed, the lens merge is a partial fix, and learned centres remove it (BCDD 3.17 → 0.57).
> Current version: [BCDD_OVERCOUNT.md](BCDD_OVERCOUNT.md) and the Evaluation 2 report.

Inspecting the BCDD images with the largest over-count (main model, about 8 extra RBCs on 20–22 annotated) rules out missing labels: the boxes cover the cells. The extra counts come from **overlapping red cells cut into too many pieces**: the model draws both cells' full outlines, so a pair of overlapping cells becomes three pieces, the overlap lens being the extra one. 27 of 79 BCDD pairs are cut this way, against 4 of 79 for the held-out model. Both models draw the hidden arc. The tuned minimum piece size (400 vs 500 px) moves the error by 0.5–0.8. At equal settings the main model still splits 4–5× more pairs into three (19–27 vs 4–5), probably because its arcs are more continuous. Details: [BCDD_OVERCOUNT.md](BCDD_OVERCOUNT.md).

Likely mechanism: when two pseudo-mask ellipses overlap, the cell listed later in the label file is painted over the earlier one, so the seam follows an arbitrary one of the two outlines. Across the training set, similar-looking overlaps are labelled with opposite seams. With a 10× weight on edge pixels, the cheapest prediction is to draw both arcs. Measured on BCDD training images: labelled seam 0.60, unlabelled arc 0.59, for both models. The lens between the arcs becomes a third piece whenever it is larger than the counter's minimum area.

This is a limitation of single-label (non-overlapping) instance maps, and it motivates P1. Candidate fixes:
1. Edge targets only on the *visible* outline of each cell, with no seam inside an occluded cell.
2. Merging two pieces when their union is cell-sized and roughly convex.
3. An overlap-aware learned representation in Phase 3.

## Next steps

1. **You:** correct the 40 annotation images (`docs/ANNOTATION_GUIDE.md`), then score shapes. 
2. Multi-seed the leave-one-source-out table (single seed so far).
3. BCDD overlap fix: visible-outline-only edge targets.
4. Phase 3: learned instance separation and continual learning, aimed at BCCD.
