# Phase 2 Results (so far)

Single seed per configuration. All counting parameters tuned on validation images that exclude the held-out source.

## 1. SAM pseudo-masks for red cells (objective 4, P2)

TXL-PBC test split (126 images), same protocol as Presentation 1:

| Training masks | RBC MAE [95% CI] | RBC bias | WBC MAE | PLT MAE |
|---|---|---|---|---|
| Ellipse RBCs (Presentation 1) | 1.12 [0.86, 1.44] | +0.10 | 0.071 | 0.032 |
| SAM RBCs | 1.12 [0.83, 1.46] | −0.02 | 0.151 | 0.071 |

- Red-cell counting is unchanged and slightly less biased. SAM changes cell *shape*, which counts do not measure.
- WBC and platelet masks are identical in both runs (GrabCut), so their differences are run-to-run noise. Multi-seed runs will confirm this.
- Whether SAM shapes are better needs the hand-traced check set (`docs/ANNOTATION_GUIDE.md`). Dice against pseudo-masks cannot answer it.

## 2. Leave-one-source-out, with and without Reinhard colour normalisation (objective 5, P3)

Each held-out model never saw its source in training. It is evaluated on all of that source's images (train + val + test). "Seen" is the main model, which trained on that source's training images.

| Source (images, RBCs/img) | Model | RBC MAE [95% CI] | RBC bias | WBC MAE | PLT MAE |
|---|---|---|---|---|---|
| BCCD (160, 19.9) | seen | 1.87 [1.62, 2.13] | −1.43 | 0.044 | 0.113 |
| | unseen | 3.29 [2.94, 3.64] | −3.14 | 0.069 | 0.719 |
| | unseen + Reinhard | 3.52 [3.14, 3.91] | −3.35 | 0.062 | **0.312** |
| BCDD (100, 16.3) | seen | 3.17 [2.59, 3.74] | +2.35 | 0.830 | 0.020 |
| | unseen | 1.78 [1.47, 2.13] | +1.26 | 0.390 | 0.170 |
| | unseen + Reinhard | 1.77 [1.53, 2.02] | +0.01 | 0.410 | 0.100 |
| PBC (500, 12.7) | seen | 0.77 [0.67, 0.89] | +0.12 | 0.078 | 0.052 |
| | unseen | 0.83 [0.72, 0.96] | −0.12 | 0.068 | 0.150 |
| | unseen + Reinhard | 0.98 [0.86, 1.11] | −0.35 | 0.036 | 0.116 |
| Raabin-WBC (500, 10.3) | seen | 0.66 [0.58, 0.74] | +0.01 | 0.022 | 0.030 |
| | unseen | 2.03 [1.85, 2.23] | +1.77 | 0.072 | 0.082 |
| | unseen + Reinhard | **1.00 [0.92, 1.08]** | +0.33 | 0.196 | 0.134 |

### Reading

- **The cost of an unseen source depends on the source.** It is large for Raabin-WBC (0.66 → 2.03) and BCCD (1.87 → 3.29), and small for PBC (0.77 → 0.83).
- **Reinhard helps where the shift is about colour.** Raabin-WBC red-cell error halves (2.03 → 1.00) and BCCD platelet error more than halves (0.72 → 0.31).
- **It does not help where the problem is crowding.** BCCD red cells stay at about 3.3–3.5 with strong undercounting. Colour is not the issue there; separating dense cells is (P1).
- **It can hurt.** PBC red cells get slightly worse (0.83 → 0.98), and Raabin-WBC white cells get worse (0.07 → 0.20), possibly because normalisation changes the nucleus colour that WBC detection relies on.
- **BCDD is an anomaly to investigate.** The model that *saw* BCDD counts it worse (3.17, over-counting by 2.35) than the model that never saw it (1.78). Possible causes: incomplete BCDD box annotations (cells present but not boxed would look like over-counting), or single-seed noise. To check: visual inspection of BCDD images, plus multi-seed runs.

## Next steps

1. **You:** correct the 40 annotation images (`docs/ANNOTATION_GUIDE.md`), then score shapes.
2. Multi-seed (3 seeds) for the SAM comparison and the four-source table, to separate real effects from noise.
3. Investigate the BCDD anomaly (annotation completeness).
4. Try a second normalisation route: stain augmentation during training, or Macenko. Then compare with continual learning (Phase 3).
