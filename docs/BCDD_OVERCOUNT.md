# Why Red Cells Are Over-Counted in BCDD (and what fixes it)

*Rewritten 27 Nov 2026. An earlier version blamed contradictory seams in the training labels and
focused on pairs of overlapping cells. Both turned out to be minor; see section 5.*

## Short answer

1. **Most BCDD red cells sit in large clumps of overlapping cells.** 65% of BCDD's red cells are in
   groups of 5 or more overlapping cells, against 4–8% in the other three sources. Nearly all of the
   over-count is in those clumps.
2. **BCDD cells look see-through.** Where two red cells overlap, both outlines are visible in the
   image, and the model draws both. Each overlap is then cut into a crescent plus a lens-shaped piece.
3. **BCDD's lenses are big enough to be counted.** A third of BCDD's overlap lenses are larger than the
   counter's minimum piece size (500 px), so a lens is counted as an extra cell.
4. **Changing the training labels doesn't fix it,** because the arcs are really in the image (section 4).
5. **Merging lens-shaped pieces in the counter does help**, on every source (section 3), but about one
   extra cell per BCDD image remains. The planned Phase 3 fix is to learn cell centres directly from
   the boxes.

How training and counting work in general: [PIPELINE.md](PIPELINE.md).

## 1. Where the extra cells are

All 100 BCDD images, main model (`checkpoints/v8/final.pth`), normal counting settings. Annotated
boxes that overlap are grouped together; the table compares the cells in each group with the pieces
the model counts there.

| Group of overlapping cells | Groups | Cells | Pieces counted | Net |
|---|---|---|---|---|
| single cell | 166 | 166 | 162 | −4 |
| 2 cells | 79 | 158 | 157 | −1 |
| 3–4 cells | 73 | 251 | 245 | −6 |
| **5 or more cells** | **105** | **1059** | **1167** | **+108** |

24 further pieces lie outside every box. In total the model counts 121 cells too many over 100 images.

The same breakdown for the other sources (all images of each source):

| Source | Red cells | Share in clumps of 5+ | Net count in those clumps |
|---|---|---|---|
| **BCDD** | 1634 | **65%** | **+108** |
| BCCD | 3179 | 8% | −8 |
| PBC | 6325 | 5% | −9 |
| Raabin-WBC | 5164 | 4% | −12 |

Elsewhere, clumps are slightly *under*-counted. Only BCDD has many large clumps, and only there does
the model over-count them.

Inside a clump, each overlapped cell is cut along both visible arcs (example in section 3).

## 2. Why the arcs get drawn: they are visible

![Overlapping BCDD cells: image, box ellipses, predicted edges](bcdd_visible_arcs.jpg)

In BCDD both outlines of an overlap are visible as lines (left column). The model draws both
(right column). The edges shown come from the model trained with **no** edge labels inside overlaps
(section 4), and it still draws both arcs. Measured on all images, using the box ellipses to locate
the overlap arcs (image contrast = Sobel gradient):

| Source | Contrast on overlap arcs ÷ contrast on outer outlines | Overlap lenses ≥ 500 px | Overlapping pairs cut into 3+ pieces |
|---|---|---|---|
| **BCDD** | **1.10** (arcs look like outlines) | **32%** | **22%** |
| BCCD | 0.97 | 14% (lenses too small) | 7% |
| PBC | 0.53 (arcs faint) | 29% | 10% |
| Raabin-WBC | 0.73 | 27% | 9% |

- In every source the arcs have about 1.4× the contrast of a plain cell interior, so they are real
  image features. In BCDD they are as strong as the cells' outer outlines.
- BCCD has visible arcs but small lenses, which the counter drops. PBC has big lenses but faint arcs.
  Only BCDD has both.

The arc measurements use the box ellipses, not traced outlines; the hand-traced check set will tighten them.

## 3. The fix that works: merge lens pieces in the counter

A counted piece is treated as an overlap lens if it:
- touches two or more other pieces,
- has (almost) no real background around it, and
- is no larger than a set multiple of its smallest neighbour.

A lens is merged into the neighbour it shares the longest border with instead of being counted. The
two settings (how much background is allowed, how large relative to its neighbour) are tuned on
validation images; "no merge" is one of the options (`counting.py`, `evaluate.py --lens-merge`).

![One BCDD clump without and with the lens merge](lens_merge_example.jpg)

**Test set, three seeds** (126 images; paired difference over images, 95% CI):

| Seed | No merge | Merge, base settings kept | Merge, fully re-tuned |
|---|---|---|---|
| 42 (main) | 1.12 | **1.00** (−0.12 [−0.22, −0.02]) | 1.00 (same settings) |
| 1 | 1.00 | 1.00 (validation chose no merge) | 1.06 (+0.06 [−0.10, +0.21]) |
| 2 | 0.98 | 0.98 (0.00 [−0.03, +0.03]) | 1.16 (+0.18 [+0.05, +0.31]) |
| Mean | 1.03 ± 0.07 | 1.00 ± 0.01 (−0.04 [−0.08, −0.01]) | 1.07 ± 0.08 (+0.04 [−0.03, +0.11]) |

The merge fixes the main model, but its gain is not reproducible across seeds: re-tuning the counter on
252 validation images can pick settings that do worse on test.

**Per source, main model, all images of each source** (same settings, merge off vs on; includes
training images, which is fine for comparing two counting rules on one model):

| Source | Images | No merge | Lens merge | Over-count per image | Under-count per image |
|---|---|---|---|---|---|
| BCDD | 100 | 2.27 | **1.75** [−0.77, −0.28] | 1.73 → 1.02 | 0.54 → 0.73 |
| BCCD | 160 | 1.32 | 1.29 [−0.13, +0.06] | 0.55 → 0.38 | 0.78 → 0.91 |
| PBC | 500 | 0.77 | 0.70 [−0.10, −0.04] | 0.45 → 0.35 | 0.33 → 0.36 |
| Raabin-WBC | 500 | 0.72 | 0.66 [−0.10, −0.03] | 0.37 → 0.28 | 0.35 → 0.38 |

On BCDD the merge helps all three seeds (2.27 → 1.75, 2.37 → 2.20, 2.56 → 2.20).

**The structural fix is learned cell centres** (Phase 3): BCDD 3.17 → 0.57, and the test error over
three seeds 1.03 → 0.77. See docs/STATUS.md and the Evaluation 2 report.

## 4. What didn't work: removing overlap seams from the training labels

Idea: the training labels contain a seam inside every overlap, following whichever ellipse was
painted last. That seemed to teach the model to draw both arcs. A model was retrained with edge labels
only on the outer outline of each group of overlapping cells (no seam inside any overlap; `--edge-target outer`).

| | Current labels | Outer-outline labels |
|---|---|---|
| Model's edge strength on overlap arcs (BCDD) | 0.58 | 0.46 |
| BCDD red-cell error (each model at its own tuned settings) | 3.17 | 1.81 |
| Test red-cell error, 3 seeds | **1.03 ± 0.07** | 1.27 ± 0.06 |
| Test, paired difference | | **+0.24 [+0.12, +0.36]** (worse) |

- The model still draws the arcs (0.58 → 0.46 only), because they are visible in the image. The
  labels can't remove an edge the image shows.
- BCDD improved, but every other source got worse or stayed the same. With no edge labels inside
  overlaps, more overlapping pairs are merged into one piece (BCDD 10 → 13, PBC 77 → 113).
- So the label change trades one error for another. It isn't used further.

## 5. Corrections to earlier versions of this document

- **"It's about pairs of overlapping cells."** Pairs cut into three pieces were real (17–30 of 79,
  depending on the settings), but merged pairs cancel them: the net error on pairs is about zero. The
  over-count is in clumps of 5+ cells.
- **"The contradictory seams in the labels cause the double arcs."** They may contribute, but removing
  them barely changed what the model draws. The arcs are visible in the image.
- **"Outer-outline labels halve the pairs cut into three."** True only at the most favourable counter
  setting (30 → 16). At the main settings the reduction was 17 → 15.
- **Why the held-out model counted BCDD better** (1.78 vs 3.17 in the leave-one-source-out table): it
  draws the arcs more weakly and with more gaps, so fewer lenses are cut free. Part of the gap also
  came from a different minimum piece size (500 vs 400 px).

## 6. What's next

- **Phase 3:** count from learned cell centres. Every box gives one centre even when cells overlap, so
  no seam is needed (`models/v8_EAU_Net/centres.py`).
- **Hand-traced check set:** will show where the real cell outlines run in overlaps.
