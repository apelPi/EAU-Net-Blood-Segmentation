# Hand-Annotation Guide: Mask-Quality Check Set

**Goal:** true cell outlines for 40 test images (10 per TXL-PBC source), so mask quality can be measured against real ground truth instead of our own pseudo-masks. You correct outlines that SAM has already drawn; you never start from a blank image.

**Time:** about 4–6 minutes per image, 3–4 hours in total. Split it over several sittings; progress is saved after every image.

## 1. Set up (once)

LabelMe is a free, open-source annotation tool. Install it into the project environment:

```bash
.venv/Scripts/python -m pip install labelme
```

The kit is in `annotation/images/`: each `.png` has a `.json` beside it with the pre-filled outlines.

## 2. Open the kit

```bash
.venv/Scripts/labelme annotation/images --autosave --nodata
```

- `--autosave` saves each image when you move to the next one.
- `--nodata` keeps the JSON small; the image stays a separate file.
- **Next / previous image:** `D` / `A`. **Zoom:** Ctrl + mouse wheel. **Edit mode:** Ctrl + J. **New polygon:** Ctrl + N.

## 3. What to check on every image

Work through every outline:

1. **Does it follow the cell's visible membrane?** Drag vertices onto the boundary. Right-click a vertex to remove it; click on an edge to add one.
2. **Is a cell missing?** Draw it with Ctrl + N, clicking around the boundary, and give it the label `RBC`, `WBC` or `Platelet`. Leave its group ID empty.
3. **Is an outline wrong** (no cell there, or two cells drawn as one)? Select it and press Delete, then redraw it correctly.
4. **Is the label right?** Double-click a polygon to change its label.

**What to expect.** Most red-cell outlines (from SAM) need little or no change. **White-cell outlines often cover only the dark nucleus**; drag them out to the edge of the pale cytoplasm. One image (`1299047e…`) has duplicated boxes in the dataset, so it shows pairs of near-identical outlines: delete one of each pair.

## 4. Rules (consistency matters more than perfection)

| Situation | Rule |
|---|---|
| Red cell | Trace the **outer** edge, including the pale centre. |
| White cell | Trace the **whole cell, including cytoplasm**, not just the dark nucleus. |
| Platelet | Trace the small purple body. |
| Two cells touching | Put the shared border on the visible seam, so the two outlines meet there. |
| Two cells overlapping | Trace each cell's **full visible outline**; the outlines may overlap. |
| Cell cut off by the image edge | Trace only the visible part, along the image edge. |
| Blurred or ambiguous cell | Trace your best estimate. Don't skip it, and don't spend more than 30 seconds on it. |

Precision: within about 2 pixels of the membrane is enough. The scoring tolerates 2 px.

## 5. When you are done

Tell Claude, or run:

```bash
.venv/Scripts/python -m experiments.annotation.score_masks --weights checkpoints/v8/final.pth checkpoints/v8_sam/best.pth
```

This scores the ellipse pseudo-masks, the SAM pseudo-masks and both trained models against your outlines. It reports Dice, IoU and boundary F-score per class in `annotation/scores.json`.

## Why this matters

Every Dice and IoU in Presentation 1 was measured against our own pseudo-masks. This check set is the first real ground truth for cell shape. It tells us whether SAM masks are actually better, and how accurate the predicted cell shapes are. Accurate shapes are needed for any later claim about abnormal cells.
