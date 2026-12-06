# Hand-Annotation Guide: Mask-Quality Check Set

This guide is for someone with no medical or microscopy background. You don't need to know cell
types or diagnose anything. Your only job is to draw **where each cell's edge is**, following the
same rules every time. **Consistency matters more than perfection.**

**What you are making:** true cell outlines for 40 test images. They become the ground truth that
our automatic masks and models are scored against, so they must contain only what you can
actually see.

**Time:** about 2–3 hours, split over several sittings. LabelMe saves after every image.

---

## 1. Setup

Install LabelMe once, then open the kit:

```bash
.venv/Scripts/python -m pip install labelme
```

```bash
.venv/Scripts/labelme annotation/images
```

- LabelMe 7 saves automatically when you move to another image.
- Keep the create mode on **Polygon**. The AI modes, such as SAM2, are optional. If you use one,
  check its result like any other outline.
- **Next / previous image:** `D` / `A`. **Zoom:** Ctrl + mouse wheel.
- If a shortcut in this guide doesn't work, the **Edit** menu lists the current ones.
- If an outline is badly wrong, it's usually faster to delete it and draw it again than to drag
  many points.

## 2. The workflow for each image

1. Open the image's entry in [`annotation/TODO.md`](../annotation/TODO.md).
2. Look at each outline flagged `_check` and decide with the rules below: fix it, or leave it as
   it is.
3. Rename the label to `RBC`, `WBC` or `Platelet`, removing `_check`. Scoring refuses to run
   while any `_check` label is left.
4. Spend about 30 seconds scanning the rest of the image for anything clearly wrong.
5. Tick the image off in `TODO.md` and press `D`.

**The flags are hints, not verdicts.** They come from automatic checks, and many are false
alarms. If a flagged outline already follows the rules, just rename it.

---

## 3. The three cell types

The reference sheet [`annotation_examples.jpg`](annotation_examples.jpg) has crops from your 40
images, labelled A–O. The letters below refer to it.

### Red blood cells (`RBC`): the easy ones

- **Look:** pink-red or lilac discs, all about the same size, with **no dark nucleus**. Most have
  a paler centre.
- **Edge:** the outer rim of the disc. **Include the pale centre:** never trace the inner ring.
- **Odd shapes:** trace the shape you see. That includes oval, teardrop and spiky ("crenated")
  cells. For spiky cells, follow the general outline; you don't need every spike.

### White blood cells (`WBC`): the ones to slow down for

A white cell has **two parts:**
- **Nucleus:** dark purple or blue. It can be one blob or several connected lobes.
- **Cytoplasm:** the paler body around the nucleus. It can be pale pink, grey, lilac, light blue
  or orange-granular.

**The outline goes around the whole cell, at the outer edge of the cytoplasm, never around the
nucleus alone.** The pre-filled outlines often stop at the nucleus, because the computer finds the
dark part easiest. Correcting this is the most useful thing you'll do.

How to find the cytoplasm edge: zoom in and look for where the cell's **colour or texture stops
and plain background (or a red cell) begins**. The cytoplasm is usually a smooth, roughly round
or oval region, slightly darker or more textured than the background.

| Example | What you see | Where the edge is |
|---|---|---|
| **A, B** | Dark lobed nucleus inside a pale, finely speckled round body | The outer edge of the speckled body: a clear round line |
| **C** | Two dark lobes plus coarse **orange** granules | The outer edge of the orange granular region |
| **D** | Dark granules covering almost everything | The outermost granules, including any pale bit at the rim |
| **E** | Purple nucleus inside a pale grey **ring** | The outside of the pale ring, not the purple part |
| **F** | Dark body filling almost the whole cell | The edge of the dark body, plus the thin lighter rim if visible. Here the nucleus nearly *is* the cell, which is normal. |
| **H** | Nucleus with a very faint lilac haze on a green background | Around the haze. It's faint but it is cytoplasm. Zoom in until you see where it ends. |
| **I** | Granular cell with a fuzzy lilac halo | Around the **continuous** halo. Leave out isolated specks that float apart from it. |
| **J** | Nucleus in **two separate pieces** with pale pink around them | **One** outline around both pieces and the pale body. This is one cell. |
| **G** | Dark mass running off the image edge | Trace the visible part and run the outline along the image border |

**White-cell rules:**
- **One white cell = one outline.** If two outlines cover one cell, for example one per nucleus
  lobe, delete them and draw one.
- **No visible cytoplasm** (like F): outline the dark body. Don't invent a rim.
- **Cytoplasm edge truly invisible on one side:** draw it at the same distance from the nucleus
  as on the side where you can see it, smoothly. This is the only place where mild smoothing is
  allowed.
- **Next to a red cell:** use the overlap rule in section 4.
- You never need to know the white cell's type. The type names in other documents are only for
  reference.

### Platelets (`Platelet`)

- **Look:** small purple fragments, roughly **a quarter of a red cell's width or less**. They're
  usually grainy or speckled and often irregular, with no pale centre (examples K, L, O).
- **Some are faint**, soft lilac blobs (M, N). These still count.
- **Edge:** around the purple body, including the soft lilac fringe that is clearly attached.
  Don't add a margin of background.
- **Not platelets:**
  - specks much smaller than K and L
  - sharp dark dots
  - shiny round bubbles with a bright centre
  - stain smears running between cells

**Platelet rules:**
- **Clumps:** if you can see separate bodies, draw one outline each. If they're fused and you
  can't see where one ends, draw one outline around the clump.
- **Platelet on top of a red cell:** draw the platelet. It sits on top, so it takes those pixels
  (see section 4). Leave the red cell's outline as it is.
- **Unsure whether it's a platelet:** if it was pre-filled, keep it. If it wasn't, leave it out.

---

## 4. Overlapping and touching cells: the most important rule

**Trace only what you can see. Never guess a border hidden under another cell.**

When two cells overlap, one lies on top. You can see **the top cell's edge** running across the
other cell; the lower cell's edge disappears underneath. The overlap region often looks slightly
**darker**, because it is two layers thick.

- **The top cell** gets its full outline, including the overlap region.
- **The lower cell's** outline stops where it meets the top cell's edge. The two outlines share
  that seam and **do not overlap**.
- **Can't tell which is on top?** Split the overlap with a straight line between the two points
  where their outlines cross. This is the tie-breaker; don't agonise over it.
- **Touching but not overlapping:** put the shared border on the visible line between them.
- **Platelets are always on top. White cells are on top of red cells** unless you can clearly see
  otherwise.

**What to fix on a flagged overlap:** only a seam that is straight or jagged instead of
following the visible edge, or an overlap region given to the lower cell. If the seam already
follows the visible edge of the top cell, the outline is correct. Rename the label and move on.

---

## 5. Other situations

| Situation | Rule |
|---|---|
| Cell cut off by the image edge | Trace the visible part, running the outline along the image border. |
| Blurred cell | Trace your best estimate of the edge. Don't skip it, and spend at most 30 seconds. |
| Cell with no outline (missing) | Add it only if **at least half of it is visible** and you're sure what it is. Use `RBC` or `WBC`, or `Platelet` per the platelet rules. |
| Outline with no cell under it | Delete it. |
| Wrong label (e.g. a white cell labelled `RBC`) | Double-click the polygon and change the label. |
| Image `1299047e…` | The dataset duplicates some of its boxes. The kit already has one outline per cell, so nothing extra to do. |
| How precise? | Within about 2 pixels of the edge at normal zoom. Scoring tolerates that. |
| Group ID field | Leave it as it is, or empty for new cells. |

## 6. Quick FAQ

- **Do I need medical knowledge?** No. Every decision here is about visible edges, and the rules
  settle the ambiguous cases. Note in the thesis that a non-expert annotated by fixed rules; that
  is acceptable for a mask-quality check.
- **My outline disagrees with the pre-fill.** Trust your eyes and the rules. The pre-fill is
  exactly what we are testing.
- **I'm unsure about a case not covered here.** Make the choice that follows "only what you can
  see", note the image number, and carry on. Ask Claude afterwards and the rule gets added here.
- **I made a mistake on an earlier image.** Press `A` to go back and fix it. Nothing is final
  until scoring.

## 7. When you are done

Tell Claude, or run:

```bash
.venv/Scripts/python -m experiments.annotation.score_masks --weights checkpoints/v8/final.pth checkpoints/v8_sam/best.pth
```

This scores the ellipse pseudo-masks, the SAM pseudo-masks and both trained models against your
outlines. It reports Dice, IoU and boundary F-score per cell type in `annotation/scores.json`.

## Why this matters

Every Dice and IoU so far was measured against our own pseudo-masks. This check set is the first
real ground truth for cell shape. It tells us whether SAM masks are actually better, and how
accurate the predicted shapes are.
