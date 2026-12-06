# How the Pipeline and EAU-Net Work

This is a plain-language description of the current system (EAU-Net v8): what happens to an image,
what the network is, how it is trained, and how cells are counted. Code references are given for
each step.

## 1. The whole pipeline at a glance

```
TRAINING (once)
  image + boxes ──► fake masks from boxes ──► edge labels ──► EAU-Net learns: image → (class map, edge map)
                     (ellipse / SAM / GrabCut)  (from instance map)        loss = CE + Dice + weighted edge BCE

COUNTING (each new image)
  image ──► EAU-Net ×8 (flips/rotations, averaged) ──► class map + edge map ──► edge-guided watershed ──► counts
                                                                                (settings tuned on val)
SCORING
  predicted count − number of boxes = error per image  →  MAE with 95% bootstrap interval
```

## 2. The data and the training labels

**TXL-PBC** has 1260 blood-smear images from four source datasets, split 882 train / 252 val /
126 test. Each cell has a **box** and a class: red cell (RBC), white cell (WBC) or platelet. There
are **no outlines**. That's the central problem, because a segmentation network needs to be told,
pixel by pixel, what is cell and what isn't.

So we make **pseudo-masks** (fake outlines) from the boxes
([pseudo_masks.py](../models/v8_EAU_Net/pseudo_masks.py)):

| Cell | How its mask is made |
|---|---|
| Red cell | **Ellipse:** the largest ellipse that fits in the box. The image isn't looked at. **SAM variant:** MobileSAM is given the box and returns an outline (falls back to the ellipse if implausible). |
| White cell, platelet | **GrabCut:** a classic colour-based cut-out run inside the box |

Two maps are saved per image:
- **Class map:** each pixel is background, RBC, WBC or platelet.
- **Instance map:** each pixel carries the number of the cell it belongs to (1, 2, 3, ...). A pixel
  can belong to only **one** cell. Cells are painted in turn: red cells in the order their boxes
  appear in the label file, then white cells, then platelets. So where two masks overlap, the one
  painted later wins.

**Edge labels** ([dataset.py](../models/v8_EAU_Net/dataset.py), `instance_edges`): a pixel is an
edge if the cell number changes within its 3×3 neighbourhood. That covers the border with the
background **and** the seam between two touching or overlapping cells. The seam is what lets the
counter separate touching cells later. Edges are computed after resizing to 256×256 and after
augmentation.

**Augmentation during training:**
- small shifts, scaling and rotations (±15°)
- flips and 90° rotations
- brightness/contrast changes
- elastic warping
- optionally, strong colour changes (`--color-aug`)

**Important:** the **true count** used for scoring is simply the number of boxes. Masks never
affect the score directly. They only affect what the network learns.

## 3. The network: EAU-Net v8

([model.py](../models/v8_EAU_Net/model.py), 42 M parameters, input 256×256 RGB)

EAU-Net is a **U-Net** with three additions. A U-Net has an encoder that shrinks the image while
learning *what* is there, and a decoder that grows it back to full size to say *where*. "Skip
connections" carry fine detail directly from encoder to decoder.

```
input 256² ─ Enc1 (64) ─────────────── AG ─ Dec1 (64) ─┬─► class head → 4 maps (bg/RBC/WBC/PLT)
              │ 128²                                ▲   └─► edge head  → 1 map (edge or not)
             Enc2 (128) ───────────── AG ─ Dec2 (128)
              │ 64²                                 ▲
             Enc3 (256) ──────── AG ─ Dec3 (256)
              │ 32²                           ▲
             Enc4 (512) ── AG ─ Dec4 (512)
              │ 16²                 ▲
             Enc5 (1024) ─► AWARE ──┘           (AG = attention gate on the skip connection)
```

- **Encoder / decoder blocks:** two 3×3 convolutions, each followed by batch normalisation and
  ReLU. Max-pooling halves the size going down; transposed convolutions double it going up.
- **AWARE block** (bottleneck, 16×16):
  - Four parallel 3×3 convolutions with **dilation 1, 6, 12 and 18**. They look at the same
    features with gaps of different sizes, so the network sees context at several scales: one cell,
    a neighbourhood, a crowd.
  - Their outputs are joined by a 1×1 convolution, then a **squeeze-and-excitation** step
    re-weights the 1024 channels by how useful each one is for this image.
- **Attention gates** (on each skip connection): before encoder detail is passed to the decoder,
  a gate computes a 0–1 weight per pixel from both the encoder and decoder features, and
  suppresses detail in unimportant regions such as background.
- **Two output heads, both reading the last decoder layer:**
  - **Class head:** 1×1 convolution → 4 scores per pixel.
  - **Edge head:** 3×3 convolution → 1×1 convolution → 1 score per pixel (edge or not).

  Because both heads share the whole network, learning edges also shapes the features used for the
  class map. That is the "edge-aware" part.

## 4. Training: loss functions and settings

([losses.py](../models/v8_EAU_Net/losses.py), [train.py](../models/v8_EAU_Net/train.py))

**Total loss = CE + Dice + edge BCE**, each with weight 1.

| Term | What it compares | What it encourages |
|---|---|---|
| **Cross-entropy (CE)** | Class head vs class map, per pixel | Every pixel gets the right class |
| **Dice loss** | Class head vs class map, per class (RBC, WBC, platelet), over the whole batch | Overall shape overlap. Unlike CE, small classes like platelets count as much as big ones. |
| **Edge BCE**, edge pixels weighted ×10 | Edge head vs edge labels, per pixel | Draw borders and seams. The ×10 is there because only about 6% of pixels are edges; without it the network could score well by predicting "no edge" everywhere. |

**Settings:**
- Adam optimiser, learning rate 1e-4 decaying along a cosine curve, 50 epochs, batch size 4,
  mixed precision.
- After every epoch, the model counts cells on the **validation** set. The epoch with the lowest
  summed count error (RBC + WBC + platelet) is kept as `best.pth`.

### Why EAU-Net learns both seams when each label has only one

The network never sees *one* image with both seams. It is trained on hundreds of images, and the
loss is **averaged over all of them**. Overlaps look much the same everywhere, but which cell's
outline becomes the seam depends on the box order in the file, which has nothing to do with the
image. So:

- In some training images the seam follows **A's** outline, in others **B's** outline.
- To the network these look like the same situation with opposite answers. It can't learn the rule
  ("whichever box is listed later"), because that isn't visible in the pixels.
- The best it can do is predict the **average answer**. With the ×10 weight on edge pixels, missing
  a real edge costs ten times more than a false edge. So if a pixel on an arc is labelled "edge"
  even half the time, the loss-minimising prediction is about 0.9, not 0.5. Drawing the arc is the
  cheap, safe choice.
- **Measured** on BCDD training images: the labelled seam is predicted at **0.60** on average, and
  the arc the label says is *not* an edge at **0.59**. The network makes no distinction.

The result is two complete crossing circles, and the counter cuts the lens between them out as a
third cell ([BCDD_OVERCOUNT.md](BCDD_OVERCOUNT.md)). The fix to test: edge labels on outer
outlines only, so no label contradicts another.

## 5. Counting: edge-guided watershed

([inference.py](../models/v8_EAU_Net/inference.py), [counting.py](../models/v8_EAU_Net/counting.py))

1. **Test-time augmentation:** the image is run 8 times (4 rotations × with/without a flip). Each
   output is turned back and the 8 are averaged, which gives steadier maps.
2. **Per class:** take the pixels predicted as that class (the "mask").
3. **Cut along edges:** remove mask pixels whose edge probability is at least `edge_thresh`. Touching
   cells come apart.
4. **Clean up:** a small morphological opening removes thin bridges. Pieces smaller than `min_area`
   pixels are dropped.
5. **Find centres:** compute each pixel's distance to the nearest non-cell pixel. Within each
   piece, pixels above `peak_frac` × the piece's maximum distance are "peaks".
6. **Count:** each connected group of peaks is one cell.

The three settings (`edge_thresh`, `peak_frac`, `min_area`) are chosen **separately for each class**
by trying every combination on the **validation** images and keeping the one with the lowest
count error. They are then fixed for the test set.

## 6. Scoring

- **Count error per image** = predicted count − number of boxes. **MAE** is the mean of the
  absolute errors; **bias** is the mean signed error (negative = under-counting).
- **95% confidence interval:** resample the test images with replacement 2000 times
  (bootstrap). Two models are compared with a **paired** bootstrap on the same images.
- **Dice / IoU:** computed against the *pseudo-masks*, so they measure agreement with our fake
  labels, not with real outlines. The hand-traced check set (`ANNOTATION_GUIDE.md`) exists to fix
  that.
- **Protocol:** nothing is tuned on the test set. Each reported number comes from one run on it.

## 7. Where things live

| Step | File |
|---|---|
| Pseudo-masks (ellipse, SAM, GrabCut) | `models/v8_EAU_Net/pseudo_masks.py` |
| Dataset, augmentation, edge labels | `models/v8_EAU_Net/dataset.py` |
| Network | `models/v8_EAU_Net/model.py` |
| Losses | `models/v8_EAU_Net/losses.py` |
| Training | `models/v8_EAU_Net/train.py` |
| Test-time augmentation | `models/v8_EAU_Net/inference.py` |
| Counting | `models/v8_EAU_Net/counting.py` |
| Tuning and evaluation | `models/v8_EAU_Net/evaluate.py` |
| Colour normalisation | `models/v8_EAU_Net/stain.py` |
