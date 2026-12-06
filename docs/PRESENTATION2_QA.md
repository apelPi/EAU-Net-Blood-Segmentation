# Presentation 2: Likely Questions and Answers

Short answers to say aloud, with the supporting detail underneath. All errors are red-cell count
errors per image (MAE) on the TXL-PBC test set unless stated; intervals are 95% bootstrap intervals.

---

### SAM pseudo-masks

**Q1. SAM masks look better. Why don't they count better?**
The count depends on how touching cells are separated, which comes from the predicted edges and the
counter. SAM changes the outline of each training mask, not where cells are split. Over three seeds the
difference is +0.10 [−0.05, +0.26] (SAM slightly worse, not established). Better shape would matter for
morphology, which the hand-traced check set measures.

**Q2. The white-cell error doubled with SAM masks. Isn't SAM worse for WBCs?**
Not established. One test image with a single annotated WBC gets 11–12 extra WBC counts from every SAM
model; without that image the paired difference is +0.04 [−0.00, +0.09]. WBC masks are GrabCut in both
cases; only the red-cell masks changed.

**Q3. Why only 3 seeds?**
Each training run takes about 70 minutes on the laptop GPU (RTX 2050, 4 GB). Three seeds show the
seed-to-seed spread (about ±0.07 for the main model), which is smaller than most differences we claim.
Phase 3 extends multi-seed runs to the leave-one-source-out table.

### Hand-traced check set

**Q4. Why only 40 images?**
Tracing every cell by hand takes 4–6 minutes per image (about 15 cells each). 40 images, stratified by
source and crowding, give about 650 traced cells, enough to compare mask types with tight intervals on
Dice and boundary F-score. They are drawn only from val/test, so no model trained on them.

**Q5. Doesn't pre-filling with SAM bias the check set towards SAM?**
Somewhat, which is why the rules require correcting every outline to the visible membrane and why
every SAM outline is reviewed, not just accepted. The bias works *for* SAM, so if ellipses still score
close to SAM, that conclusion is safe; if SAM wins, the margin should be read with this in mind.

### Unseen sources

**Q6. What is "seen" and "unseen" exactly?**
Unseen: a model trained without any image of that source, with counting parameters tuned on the other
sources' validation images. Seen: the main model, which trained on that source's training images, with
counting parameters tuned the same way (without that source). Both are scored on the same held-out
test images of the source.

**Q7. Earlier you reported BCCD unseen 3.29 vs seen 1.87. Now it's 4.17 vs 2.61. Which is right?**
Both are right for their image sets. The earlier table scored *all* of a source's images, about 70% of
which the seen model trained on, which flattered it. The new table uses only the test images. The
conclusions are the same.

**Q8. 14–18 test images for BCCD/BCDD is very few. Can you conclude anything?**
Only large effects. For BCCD the unseen penalty (+1.56 [+0.72, +2.44]) is clear. For BCDD the
intervals are wide and those rows are indicative only. The all-images table (100–160 images each)
points the same way.

**Q9. Why does colour augmentation help Raabin-WBC but not BCCD?**
Raabin-WBC differs mostly in colour; augmentation removes the colour cue and the error falls from 2.16 to
0.75 (seen: 0.59). BCCD has the most red cells per image (19.9) and is undercounted: its problem is
separating crowded cells, which colour cannot fix.

**Q10. Reinhard vs colour augmentation: which would you deploy?**
Colour augmentation. It needs no reference image at test time and was better or equal on three of four
sources. Reinhard needs every new image mapped to a reference, and it hurt PBC and WBC detection on
Raabin-WBC (normalisation changes the nucleus colour).

### BCDD over-count

**Q11. How do you know the BCDD over-count isn't missing annotations?**
Each predicted piece was matched to the boxes. The extra pieces lie inside groups of overlapping boxes:
121 extra cells over 100 images, almost all in clumps of five or more overlapping cells. Missing
annotations would put extra pieces on unboxed cells, which is rare (24 pieces outside any box).

**Q12. Why would the model draw a line inside a cell?**
Because the line is in the image. BCDD's red cells are translucent: where two overlap, both outlines are
visible. Measured along the overlap arcs, the contrast in BCDD is 1.10× that of the cells' outer
outlines. The network learns "a visible cell outline is an edge" from millions of outline pixels and
draws it.

**Q13. Then why not remove those seams from the training labels?**
We tried (edge labels only on the outer outline of overlapping cells). The network still drew the arcs
(edge probability 0.58 → 0.46), because they are visible. BCDD improved but the other sources got worse:
test error 1.27 vs 1.03 over three seeds, +0.24 [+0.12, +0.36]. A negative result, reported as such.

**Q14. Why did the model that never saw BCDD count it better?**
It draws the arcs more weakly and with gaps (it has never seen BCDD's appearance), so fewer lenses are cut
free. Part of the gap was also a different minimum piece size (500 vs 400 px).

**Q15. Isn't the lens merge just a hack?**
It is a counting rule, tuned on validation like every other counting setting, and it was tested
honestly: it fixes the main model (1.12 → 1.00) and BCDD on all seeds, but its test-set gain does not
reproduce across seeds. That is why it is reported as a partial fix, and learned centres as the real one.

**Q16. Why do learned centres fix overlaps?**
Every box gives one centre, even when two cells overlap, so the model never has to draw a border between
them. Counting the same centre models with the old border-cutting counter gives 0.91–1.11, so the gain
comes from counting by centres: 1.03 → 0.77 over three seeds, BCDD 3.17 → 0.57.

### Cellpose-SAM

**Q17. Isn't comparing against a zero-shot Cellpose unfair?**
It shows what a state-of-the-art generalist gives out of the box: 1.75 vs 1.12 for red cells, and it
misses most platelets. A fine-tuned generalist is the fair comparison for a trained model; it is planned
for Phase 3 together with the learned instance separation.

**Q18. How did Cellpose get cell types?**
It doesn't predict them. Each Cellpose instance took the majority class of EAU-Net's class map and was
dropped if that was background. Total-cell counts (no classes needed) give the same picture: 2.25 vs 1.18.

### Next phase

**Q19. What is "learning cell centres", and why should it fix overlaps?**
A third output head predicts a heatmap with a peak at each cell's centre, trained directly on the box
centres (CenterNet-style). Two overlapping cells always have two distinct centres, and no seam has to be
drawn between them, so the double-arc problem cannot arise. Counting becomes peak-finding, which is
also simpler to run on a phone.

**Q20. How is continual learning different from colour normalisation?**
Normalisation needs no labels from the new laboratory but only fixes colour. Continual learning uses a
few labelled images from the new laboratory (5 or 20) to adapt the model, and methods such as replay,
EWC and LwF limit forgetting of the earlier sources. It targets what normalisation cannot fix, such as
BCCD's crowding.
