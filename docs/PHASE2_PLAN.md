# Phase 2 Plan: Presentation 2 (early December 2026)

**Goal:** better training masks (P2) and the first cross-source robustness results (P3), backed by a real ground-truth check set for cell shape.

## Work items

| # | Item | Who | Status |
|---|---|---|---|
| 1 | SAM pseudo-masks for all 1,260 images (red cells: box-prompted MobileSAM; WBCs/platelets: GrabCut) | Claude | Running |
| 2 | Retrain EAU-Net on SAM masks; compare count error with the ellipse-trained model (same protocol) | Claude | Queued |
| 3 | Leave-one-source-out baselines for all four sources (BCCD done: 3.29 unseen vs 1.87 seen) | Claude | Queued |
| 4 | Reinhard colour normalisation, leave-one-source-out for all four sources | Claude | Queued |
| 5 | Hand-annotation kit: 40 test images, SAM-pre-filled outlines (`docs/ANNOTATION_GUIDE.md`) | Claude | Being built |
| 6 | Correct the 40 outlines in LabelMe (about 3–4 h) | **You** | After the kit is ready |
| 7 | Score ellipse masks, SAM masks and both models against the true outlines | Claude | After item 6 |
| 8 | Macenko or stain-augmentation comparison, if Reinhard leaves a large gap | Claude | Depends on item 4 |
| 9 | Multi-seed reruns of the key comparisons (3 seeds) | Claude | November |
| 10 | Presentation 2 report chapter and slides | Claude, reviewed by you | Late November |

## Questions Presentation 2 will answer

1. Do SAM pseudo-masks improve counting and cell-shape accuracy over ellipses?
2. How much accuracy is lost on an unseen source, for each of the four sources?
3. How much of that loss does colour normalisation recover?
4. How accurate are the predicted cell shapes against real outlines?

## Timeline

| Weeks from now | Milestone |
|---|---|
| 0–1 | GPU queue finishes (items 1–4); annotation kit ready |
| 1–3 | You annotate; results analysed; follow-up on normalisation (item 8) |
| 3–6 | Scoring against true outlines; multi-seed runs |
| 6–8 | Report chapter, slides, rehearsal |
