# Project Status (27 November 2026)

**One line:** Phase 2's experiments and write-up are done except the hand-traced check set, which
waits on your annotation and is the last blocker for Presentation 2 (early December). Phase 3 runs
(learned cell centres, continual learning, extra seeds) are queued on the GPU.

## 1. Timeline

| Milestone | When | Content | Status |
|---|---|---|---|
| Presentation 1 | done | Baselines, ablations, feasibility, literature | ✅ |
| **Presentation 2** | **early Dec 2026** | SAM pseudo-masks, colour normalisation, check set, BCDD diagnosis | Results ✅, report chapter + slides drafted; **check set pending (you)** |
| Presentation 3 | mid Mar 2027 | Learned instance separation (centres), continual learning, multi-seed | Code done, GPU queue running |
| Presentation 4 | early May 2027 | Android app, final thesis | Not started (SDK and JDK are installed) |

## 2. What Phase 2 found (details: [PHASE2_RESULTS.md](PHASE2_RESULTS.md))

- **SAM masks:** no count improvement over ellipses (3 seeds: 1.14 vs 1.03, not significant).
- **Unseen sources:** colour augmentation fixes colour shift (Raabin-WBC 2.16 → 0.75), not crowding (BCCD).
- **BCDD over-count diagnosed:** translucent overlapping red cells show both outlines; the model draws both
  and the lens between them is counted. 65% of BCDD's red cells sit in clumps of 5+ cells. See
  [BCDD_OVERCOUNT.md](BCDD_OVERCOUNT.md).
- **Label fix failed** (outer-outline edge labels: test 1.27 vs 1.03). **Counter fix (lens merge)** helps the
  main model (1.12 → 1.00); across seeds the effect depends on the model.
- **Cellpose-SAM** (zero-shot) counts worse than EAU-Net (red cells 1.75 vs 1.12).

## 3. Your next step: the check set (about 3–4 hours)

40 images in `annotation/images/`, SAM outlines pre-filled; **121 labels still marked `_check`**, none edited yet.

1. `.venv/Scripts/labelme annotation/images` (install once with `.venv/Scripts/python -m pip install labelme`)
2. Correct each outline (rules: [ANNOTATION_GUIDE.md](ANNOTATION_GUIDE.md)) and rename every `*_check` label
   to `RBC`, `WBC` or `Platelet`.
3. Tell Claude; scoring is one command and goes straight into the report and slides.

## 4. Deliverables drafted

| Item | Where |
|---|---|
| P2 report (P1 report + new chapter 5) | `report/EAUNet_Report_P2/` |
| P2 slides | `report/EAUNet_Slides/EAUNet_Presentation2.tex` |
| Likely questions | [PRESENTATION2_QA.md](PRESENTATION2_QA.md) |

## 5. GPU queue (batch 4, pausable: say "pause" / "resume")

1. Lens merge on 3 seeds (fixed and joint tuning) and per source.
2. EAU-Net + learned centre head, seeds 42 / 1 / 2 (about 70 min each).
3. Continual learning for a new source: 4 sources × k ∈ {5, 20} × FT / replay / EWC / LwF × 3 seeds.
4. Seeds 1 and 2 of the leave-one-source-out table (24 models, about 22 hours).

## 6. Uncommitted work

Everything since commit `8a77c0e` (Phase 2 docs, scripts, counting/evaluate/train changes, centre head,
continual learning, P2 report and slides). Say "commit" to commit it.
