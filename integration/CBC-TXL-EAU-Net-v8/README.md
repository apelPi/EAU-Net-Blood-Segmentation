# CBC-TXL-EAU-Net-v8 (EAU-Net v8 + learned cell centres)

Aditya Bharadwaj (2022IMT008), MTP 2026–27, ABV-IIITM Gwalior. Supervisor: Dr. Sunil Kumar.

Segments and counts red cells, white cells and platelets in a peripheral smear image. EAU-Net
(attention U-Net with an atrous bottleneck) predicts a class mask, and a centre head predicts one
heatmap peak per cell; the count is the number of peaks. Counting by centres keeps overlapping red
cells apart without drawing borders between them.

| Files | |
|---|---|
| `eaunet_v8_inference.py` | Everything needed for inference in one file (network, peak finding, `BloodCellInference`) |
| `EAUNet_v8_centres.pth` | Weights + counting settings (168 MB) |
| `example_usage.py` | `python example_usage.py smear.jpg` prints counts and writes an overlay |
| `test_results.json` | The numbers below |

Requirements: `torch`, `numpy`, `opencv-python` (already in the CBC_Integration environment).
Runs on CUDA, Apple MPS or CPU (picked automatically).

## Accuracy (count error per image, 8-fold test-time augmentation)

| Data | Images | RBC MAE | WBC MAE | Platelet MAE | RBC within 2 cells |
|---|---|---|---|---|---|
| TXL-PBC test split (all 4 sources) | 126 | **0.77** [0.57, 1.01] | 0.02 | 0.04 | 95.2% |
| BCCD images never used in training | 59 | 1.34 | 0.00 | 0.05 | 81.4% |

The model was trained on the TXL-PBC training split, which contains about 100 BCCD-derived images.
**CBC_Integration's `eval_metrics.py` scores models on its BCCD `train/` images, some of which this
model has seen**, so its score there will be optimistic. The second row above uses only BCCD images
it never saw.

## Interface (same as the other EAU-Net packages)

```python
predictor = BloodCellInference('EAUNet_v8_centres.pth')
result = predictor.predict(rgb)            # H x W x 3 uint8, RGB; use_tta=True by default
result['counts']    # {'RBC': n, 'WBC': n, 'Platelet': n}
result['mask']      # H x W uint8: 0 background, 1 RBC, 2 WBC, 3 platelet
result['centres']   # {'RBC': [(x, y), ...], ...}
```

Keep `use_tta=True`: the counting settings were tuned with test-time augmentation (about 0.3 s per
image on a laptop GPU, a few seconds on CPU).

## Adding it to CBC_Integration

Copy this folder next to the other packages, as `CBC_Integration/CBC-TXL-EAU-Net-v8/`. Then:

**Load by file path, not `from inference import ...`.** The other EAU-Net packages are all imported
as a module named `inference`; Python caches the first one, so in "Compare All" the second EAU-Net
silently runs the first one's code. This package uses a unique module name to stay out of that.

### 1. `model/web/app.py`

Next to the other EAU-Net paths:

```python
EAUNET_V8_DIR = (MODEL_DIR.parent / "CBC-TXL-EAU-Net-v8").resolve()
EAUNET_V8_WEIGHT = EAUNET_V8_DIR / "EAUNet_v8_centres.pth"
```

Add `"eaunet_v8"` to `MODEL_CHOICES`, and to `MODEL_LABELS`:

```python
    "eaunet_v8": "CBC-TXL-EAU-Net v8 (centres)",
```

A runner, next to `_run_eaunet_v6`:

```python
def _run_eaunet_v8(image_path: Path, save_vis_dir: Path, save_vis_filename: str) -> dict:
    """EAU-Net v8 + learned centres (CBC-TXL-EAU-Net-v8): class mask + one peak per cell."""
    import importlib.util
    import cv2
    import numpy as np

    cache = _run_eaunet_v8.__dict__
    if "predictor" not in cache:
        spec = importlib.util.spec_from_file_location(
            "eaunet_v8_inference", EAUNET_V8_DIR / "eaunet_v8_inference.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cache["predictor"] = mod.BloodCellInference(str(EAUNET_V8_WEIGHT))
    predictor = cache["predictor"]

    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise ValueError(f"Failed to read image: {image_path}")
    result = predictor.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    counts, mask = result["counts"], result["mask"]

    overlay = bgr.copy()
    for cid, colour in {1: (0, 0, 255), 2: (0, 255, 0), 3: (255, 0, 0)}.items():
        m = mask == cid
        overlay[m] = (0.6 * overlay[m] + 0.4 * np.array(colour)).astype("uint8")
    for pts in result["centres"].values():          # one white dot per counted cell
        for x, y in pts:
            cv2.circle(overlay, (int(x), int(y)), 4, (255, 255, 255), -1)
    save_vis_dir = Path(save_vis_dir)
    save_vis_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_vis_dir / save_vis_filename), overlay)

    return {
        "Image": str(image_path.name),
        "RBC": counts["RBC"],
        "WBC": counts["WBC"],
        "Platelets": counts["Platelet"],
        "Total": sum(counts.values()),
        "segmented": save_vis_filename,
    }
```

In `process_image`, add to the `required` dict:

```python
            "eaunet_v8": (EAUNET_V8_WEIGHT, f"CBC-TXL-EAU-Net v8 weights not found at {EAUNET_V8_WEIGHT}."),
```

and to the model loop, next to `elif key == "eaunet_v6_pbc":`:

```python
                elif key == "eaunet_v8":
                    rows = [_run_eaunet_v8(Path(path), cbc_vis_dir, vis_filename)]
```

### 2. `model/web/templates/cbc.html`

In the engine chips, before "Compare All":

```html
<label class="chip"><input type="radio" name="model" value="eaunet_v8"><span>CBC-TXL-EAU-Net v8</span></label>
```

In `MODEL_PALETTE`:

```javascript
        eaunet_v8: { border: '#e11d48', bgSoft: 'rgba(225,29,72,0.20)', dot: 'dot-eaunet-v8' },
```

and with the other dot styles in the `<style>` block:

```css
    .dot-eaunet-v8 { background: #e11d48; }
    .bar-legend .dot-eaunet-v8 { background: #e11d48; color: #e11d48; }
```

In `renderTechReport`, add `'eaunet_v8'` to the display order (otherwise the row is sorted to the top):

```javascript
        var order = ['gpmb', 'gpmb_watershed', 'yolo_base', 'eaunet', 'eaunet_v6_pbc', 'eaunet_v8', 'cbc_txlnet', 'cbc_pbc_maskrcnn'];
```

### 3. `model/eval_metrics.py` (to appear in the evaluation table)

```python
EAUNET_V8_DIR = PROJECT_DIR / "CBC-TXL-EAU-Net-v8"
EAUNET_V8_WEIGHTS = EAUNET_V8_DIR / "EAUNet_v8_centres.pth"


def eaunet_v8_count(image_paths: list[Path]):
    """EAU-Net v8 + learned centres. TTA always on: its counting settings were tuned with it."""
    import importlib.util
    import cv2
    spec = importlib.util.spec_from_file_location("eaunet_v8_inference", EAUNET_V8_DIR / "eaunet_v8_inference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    predictor = mod.BloodCellInference(str(EAUNET_V8_WEIGHTS))
    out = []
    for p in image_paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            out.append({n: 0 for n in CLASS_NAMES})
            continue
        cnt = predictor.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))["counts"]
        out.append({"RBC": cnt["RBC"], "WBC": cnt["WBC"], "Platelets": cnt["Platelet"]})
    return out
```

Add `"eaunet_v8": "CBC-TXL-EAU-Net v8 (centres)"` to `MODEL_LABELS`, the runner
`"eaunet_v8": lambda: eaunet_v8_count(images)` to `runners`, and a weights check:

```python
        if key == "eaunet_v8" and not EAUNET_V8_WEIGHTS.is_file():
            print(f"[eval] {key}: missing {EAUNET_V8_WEIGHTS} — skipping")
            continue
```

Then re-run `python eval_metrics.py` from `model/` to refresh the table in the web page.

**Existing bug to fix first:** `eval_metrics.py` lists `"cbc_pbc_maskrcnn": lambda: maskrcnn_count(images)`
but `maskrcnn_count` is not defined anywhere in the file, and `--skip` cannot skip it (it is not in
`MODEL_LABELS`). The script therefore stops with `NameError` before writing `eval_metrics.json`, for
every model. Until `maskrcnn_count` is written, this guard (next to the other weight checks) lets the
rest run:

```python
        if key == "cbc_pbc_maskrcnn" and "maskrcnn_count" not in globals():
            print(f"[eval] {key}: maskrcnn_count() is not defined in this file — skipping")
            continue
```

## Tested

On a local copy of CBC_Integration's `model/web/app.py`, `templates/cbc.html` and `eval_metrics.py`
with the edits above (7 Dec 2026): the engine chip appears, Analyze on a BCCD image returns counts and
the overlay, and `eval_metrics.py` adds the model's row to the Technical Report table. "Compare All"
was not tested, because the other models' weights were not part of the local copy.
