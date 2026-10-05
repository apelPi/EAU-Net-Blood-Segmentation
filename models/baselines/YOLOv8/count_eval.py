"""YOLOv8 detection baseline on TXL-PBC, scored with the same counting protocol as EAU-Net v8.

Counts = number of predicted boxes per class. The confidence threshold (per class) and the NMS IoU
threshold are tuned on val to minimise count MAE, then applied unchanged to test. Ground truth =
number of annotated boxes. Also reports detection mAP on test, so the mAP-vs-MAE contrast can be
shown on the same model.

    python -m models.baselines.YOLOv8.count_eval train --epochs 50
    python -m models.baselines.YOLOv8.count_eval eval --weights checkpoints/yolov8/train/weights/best.pt
"""
import argparse
import glob
import json
import os

import numpy as np

DATA_ROOT = 'data/TXL-PBC_Dataset/TXL-PBC'
OUT = 'checkpoints/yolov8'
TXL_TO_NAME = {0: 'WBC', 1: 'RBC', 2: 'Platelet'}
NAMES = ['RBC', 'WBC', 'Platelet']
CONF_GRID = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7]
IOU_GRID = [0.3, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9]


def write_yaml():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, 'txlpbc.yaml')
    root = os.path.abspath(DATA_ROOT).replace('\\', '/')
    with open(path, 'w') as f:
        f.write(f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                f"nc: 3\nnames: ['WBC', 'RBC', 'Platelet']\n")
    return path


def gt_counts(split):
    out = {}
    for lbl in glob.glob(os.path.join(DATA_ROOT, 'labels', split, '*.txt')):
        c = {n: 0 for n in NAMES}
        for line in open(lbl):
            parts = line.split()
            if len(parts) == 5 and int(parts[0]) in TXL_TO_NAME:
                c[TXL_TO_NAME[int(parts[0])]] += 1
        out[os.path.splitext(os.path.basename(lbl))[0]] = c
    return out


def predict_all(model, split, iou):
    """Raw detections (class, conf) per image at a very low conf, for one NMS IoU threshold."""
    imgs = sorted(glob.glob(os.path.join(DATA_ROOT, 'images', split, '*')))
    dets = {}
    for i in range(0, len(imgs), 16):
        for r in model.predict(imgs[i:i + 16], conf=min(CONF_GRID), iou=iou, max_det=1000, verbose=False):
            stem = os.path.splitext(os.path.basename(r.path))[0]
            dets[stem] = (r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy())
    return dets


def count_errors(dets, gt, conf):
    """conf: {name: threshold}. Returns {name: signed errors}."""
    errs = {n: [] for n in NAMES}
    for stem, (cls, cf) in dets.items():
        for k, name in TXL_TO_NAME.items():
            errs[name].append(int(((cls == k) & (cf >= conf[name])).sum()) - gt[stem][name])
    return {n: np.array(v) for n, v in errs.items()}


def evaluate(weights):
    from ultralytics import YOLO
    model = YOLO(weights)
    gt_val, gt_test = gt_counts('val'), gt_counts('test')

    # Tune NMS IoU + per-class confidence on val
    val_dets = {iou: predict_all(model, 'val', iou) for iou in IOU_GRID}
    sweep, best = {}, None
    for iou, dets in val_dets.items():
        conf = {}
        for n in NAMES:
            conf[n] = min(CONF_GRID, key=lambda c: np.abs(count_errors(dets, gt_val, {m: c for m in NAMES})[n]).mean())
        e = count_errors(dets, gt_val, conf)
        mae = {n: float(np.abs(e[n]).mean()) for n in NAMES}
        sweep[iou] = {'conf': conf, 'val_mae': mae}
        print(f"NMS IoU {iou:.2f} | conf {conf} | val MAE " + "  ".join(f"{n} {v:.3f}" for n, v in mae.items()))
        if best is None or sum(mae.values()) < sum(sweep[best]['val_mae'].values()):
            best = iou

    # Test with tuned settings, plus the default Ultralytics settings for reference
    res = {'tuned_on': 'val', 'nms_iou': best, 'conf': sweep[best]['conf'], 'val_sweep': sweep, 'test': {}}
    for tag, iou, conf in [('tuned', best, sweep[best]['conf']), ('default_conf0.25_iou0.7', 0.7, {n: 0.25 for n in NAMES})]:
        e = count_errors(predict_all(model, 'test', iou), gt_test, conf)
        res['test'][tag] = {n: {'count_mae': float(np.abs(e[n]).mean()), 'count_bias': float(e[n].mean())} for n in NAMES}
        print(f"TEST [{tag}] " + "  ".join(f"{n} MAE {v['count_mae']:.3f} (bias {v['count_bias']:+.3f})"
                                           for n, v in res['test'][tag].items()))

    m = model.val(data=write_yaml(), split='test', verbose=False, plots=False)
    res['test_map50'] = float(m.box.map50)
    res['test_map50_95'] = float(m.box.map)
    res['test_map50_per_class'] = {model.names[i]: float(v) for i, v in zip(m.box.ap_class_index, m.box.ap50)}
    print(f"TEST mAP50 {res['test_map50']:.4f}  mAP50-95 {res['test_map50_95']:.4f}  per class {res['test_map50_per_class']}")
    with open(os.path.join(OUT, 'eval_test.json'), 'w') as f:
        json.dump(res, f, indent=2)
    print(f"Saved -> {os.path.join(OUT, 'eval_test.json')}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['train', 'eval'])
    p.add_argument('--model', default='yolov8s.pt')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--weights', default=os.path.join(OUT, 'train', 'weights', 'best.pt'))
    a = p.parse_args()
    if a.mode == 'train':
        from ultralytics import YOLO
        YOLO(a.model).train(data=write_yaml(), epochs=a.epochs, imgsz=640, batch=a.batch, workers=2, seed=42,
                            project=os.path.abspath(OUT), name='train', exist_ok=True, plots=True, verbose=False)
    else:
        evaluate(a.weights)


if __name__ == '__main__':
    main()
