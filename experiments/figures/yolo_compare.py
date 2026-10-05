"""YOLOv8 vs EAU-Net v8: paired bootstrap on per-image RBC count errors, error vs crowding, and a figure.

    python -m experiments.figures.yolo_compare
"""
import glob
import json
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import models.baselines.YOLOv8.count_eval as ce

OUT = 'docs/figures'


def main():
    from ultralytics import YOLO
    yres = json.load(open('checkpoints/yolov8/eval_test.json'))
    model = YOLO('checkpoints/yolov8/train/weights/best.pt')
    gt = ce.gt_counts('test')
    imgs = sorted(glob.glob(os.path.join(ce.DATA_ROOT, 'images', 'test', '*')))
    stems = [os.path.splitext(os.path.basename(p))[0] for p in imgs]

    dets = ce.predict_all(model, 'test', yres['nms_iou'])
    y_err = ce.count_errors({s: dets[s] for s in stems}, gt, yres['conf'])['RBC']
    v = json.load(open('checkpoints/v8/eval_test_final_ci.json'))
    e_err = np.array(v['classes']['RBC']['per_image_error'])   # same sorted test order
    n_gt = np.array([gt[s]['RBC'] for s in stems])

    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(stems), (5000, len(stems)))
    diff = np.abs(y_err)[idx].mean(1) - np.abs(e_err)[idx].mean(1)
    dense = n_gt >= np.percentile(n_gt, 75)
    out = {
        'yolo_rbc_mae': float(np.abs(y_err).mean()),
        'eaunet_rbc_mae': float(np.abs(e_err).mean()),
        'diff_yolo_minus_eaunet': float(diff.mean()),
        'diff_ci95': [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
        'p_eaunet_not_better': float((diff <= 0).mean()),
        'dense_quartile_threshold': float(np.percentile(n_gt, 75)),
        'dense_yolo_mae': float(np.abs(y_err[dense]).mean()), 'dense_eaunet_mae': float(np.abs(e_err[dense]).mean()),
        'dense_yolo_bias': float(y_err[dense].mean()), 'dense_eaunet_bias': float(e_err[dense].mean()),
        'n_dense': int(dense.sum()),
    }
    print(json.dumps(out, indent=2))
    json.dump(out, open('checkpoints/yolov8/paired_vs_eaunet.json', 'w'), indent=2)

    # Figure: YOLO boxes (tuned) on the image with the largest |YOLO error| among dense images
    k = int(np.argmax(np.where(dense, np.abs(y_err), -1)))
    r = model.predict(imgs[k], conf=min(ce.CONF_GRID), iou=yres['nms_iou'], max_det=1000, verbose=False)[0]
    img = cv2.cvtColor(cv2.imread(imgs[k]), cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    for ax, (tag, show_gt) in zip(axes, [('Annotated boxes', True), ('YOLOv8s (val-tuned)', False)]):
        im = img.copy()
        if show_gt:
            H, W = im.shape[:2]
            for line in open(os.path.join(ce.DATA_ROOT, 'labels', 'test', stems[k] + '.txt')):
                c, xc, yc, w, h = map(float, line.split())
                if int(c) == 1:
                    cv2.rectangle(im, (int((xc - w / 2) * W), int((yc - h / 2) * H)), (int((xc + w / 2) * W), int((yc + h / 2) * H)), (220, 50, 50), 2)
            n = gt[stems[k]]['RBC']
        else:
            keep = (r.boxes.cls.cpu().numpy() == 1) & (r.boxes.conf.cpu().numpy() >= yres['conf']['RBC'])
            for b in r.boxes.xyxy.cpu().numpy()[keep]:
                cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (40, 90, 230), 2)
            n = int(keep.sum())
        ax.imshow(im); ax.set_title(f'{tag}: {n} RBCs'); ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'yolo_dense_example.png'), dpi=130)
    print('figure ->', os.path.join(OUT, 'yolo_dense_example.png'), '| EAU-Net error on this image:', int(e_err[k]))


if __name__ == '__main__':
    main()
