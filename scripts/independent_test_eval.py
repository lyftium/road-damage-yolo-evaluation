"""Independent train/val/test evaluation for the public road-damage set.

Thresholds are selected on validation only. Test is scored once with those
frozen thresholds. This is a new run; it does not replace the published
80/20 held-out summary.
"""
import glob
import json
import os
import random
import subprocess
import sys
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics"])

import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)

print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
print("cuda:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("GPU is required for this timed training run")

ann_matches = glob.glob("/kaggle/input/**/annotations_coco.json", recursive=True)
if not ann_matches:
    raise SystemExit("annotations_coco.json not found under /kaggle/input")
ann_path = ann_matches[0]
coco = json.load(open(ann_path))
img_root = Path(ann_path).parent / "images"
cats = sorted(coco["categories"], key=lambda c: c["id"])
names = [c["name"] for c in cats]
cid = {c["id"]: i for i, c in enumerate(cats)}
print(len(coco["images"]), "images,", len(coco["annotations"]), "boxes, classes:", names)

by_img = {}
for a in coco["annotations"]:
    by_img.setdefault(a["image_id"], []).append(a)
imgs = [im for im in coco["images"] if (img_root / Path(im["file_name"]).name).exists()]
random.Random(0).shuffle(imgs)
n = len(imgs)
n_train = int(0.70 * n)
n_val = int(0.15 * n)
split = {
    "train": imgs[:n_train],
    "val": imgs[n_train : n_train + n_val],
    "test": imgs[n_train + n_val :],
}
print({s: len(v) for s, v in split.items()}, "usable_images", n)

root = Path("/tmp/ds")
for s, ims in split.items():
    (root / s / "images").mkdir(parents=True, exist_ok=True)
    (root / s / "labels").mkdir(parents=True, exist_ok=True)
    for im in ims:
        fn = Path(im["file_name"]).name
        W, H = im["width"], im["height"]
        dest = root / s / "images" / fn
        if not dest.exists():
            os.symlink(img_root / fn, dest)
        lines = [
            f"{cid[a['category_id']]} {(a['bbox'][0] + a['bbox'][2] / 2) / W:.6f} {(a['bbox'][1] + a['bbox'][3] / 2) / H:.6f} {a['bbox'][2] / W:.6f} {a['bbox'][3] / H:.6f}"
            for a in by_img.get(im["id"], [])
            if a["bbox"][2] > 0 and a["bbox"][3] > 0
        ]
        (root / s / "labels" / (Path(fn).stem + ".txt")).write_text("\n".join(lines))

(root / "data.yaml").write_text(
    f"path: {root}\ntrain: train/images\nval: val/images\ntest: test/images\nnames: {names}\n"
)

model = YOLO("yolo11n.pt")
model.train(
    data=str(root / "data.yaml"),
    epochs=60,
    time=0.33,
    imgsz=640,
    batch=16,
    seed=0,
    patience=15,
    project="/tmp/runs",
    name="rd",
    exist_ok=True,
    verbose=False,
    plots=False,
)
best = YOLO("/tmp/runs/rd/weights/best.pt")


def eval_map(split_name):
    m = best.val(
        data=str(root / "data.yaml"),
        split=split_name,
        imgsz=640,
        conf=0.001,
        iou=0.6,
        plots=False,
        project="/tmp/runs",
        name=f"map_{split_name}",
        exist_ok=True,
        verbose=False,
    )
    per = {
        names[i]: round(float(ap), 3)
        for i, ap in zip(m.box.ap_class_index, m.box.ap50)
    }
    return {
        "images": len(split[split_name]),
        "mAP50": round(float(m.box.map50), 3),
        "mAP50-95": round(float(m.box.map), 3),
        "per_class_AP50": per,
    }


def load_gt(p):
    t = Path(p).read_text().split("\n") if Path(p).exists() else []
    return np.array([[float(v) for v in l.split()] for l in t if l.strip()]).reshape(-1, 5)


def xywh2xyxy(b):
    return np.c_[b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2]


def iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), 2)
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None] - inter + 1e-9)


def collect_preds(split_name):
    img_paths = sorted((root / split_name / "images").iterdir())
    recs = []
    gts = {}
    for r in best.predict([str(p) for p in img_paths], conf=0.01, imgsz=640, verbose=False, stream=True):
        k = Path(r.path).stem
        g = load_gt(root / split_name / "labels" / f"{k}.txt")
        gts[k] = g
        pb = r.boxes.xywhn.cpu().numpy()
        pc = r.boxes.conf.cpu().numpy()
        pcls = r.boxes.cls.cpu().numpy().astype(int)
        used = np.zeros(len(g), bool)
        I = iou(xywh2xyxy(pb), xywh2xyxy(g[:, 1:])) if len(g) and len(pb) else np.zeros((len(pb), len(g)))
        for i in np.argsort(-pc):
            cand = [(I[i, j], j) for j in range(len(g)) if not used[j] and int(g[j, 0]) == pcls[i] and I[i, j] >= 0.5]
            tp = bool(cand)
            if tp:
                used[max(cand)[1]] = True
            recs.append((k, int(pcls[i]), float(pc[i]), tp))
    return recs, gts, img_paths


def sweep_best_f1(recs, gts):
    n_gt = {}
    for g in gts.values():
        for row in g:
            c = int(row[0])
            n_gt[c] = n_gt.get(c, 0) + 1
    ths = np.round(np.arange(0.05, 0.91, 0.05), 2)
    bestthr = {}
    for c, name in enumerate(names):
        best_row = None
        for t in ths:
            s = [r for r in recs if r[1] == c and r[2] >= t]
            tp = sum(1 for r in s if r[3])
            pr = tp / max(len(s), 1)
            rc = tp / max(n_gt.get(c, 0), 1)
            f1 = 2 * pr * rc / max(pr + rc, 1e-9)
            row = {"thr": float(t), "f1": round(float(f1), 3), "precision": round(float(pr), 3), "recall": round(float(rc), 3)}
            if best_row is None or row["f1"] > best_row["f1"]:
                best_row = row
        bestthr[name] = best_row
    return bestthr


def score_at_thresholds(recs, gts, thresholds):
    thr_c = {names.index(c): thresholds[c]["thr"] for c in names}
    kept = [r for r in recs if r[2] >= thr_c.get(r[1], 1)]
    missed = 0
    false_alarms = 0
    per = {}
    for c, name in enumerate(names):
        gt_n = sum(int((g[:, 0] == c).sum()) if len(g) else 0 for g in gts.values())
        s = [r for r in kept if r[1] == c]
        tp = sum(1 for r in s if r[3])
        fp = len(s) - tp
        fn = gt_n - tp
        pr = tp / max(len(s), 1)
        rc = tp / max(gt_n, 1)
        f1 = 2 * pr * rc / max(pr + rc, 1e-9)
        per[name] = {
            "thr": thresholds[name]["thr"],
            "f1": round(float(f1), 3),
            "precision": round(float(pr), 3),
            "recall": round(float(rc), 3),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
        }
        missed += fn
        false_alarms += fp
    return per, int(missed), int(false_alarms)


val_map = eval_map("val")
print("VAL_MAP", json.dumps(val_map))
val_recs, val_gts, val_imgs = collect_preds("val")
val_best = sweep_best_f1(val_recs, val_gts)
print("VAL_THRESHOLDS", json.dumps(val_best))
val_at_thr, val_missed, val_fp = score_at_thresholds(val_recs, val_gts, val_best)

test_map = eval_map("test")
print("TEST_MAP", json.dumps(test_map))
test_recs, test_gts, test_imgs = collect_preds("test")
test_at_thr, test_missed, test_fp = score_at_thresholds(test_recs, test_gts, val_best)
print("TEST_AT_VAL_THR", json.dumps(test_at_thr), "missed", test_missed, "fp", test_fp)

summary = {
    "protocol": "independent_train_val_test",
    "note": "New run. Thresholds selected on val only; test scored once with those frozen thresholds. Does not replace the published 80/20 held-out summary.",
    "seed": 0,
    "split_rule": "random by image after shuffle with seed 0; 70/15/15 train/val/test",
    "usable_images": n,
    "split_counts": {s: len(v) for s, v in split.items()},
    "hardware": torch.cuda.get_device_name(0),
    "ultralytics": ultralytics.__version__,
    "torch": torch.__version__,
    "train": {
        "model": "yolo11n.pt",
        "imgsz": 640,
        "batch": 16,
        "epochs_max": 60,
        "time_hours": 0.33,
        "patience": 15,
        "seed": 0,
        "checkpoint_selection": "best.pt on val during training",
    },
    "val": {
        **val_map,
        "best_f1_threshold": val_best,
        "at_best_f1_thresholds": val_at_thr,
        "missed": val_missed,
        "false_alarms": val_fp,
    },
    "test": {
        **test_map,
        "thresholds_frozen_from_val": {c: val_best[c]["thr"] for c in names},
        "at_val_thresholds": test_at_thr,
        "missed": test_missed,
        "false_alarms": test_fp,
    },
    "split_files": {
        s: [Path(im["file_name"]).name for im in ims] for s, ims in split.items()
    },
}
out_path = OUT / "independent_test_summary.json"
json.dump(summary, open(out_path, "w"), indent=2)
print(json.dumps({k: summary[k] for k in summary if k != "split_files"}, indent=2))
print("WROTE", out_path)
