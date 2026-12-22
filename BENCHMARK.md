# Road-damage object-detection benchmark

## Published 80/20 held-out run

### Method

| Axis | Recorded condition |
|---|---|
| Model | COCO-pretrained YOLO11n |
| Data | public Road Damage Dataset: Potholes, Cracks and Manholes, COCO annotations |
| Split | 80/20 by image after shuffling with seed 0 |
| Training | 640 px, batch 16, maximum 60 epochs, patience 15, time cap 0.33 hours |
| Hardware/logged libraries | Tesla T4; Ultralytics 8.4.194; torch 2.11.0+cu128 |
| AP evaluation | 640 px, confidence 0.001, IoU 0.6 |
| Threshold sweep | 0.05–0.90 in increments of 0.05; same-class greedy confidence matching at IoU ≥ 0.5 |

The experiment code and exact Kaggle command sequence are in [`notebooks/yolo-road-damage-honest-evaluation.ipynb`](notebooks/yolo-road-damage-honest-evaluation.ipynb). To reproduce, use **Run All** in the public [Kaggle notebook](https://www.kaggle.com/code/lyftium/yolo-road-damage-honest-evaluation) after enabling GPU and reviewing its package/model downloads. The notebook writes the raw [`summary.json`](results/summary.json).

### Measured results

| Metric | Result |
|---|---:|
| Held-out images | 402 |
| mAP@50 | 0.526 |
| mAP@50–95 | 0.222 |
| Missed boxes at selected best-F1 thresholds | 564 |
| False alarms at selected best-F1 thresholds | 296 |

| Class | AP@50 | Best-F1 threshold | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Crack | 0.371 | 0.35 | 0.404 | 0.506 | 0.336 |
| Manhole | 0.731 | 0.45 | 0.727 | 0.820 | 0.653 |
| Pothole | 0.476 | 0.25 | 0.483 | 0.541 | 0.435 |

All values are from `results/summary.json` at three-decimal recorded precision. Class F1 values are shown separately; the file contains no macro-F1 field, so none is claimed.

### Interpretation

The same model behaves differently across classes: manholes score highest on AP and cracks lowest. A single confidence threshold is not optimal for all three. Error counts are evaluated at each class's best validation-F1 threshold, not at Ultralytics's default threshold.

### Limitations of the published 0.526 run

One recorded run in the raw summary; short time-capped training; no confidence intervals. The held-out split is used for both model selection and threshold tuning, so these are optimistic validation results. Random image splitting may permit near-duplicate frames across train and validation; it does not test geographic or temporal generalization. Exact rerun behavior can differ with time-capped GPU training and unpinned package installation. The complete dataset and model artifacts are not redistributed.

## Independent train/val/test run

A later GPU run used a separate 70/15/15 split. Checkpoint selection and the per-class threshold sweep used validation only. Test was scored once with those frozen validation thresholds. This run does not replace the published 0.526 summary.

### Method

| Axis | Recorded condition |
|---|---|
| Model | COCO-pretrained YOLO11n |
| Data | same public Road Damage Dataset, 2009 usable images |
| Split | 70/15/15 by image after shuffling with seed 0: 1406 train / 301 val / 302 test |
| Training | 640 px, batch 16, maximum 60 epochs, patience 15, time cap 0.33 hours |
| Hardware/logged libraries | Tesla T4; Ultralytics 8.4.254; torch 2.11.0+cu130 |
| Checkpoint | `best.pt` selected on validation during training |
| AP evaluation | 640 px, confidence 0.001, IoU 0.6 |
| Threshold sweep | validation only; 0.05–0.90 in increments of 0.05; same-class greedy matching at IoU ≥ 0.5 |
| Test scoring | mAP on test; F1 / precision / recall / error counts at the frozen validation thresholds |

The script that produced the saved artefact is [`scripts/independent_test_eval.py`](scripts/independent_test_eval.py). The measured output is [`results/independent_test_summary.json`](results/independent_test_summary.json). Split filenames are stored in that JSON; images and labels are not redistributed.

### Validation (threshold selection)

| Metric | Result |
|---|---:|
| Validation images | 301 |
| mAP@50 | 0.559 |
| mAP@50–95 | 0.244 |
| Missed boxes at selected best-F1 thresholds | 364 |
| False alarms at selected best-F1 thresholds | 184 |

| Class | AP@50 | Best-F1 threshold | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Crack | 0.409 | 0.35 | 0.467 | 0.581 | 0.390 |
| Manhole | 0.744 | 0.45 | 0.742 | 0.828 | 0.672 |
| Pothole | 0.522 | 0.25 | 0.564 | 0.624 | 0.515 |

### Test (independent; thresholds frozen from validation)

| Metric | Result |
|---|---:|
| Test images | 302 |
| mAP@50 | 0.512 |
| mAP@50–95 | 0.219 |
| Missed boxes at frozen validation thresholds | 421 |
| False alarms at frozen validation thresholds | 238 |

| Class | AP@50 | Frozen threshold | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Crack | 0.320 | 0.35 | 0.387 | 0.466 | 0.331 |
| Manhole | 0.738 | 0.45 | 0.721 | 0.779 | 0.671 |
| Pothole | 0.480 | 0.25 | 0.514 | 0.596 | 0.452 |

Values are from `results/independent_test_summary.json`. JSON records `0.48` and `0.32` for pothole and crack AP@50; the table shows the same quantities at three decimals.

### Limitations of the independent test run

One recorded run; short time-capped training; no confidence intervals. The split is still random by image, not by location or date, so near-duplicate frames can still leak across train, validation, and test. Exact rerun numbers can differ with time-capped GPU training and unpinned packages.
