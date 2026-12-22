# Road-damage YOLO evaluation

Supporting methods exercise (not the industrial drawing-review line).

I evaluated a small YOLO11n detector on public road-damage images, focusing on per-class AP, confidence-threshold selection, and error analysis rather than reporting one aggregate score.

**Saved result:** mAP@50 **0.526** and mAP@50–95 **0.222** on **402 held-out images**. Manhole AP@50 was 0.731, compared with 0.476 for potholes and 0.371 for cracks.

**Split caveat:** that 0.526 run uses a random image split with seed 0 rather than a location/date split. The same held-out split is used for model selection and threshold tuning, so those threshold results are optimistic.

**Independent test split (later run):** train/val/test **1406 / 301 / 302**. Thresholds were chosen on validation only. Test mAP@50 **0.512** and mAP@50–95 **0.219** on **302** images. Manhole AP@50 was 0.738, pothole 0.48, crack 0.32.

[Benchmark report](BENCHMARK.md) · [Raw summary](results/summary.json) · [Independent test summary](results/independent_test_summary.json) · [Source notebook](notebooks/yolo-road-damage-honest-evaluation.ipynb) · [Independent test script](scripts/independent_test_eval.py) · [Public Kaggle notebook](https://www.kaggle.com/code/lyftium/yolo-road-damage-honest-evaluation) · [Public dataset](https://www.kaggle.com/datasets/lorenzoarcioni/road-damage-dataset-potholes-cracks-and-manholes)

## Reproduce

Open the public Kaggle notebook with GPU enabled and inspect the notebook before choosing **Run All**. It downloads the configured public dataset, pretrained YOLO weights, and Ultralytics packages. The notebook performs the image split, time-capped training, held-out evaluation, per-class threshold sweep, and writes `summary.json`.

The independent test split is a separate GPU run of [`scripts/independent_test_eval.py`](scripts/independent_test_eval.py). It uses a 70/15/15 image split with seed 0, selects the checkpoint and per-class thresholds on validation, and scores the test split once with those frozen thresholds. The measured output is [`results/independent_test_summary.json`](results/independent_test_summary.json).

Only the notebook, script, and measured JSON summaries are included here: no dataset images, copied labels, model weights, or image-drawing outputs are redistributed.

## Limits

The published 0.526 result is from the original 80/20 random image split. That split is not by location/date, and the same held-out images were used for model selection and threshold tuning. The later independent test split is also random by image, so it still does not test geographic or temporal generalization. Both training runs are short and time-capped, with one recorded run each. The small probe is a methods exercise on public road images, not a technical-drawing or production benchmark.
