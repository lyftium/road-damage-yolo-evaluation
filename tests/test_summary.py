"""The figures quoted in README.md and BENCHMARK.md must come from results/summary.json.

No GPU, no dataset, no model download: this only checks the published artifacts.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = json.loads((ROOT / "results" / "summary.json").read_text())
README = (ROOT / "README.md").read_text()
BENCH = (ROOT / "BENCHMARK.md").read_text()


def test_headline_figures_match_summary():
    # Use consistent three-decimal formatting to match documented precision
    assert f"**{S['mAP50']:.3f}**" in README
    assert f"**{S['mAP50-95']:.3f}**" in README
    assert f"**{S['val_images']} held-out images**" in README
    for cls in ("pothole", "crack", "manhole"):
        value = S["per_class_AP50"][cls]
        value_str = f"{value:.3f}"
        singular = cls.capitalize()
        plural = f"{cls}s"
        # Tie each per-class AP value to its class label in README:
        # accept either "Manhole AP@50 was 0.731" or "0.476 for potholes" style phrasings.
        assert (
            f"{singular} AP@50 was {value_str}" in README
            or f"{value_str} for {plural}" in README
        ), f"Per-class AP@50 for {cls} not found with correct label"


def test_benchmark_table_matches_summary():
    assert f"| Held-out images | {S['val_images']} |" in BENCH
    # Headline metrics use three-decimal formatting in the table
    assert f"| mAP@50 | {S['mAP50']:.3f} |" in BENCH
    assert f"| mAP@50–95 | {S['mAP50-95']:.3f} |" in BENCH
    # Tie the counts to their specific row labels to prevent swapped values passing
    assert (
        f"| Missed boxes at selected best-F1 thresholds | {S['missed']} |" in BENCH
    )
    assert (
        f"| False alarms at selected best-F1 thresholds | {S['false_alarms']} |"
        in BENCH
    )
    for cls, row in S["best_f1_threshold"].items():
        ap = S["per_class_AP50"][cls]
        cells = [
            f"{ap:.3f}",
            f"{row['thr']:.2f}",
            f"{row['f1']:.3f}",
            f"{row['precision']:.3f}",
            f"{row['recall']:.3f}",
        ]
        line = f"| {cls.capitalize()} | " + " | ".join(cells) + " |"
        assert line in BENCH, line


def test_source_notebook_is_valid_json():
    nb = json.loads(
        (ROOT / "notebooks" / "yolo-road-damage-honest-evaluation.ipynb").read_text()
    )
    assert nb["cells"], "notebook has no cells"
