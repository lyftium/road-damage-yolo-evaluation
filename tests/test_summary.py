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
    assert f"**{S['mAP50']}**" in README
    assert f"**{S['mAP50-95']}**" in README
    assert f"**{S['val_images']} held-out images**" in README
    for cls in ("pothole", "crack", "manhole"):
        assert str(S["per_class_AP50"][cls]) in README


def test_benchmark_table_matches_summary():
    assert f"| Held-out images | {S['val_images']} |" in BENCH
    assert f"| mAP@50 | {S['mAP50']} |" in BENCH
    assert f"| mAP@50–95 | {S['mAP50-95']} |" in BENCH
    assert f"| {S['missed']} |" in BENCH and f"| {S['false_alarms']} |" in BENCH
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
