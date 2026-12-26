"""Verify published aggregate metrics and split disjointness without installing torch."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    indep = json.loads((root / "results" / "independent_test_summary.json").read_text(encoding="utf-8"))

    counts = indep["split_counts"]
    assert counts == {"train": 1406, "val": 301, "test": 302}, counts
    assert sum(counts.values()) == indep["usable_images"] == 2009

    split_files = indep["split_files"]
    train_set = set(split_files["train"])
    val_set = set(split_files["val"])
    test_set = set(split_files["test"])
    assert len(train_set) == counts["train"]
    assert len(val_set) == counts["val"]
    assert len(test_set) == counts["test"]
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)

    test = indep["test"]
    assert test["images"] == 302
    assert test["mAP50"] == 0.512
    assert test["mAP50-95"] == 0.219
    assert test["per_class_AP50"] == {"pothole": 0.48, "crack": 0.32, "manhole": 0.738}
    assert test["thresholds_frozen_from_val"] == {"pothole": 0.25, "crack": 0.35, "manhole": 0.45}

    per_cls = test["at_val_thresholds"]
    assert sum(per_cls[c]["fn"] for c in ("pothole", "crack", "manhole")) == test["missed"] == 421
    assert sum(per_cls[c]["fp"] for c in ("pothole", "crack", "manhole")) == test["false_alarms"] == 238

    print(
        f"OK: independent test verified (n={test['images']}, mAP50={test['mAP50']}, "
        f"mAP50-95={test['mAP50-95']}, missed={test['missed']}, false_alarms={test['false_alarms']})"
    )


if __name__ == "__main__":
    main()
