#!/usr/bin/env python3
"""Compare local PatchCore/EfficientAD JSON reports without mixing categories."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path, help="One or more *_metrics.json files")
    parser.add_argument("--output", type=Path, default=Path("results/anomaly/model_comparison.json"))
    args = parser.parse_args()
    loaded = [json.loads(path.read_text(encoding="utf-8")) for path in args.reports]
    categories = {item.get("category") for item in loaded}
    if len(categories) > 1:
        raise SystemExit(f"Cannot compare different categories: {sorted(categories)}")
    rows = []
    for item in loaded:
        rows.append({
            "model": item.get("model"), "category": item.get("category"),
            "anomalib_test_metrics": item.get("anomalib_test_metrics"),
            "exported_prediction_metrics": item.get("exported_prediction_metrics"),
        })
    result = {"category": next(iter(categories), None), "runs": rows,
              "warning": "Compare only runs with the same dataset release, category, split, preprocessing, and evaluation settings."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
