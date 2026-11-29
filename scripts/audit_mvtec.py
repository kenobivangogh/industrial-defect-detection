#!/usr/bin/env python3
"""Run an integrity audit on one locally downloaded MVTec AD category."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from defect_detection.anomaly.dataset import DatasetLayout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path, help="Directory containing category folders")
    parser.add_argument("--category", default="metal_nut")
    parser.add_argument("--skip-hashes", action="store_true", help="Skip exact duplicate detection")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()

    layout = DatasetLayout(args.data_root.expanduser().resolve(), args.category)
    report = layout.audit(check_hashes=not args.skip_hashes)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Audit report saved: {args.output}")
    return 0 if report["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
