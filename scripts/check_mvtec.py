#!/usr/bin/env python3
"""Check that a local MVTec AD category has the expected folder structure."""
import argparse
import json
from pathlib import Path

from defect_detection.anomaly.dataset import DatasetLayout

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("data_root", type=Path)
parser.add_argument("--category", default="metal_nut")
args = parser.parse_args()
layout = DatasetLayout(args.data_root.expanduser().resolve(), args.category)
print(json.dumps({"category": args.category, "counts": layout.validate()}, indent=2))
