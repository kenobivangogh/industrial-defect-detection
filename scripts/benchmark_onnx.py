#!/usr/bin/env python3
"""Benchmark an exported ONNX model on a folder of images."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from defect_detection.anomaly.runtime_benchmark import benchmark_session, load_onnx_session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--provider", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("results/anomaly/onnx_latency.json"))
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"ONNX model not found: {args.model}")
    paths = sorted(p for p in args.images.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
    if not paths:
        parser.error(f"No images found under {args.images}")
    providers = {"auto": None, "cpu": ["CPUExecutionProvider"], "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"]}[args.provider]
    session = load_onnx_session(args.model, providers)
    result = benchmark_session(session, paths, (args.width, args.height), args.warmup, args.repeats)
    result.update({"model": str(args.model), "provider": session.get_providers(), "images_dir": str(args.images)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
