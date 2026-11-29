#!/usr/bin/env python3
"""Train, evaluate, and export an Anomalib model on one MVTec AD category."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from defect_detection.anomaly.artifacts import export_prediction_batches
from defect_detection.anomaly.dataset import DatasetLayout


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Folder containing MVTec category folders")
    parser.add_argument("--category", default="metal_nut")
    parser.add_argument("--model", choices=("patchcore", "efficientad"), default="patchcore")
    parser.add_argument("--output", type=Path, default=Path("results/anomaly"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--devices", default="auto", help="Lightning device selection, e.g. auto, 1, cpu")
    return parser.parse_args()


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, RuntimeError):
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def main() -> None:
    args = parse_args()
    layout = DatasetLayout(args.data_root.expanduser().resolve(), args.category)
    counts = layout.validate()
    try:
        from anomalib.data import MVTecAD
        from anomalib.engine import Engine
        from anomalib.models import EfficientAd, Patchcore
    except ImportError as exc:
        raise SystemExit("Deep-learning dependencies missing. Install with: pip install -e '.[deep]'") from exc

    args.output.mkdir(parents=True, exist_ok=True)
    data_kwargs = {"root": str(layout.root), "category": args.category}
    if args.model == "efficientad":
        data_kwargs["train_batch_size"] = args.batch_size or 1
        model = EfficientAd()
        epochs = args.epochs or 200
    else:
        model = Patchcore(backbone="wide_resnet50_2", layers=["layer2", "layer3"], coreset_sampling_ratio=0.1)
        epochs = args.epochs or 1

    datamodule = MVTecAD(**data_kwargs)
    engine = Engine(default_root_dir=str(args.output), max_epochs=epochs, devices=args.devices)
    print(f"Dataset: {layout.root} | category={args.category} | counts={counts}")
    print(f"Training {args.model} for {epochs} epoch(s)")
    engine.fit(model=model, datamodule=datamodule)
    test_metrics = engine.test(model=model, datamodule=datamodule)
    print("Exporting per-image anomaly maps and overlays...")
    predictions = engine.predict(model=model, datamodule=datamodule)
    artifact_summary = export_prediction_batches(predictions or [], args.output / "predictions")
    report = {
        "model": args.model, "category": args.category, "epochs": epochs,
        "dataset_counts": counts, "anomalib_test_metrics": _jsonable(test_metrics),
        "exported_prediction_metrics": artifact_summary.get("metrics"),
        "artifacts": artifact_summary, "dataset": "MVTec AD",
        "note": "Metrics are from this local run; they are not guaranteed production performance.",
    }
    report_path = args.output / f"{args.category}_{args.model}_metrics.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Evaluation report: {report_path}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
