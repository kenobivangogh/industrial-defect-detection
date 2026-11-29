#!/usr/bin/env python3
"""Train, evaluate, and export an Anomalib model on one MVTec AD category.

The command performs a dataset integrity audit before importing the optional
Anomalib stack. It writes a run manifest so experiments are reproducible and
failed/incomplete runs are not mistaken for successful training results.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from defect_detection.anomaly.artifacts import export_prediction_batches
from defect_detection.anomaly.dataset import DatasetLayout


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Folder containing MVTec category folders")
    parser.add_argument("--category", default="metal_nut", help="MVTec AD category folder name")
    parser.add_argument("--model", choices=("patchcore", "efficientad"), default="patchcore")
    parser.add_argument("--output", type=Path, default=Path("results/anomaly"), help="Experiment output directory")
    parser.add_argument("--epochs", type=int, default=None, help="EfficientAD epochs (default: 200); PatchCore defaults to 1")
    parser.add_argument("--batch-size", type=int, default=None, help="Training batch size (EfficientAD defaults to 1)")
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--accelerator", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--devices", default="auto", help="Lightning device count/selection, e.g. auto or 1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-hashes", action="store_true", help="Skip exact train/test SHA-256 duplicate checks")
    parser.add_argument("--validate-only", action="store_true", help="Audit data and write a manifest without importing Anomalib")
    return parser.parse_args(argv)


def _jsonable(value: Any) -> Any:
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


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _seed_everything(seed: int, anomalib_seed: Any | None = None) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if anomalib_seed is not None:
        anomalib_seed(seed, workers=True)


def _device_count(value: str) -> str | int:
    if value == "auto":
        return value
    try:
        count = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--devices must be 'auto' or a positive integer") from exc
    if count < 1:
        raise argparse.ArgumentTypeError("--devices must be at least 1")
    return count


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    _device_count(args.devices)
    if args.epochs is not None and args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.batch_size is not None and args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.eval_batch_size < 1:
        raise ValueError("--eval-batch-size must be at least 1")

    root = args.data_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    layout = DatasetLayout(root, args.category)
    audit = layout.audit(check_hashes=not args.skip_hashes)
    output.mkdir(parents=True, exist_ok=True)
    audit_path = output / f"{args.category}_dataset_audit.json"
    _write_json(audit_path, audit)
    if not audit["valid"]:
        raise ValueError(f"Dataset integrity audit failed; inspect {audit_path}")

    epochs = args.epochs if args.epochs is not None else (200 if args.model == "efficientad" else 1)
    train_batch_size = args.batch_size if args.batch_size is not None else (1 if args.model == "efficientad" else 32)
    run_manifest: dict[str, Any] = {
        "status": "validated" if args.validate_only else "running",
        "started_at": _timestamp(),
        "model": args.model,
        "category": args.category,
        "dataset_root": str(root),
        "dataset_counts": audit["counts"],
        "dataset_audit": str(audit_path),
        "seed": args.seed,
        "epochs": epochs,
        "train_batch_size": train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "accelerator": args.accelerator,
        "devices": args.devices,
        "anomalib_version": None,
        "metrics": None,
        "prediction_artifacts": None,
        "checkpoints": [],
        "limitations": [
            "MVTec AD results are dataset/category-specific and do not establish production performance.",
            "The dataset is not bundled and must be obtained under its own license.",
        ],
    }
    manifest_path = output / "run_manifest.json"
    _write_json(manifest_path, run_manifest)
    if args.validate_only:
        print(f"Dataset audit passed. Manifest: {manifest_path}")
        return run_manifest

    try:
        import anomalib
        from anomalib.data import MVTecAD
        from anomalib.engine import Engine
        from anomalib.models import EfficientAd, Patchcore
        try:
            from lightning.pytorch import seed_everything
        except ImportError:
            seed_everything = None

        _seed_everything(args.seed, seed_everything)
        data_module = MVTecAD(
            root=str(root),
            category=args.category,
            train_batch_size=train_batch_size,
            eval_batch_size=args.eval_batch_size,
        )
        if args.model == "efficientad":
            model = EfficientAd()
        else:
            model = Patchcore(
                backbone="wide_resnet50_2",
                layers=["layer2", "layer3"],
                coreset_sampling_ratio=0.1,
                precision="float32",
            )

        engine = Engine(
            default_root_dir=str(output / "anomalib_runs"),
            max_epochs=epochs,
            accelerator=args.accelerator,
            devices=_device_count(args.devices),
        )
        run_manifest["anomalib_version"] = getattr(anomalib, "__version__", "unknown")
        run_manifest["model_configuration"] = (
            {"backbone": "wide_resnet50_2", "layers": ["layer2", "layer3"], "coreset_sampling_ratio": 0.1, "precision": "float32"}
            if args.model == "patchcore" else {"architecture": "EfficientAD default configuration"}
        )
        _write_json(manifest_path, run_manifest)

        print(f"Dataset audit passed: {audit['counts']}")
        print(f"Training {args.model} on {args.category}; epochs={epochs}, seed={args.seed}")
        engine.fit(model=model, datamodule=data_module)
        test_metrics = engine.test(model=model, datamodule=data_module)
        predictions = engine.predict(model=model, datamodule=data_module, return_predictions=True)
        prediction_summary = export_prediction_batches(predictions or [], output / "predictions")
        checkpoints = sorted(str(path.resolve()) for path in output.rglob("*.ckpt"))

        run_manifest.update({
            "status": "completed",
            "completed_at": _timestamp(),
            "metrics": _jsonable(test_metrics),
            "prediction_artifacts": prediction_summary,
            "checkpoints": checkpoints,
        })
        _write_json(manifest_path, run_manifest)
        metrics_path = output / f"{args.category}_{args.model}_metrics.json"
        _write_json(metrics_path, {
            "model": args.model,
            "category": args.category,
            "epochs": epochs,
            "dataset_counts": audit["counts"],
            "anomalib_test_metrics": test_metrics,
            "exported_prediction_metrics": prediction_summary.get("metrics"),
            "artifacts": prediction_summary,
            "run_manifest": str(manifest_path),
            "note": "Metrics are from this local run; they are not guaranteed production performance.",
        })
        print(f"Completed. Metrics: {metrics_path}")
        print(f"Run manifest: {manifest_path}")
        return run_manifest
    except Exception as exc:
        run_manifest.update({
            "status": "failed",
            "failed_at": _timestamp(),
            "error": f"{type(exc).__name__}: {exc}",
        })
        _write_json(manifest_path, run_manifest)
        raise


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run_experiment(args)
    except (FileNotFoundError, ValueError, ImportError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        if isinstance(exc, ImportError):
            print("Install the optional stack with: pip install -e '.[deep]'", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
