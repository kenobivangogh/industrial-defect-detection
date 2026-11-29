# Model artifacts

This directory is intentionally kept free of untrained or placeholder checkpoints.

Train a model using `scripts/train_anomaly.py`. Anomalib stores checkpoints and run outputs under the configured output directory. Keep generated model artifacts out of Git unless their size and redistribution rights have been reviewed.

Supported v0.3 experiments:
- `patchcore`: feature memory-bank anomaly detection and localization.
- `efficientad`: student-teacher distillation anomaly detection.

Record the category, dataset release, model settings, package versions, hardware, and test metrics alongside every checkpoint.
