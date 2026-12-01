# Industrial Defect Detection

A portfolio-grade industrial inspection project combining **classical computer vision** with an optional **deep-learning anomaly-detection pipeline**. The project preserves the original flange and bolt/nut coursework while adding reproducible PatchCore and EfficientAD experiments through Anomalib.

## v0.6 capabilities

### Dataset quality gate (new)
- Deep audit of local MVTec category folders before training.
- Image readability checks, defect-mask coverage and image/mask dimension validation.
- Exact SHA-256 train/test duplicate detection to flag potential split leakage.
- Machine-readable JSON audit report and non-zero exit status when integrity errors are found.

## v0.5 capabilities

### Classical inspection (retained)
- Flange hole counting with configurable Hough Circle Transform parameters.
- Bolt/nut template matching with non-maximum suppression.
- Input validation, JSON reports, and a Streamlit flange demo.

### Deep anomaly detection (new, optional)
- MVTec AD category layout validation (normal-only training split + mixed test split).
- PatchCore training and test evaluation.
- EfficientAD training and test evaluation.
- Export of local evaluation metrics to JSON.
- Per-image anomaly maps (`.npy` + PNG), source-image overlays, and ground-truth mask exports.
- Image-level AUROC and pixel-level AUROC / precision / recall / F1 when ground-truth masks are available.
- Unified Streamlit dashboard for classical flange inspection and deep-model result exploration.
- ONNX Runtime latency benchmark for exported models, including mean/median/p95 latency and estimated FPS.
- Explicit execution-provider reporting (CPU/CUDA) and reproducible benchmark metadata.

> The deep-learning pipeline is implemented as a reproducible experiment runner. A model is **not** claimed to be trained until you run it on a locally obtained dataset and retain the resulting metrics/checkpoint. No external benchmark scores are presented as this project's own results.

## Quick start: classical CV

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev,app]"
pytest
PYTHONPATH=src python scripts/benchmark_flange.py
streamlit run app/dashboard.py
```

## Deep-learning setup

Use a separate environment if you want to keep the classical CV installation lightweight. Install a PyTorch build suitable for your CPU/GPU first, then install the optional Anomalib integration:

```bash
pip install -e ".[deep,dev,app,onnx]"
```

### Dataset setup

1. Obtain MVTec AD from the [official MVTec dataset page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad).
2. Read and comply with the dataset's **CC BY-NC-SA 4.0** terms. In particular, the dataset is not licensed for commercial use.
3. Extract it so that the selected category is directly below the dataset root:

```text
datasets/MVTecAD/
└── metal_nut/
    ├── train/good/
    ├── test/good/
    ├── test/<defect_type>/
    └── ground_truth/<defect_type>/
```

4. Run the structural check and the v0.6 integrity audit before training:

```bash
PYTHONPATH=src python scripts/check_mvtec.py datasets/MVTecAD --category metal_nut
PYTHONPATH=src python scripts/audit_mvtec.py datasets/MVTecAD \
  --category metal_nut \
  --output results/anomaly/metal_nut_dataset_audit.json
```

The audit checks that defect images have matching masks, masks have the same dimensions as their source images, files are readable, and no byte-identical image appears in both the normal training split and test split. Exact duplicate checking can be skipped with `--skip-hashes` for a faster preliminary scan. Resolve all reported errors before training.

### Train and evaluate PatchCore

```bash
PYTHONPATH=src python scripts/train_anomaly.py \
  --data-root datasets/MVTecAD \
  --category metal_nut \
  --model patchcore \
  --output results/anomaly/patchcore
```

### Train and evaluate EfficientAD

```bash
PYTHONPATH=src python scripts/train_anomaly.py \
  --data-root datasets/MVTecAD \
  --category metal_nut \
  --model efficientad \
  --epochs 200 \
  --batch-size 1 \
  --output results/anomaly/efficientad
```

EfficientAD is more compute-intensive than the PatchCore one-pass memory-bank setup. Start with PatchCore to validate the environment and data path. Training duration depends on hardware.


### ONNX inference benchmark (v0.5)

The project includes a generic ONNX Runtime benchmark. It does not automatically convert Anomalib checkpoints to ONNX: export the trained model using a compatible export path first, then benchmark the resulting `.onnx` file. The benchmark uses the first model input, converts BGR images to RGB float32 NCHW in [0, 1], and times `session.run` only (preprocessing is excluded). Confirm that this input contract matches the exported model before interpreting results.

```bash
PYTHONPATH=src python scripts/benchmark_onnx.py \
  --model exports/model.onnx \
  --images datasets/MVTecAD/metal_nut/test \
  --provider auto \
  --width 256 --height 256 \
  --warmup 10 --repeats 20 \
  --output results/anomaly/onnx_latency.json
```

For a fair performance report, record the CPU/GPU model, driver, ONNX Runtime version, provider, input resolution, and thread configuration. The reported FPS is model-session throughput for a single image, not a complete camera-to-actuator industrial cycle time.

## Evaluation and interpretation

Anomalib's test pipeline reports model metrics for the selected category. The experiment runner stores the returned metrics in a JSON report and exports per-image predictions under `predictions/`. When comparing methods, keep the same category, dataset version, image resolution, and evaluation split. Do not compare results from different categories as if they were a controlled model comparison.

The included `overlay_anomaly_map` helper can blend a predicted anomaly map with an input BGR image for qualitative inspection. A heatmap is a localization aid, not proof that every highlighted pixel is defective.

## Dataset and licensing notes

MVTec AD contains more than 5,000 high-resolution images across 15 object/texture categories, with defect-free training images, test anomalies, and pixel-level annotations. The official license is CC BY-NC-SA 4.0 and explicitly excludes commercial use. Do not redistribute the dataset in this repository or include its images in project ZIPs. This portfolio project contains only the original coursework samples and code.

The original flange coursework images are separate from MVTec AD and are not sufficient to train or validate a general-purpose deep anomaly detector. Do not mix their results with MVTec benchmark results.

## Project structure

```text
src/defect_detection/
├── anomaly/        # MVTec integrity audit and anomaly-map utilities
├── classical/      # flange inspection and bolt/nut matching
├── preprocessing/  # image filters
└── reporting/      # JSON inspection reports
scripts/
├── audit_mvtec.py
├── benchmark_flange.py
├── check_mvtec.py
├── inspect_flange.py
└── train_anomaly.py
```

## v0.6 outputs and limitations

- v0.6 adds a dataset integrity audit; v0.5 retains v0.4 exports of per-image anomaly maps, optional overlays, and ground-truth masks, and adds ONNX inference timing. The dashboard can browse these outputs after a local training run.
- Image-level AUROC and pixel-level AUROC / precision / recall / F1 are calculated when the prediction batches include labels and masks. Pixel metrics require valid masks and matching map dimensions.
- PatchCore and EfficientAD have not been pre-trained in this repository. Run both on the same category, split, and hardware before making a fair comparison.
- The coursework flange images still need a larger, carefully labeled, part-specific dataset before a deep model can be validated for flange inspection.
- The deep-learning and ONNX Runtime environments were not installed in the build environment; tests cover utility behavior with a fake inference session, not a completed model training or ONNX deployment run.
- Production deployment additionally requires camera/lighting calibration, representative data, acceptance thresholds, latency testing, and monitoring.

## v0.6 workflow

After training, inspect `results/anomaly/predictions/predictions.csv`, `anomaly_maps/`, `overlays/`, `ground_truth_masks/`, and `artifact_summary.json`. Launch the unified UI with `streamlit run app/dashboard.py` and point it at the prediction folder. Compare local model reports (same category only) with `python scripts/compare_runs.py results/anomaly/metal_nut_patchcore_metrics.json results/anomaly/metal_nut_efficientad_metrics.json`.

## Lineage

- `legacy/flange.py`: original Hough-circle flange exercise.
- `legacy/bolts_nuts.py`: original template-matching exercise.

## References

- Bergmann, P., Fauser, M., Sattlegger, D., & Steger, C. (2019). *MVTec AD—A comprehensive real-world dataset for unsupervised anomaly detection*. CVPR.
- [MVTec AD official dataset and license](https://www.mvtec.com/research-teaching/datasets/mvtec-ad).
- [Anomalib documentation: PatchCore](https://anomalib.readthedocs.io/en/stable/markdown/guides/reference/models/image/patchcore.html).
- [Anomalib documentation: EfficientAD](https://anomalib.readthedocs.io/en/stable/markdown/guides/reference/models/image/efficient_ad.html).

## License

Choose a license only after confirming the rights to the original coursework source code and bundled images. MVTec AD data is not included and remains subject to its own license.


## v0.6 validation notes

The dataset audit is a pre-training quality gate, not a model-quality evaluation. Exact SHA-256 matching catches byte-identical duplicates only; it does not detect resized, recompressed, or near-duplicate images. The audit was tested on synthetic fixtures in the development environment. A full MVTec category audit and PatchCore/EfficientAD training must be run locally against the separately downloaded dataset.

## v0.7 — reproducible training gate

The training command now performs the full MVTec category integrity audit before importing Anomalib or starting a model run. It checks readable images, defect-mask presence and dimensions, and (unless disabled) exact train/test SHA-256 duplicates. A failed audit stops training.

```bash
# Validate the local category and create audit + run manifest, without Anomalib
PYTHONPATH=src python scripts/train_anomaly.py \
  --data-root datasets/MVTecAD --category metal_nut \
  --model patchcore --output results/anomaly/metal_nut_patchcore \
  --validate-only

# Train and evaluate PatchCore
PYTHONPATH=src python scripts/train_anomaly.py \
  --data-root datasets/MVTecAD --category metal_nut \
  --model patchcore --accelerator auto --devices auto --seed 42 \
  --output results/anomaly/metal_nut_patchcore

# Train EfficientAD (batch size 1 is the conservative default)
PYTHONPATH=src python scripts/train_anomaly.py \
  --data-root datasets/MVTecAD --category metal_nut \
  --model efficientad --epochs 200 --batch-size 1 --eval-batch-size 1 \
  --output results/anomaly/metal_nut_efficientad
```

Each run writes `*_dataset_audit.json`, `run_manifest.json`, model metrics, discovered Lightning checkpoints, and exported prediction artifacts. The manifest records configuration and explicit `running`, `completed`, `validated`, or `failed` state; a failed/incomplete run is not represented as a successful experiment. `--skip-hashes` is available only when a faster preliminary audit is needed; it does not skip image/mask validation. For Anomalib 2.7, the runner follows the documented `MVTecAD` + `Engine.fit/test/predict` API. See the [Anomalib 2.7 Engine reference](https://anomalib.readthedocs.io/en/lib-v2.7.0/markdown/guides/reference/engine/index.html), [PatchCore reference](https://anomalib.readthedocs.io/en/lib-v2.7.0/markdown/guides/reference/models/image/patchcore.html), and [EfficientAD reference](https://anomalib.readthedocs.io/en/lib-v2.7.0/markdown/guides/reference/models/image/efficient_ad.html).

**Validation boundary:** the v0.7 training workflow is covered by local tests using a tiny generated fixture. No MVTec category was available in the build environment, so no real PatchCore/EfficientAD training, benchmark score, or deployment claim is made here.

## v0.8 — demo-ready inspection and reporting

The Streamlit application now has three focused areas: uploaded-image classical flange inspection, a viewer for anomaly predictions exported by a completed Anomalib run, and an explicit limitations page. The result viewer displays image-level AUROC and pixel F1 when those metrics exist in the local artifact summary, and compares the original image, anomaly heatmap, overlay, and ground-truth mask when available. JSON and CSV reports are built-in; PDF export is enabled by the `app` extra (`reportlab`).

```bash
pip install -e ".[dev,app]"
streamlit run app/dashboard.py
```

For deep results, first run the v0.7 training command and then set the dashboard artifact directory to the generated `results/anomaly/<run>/predictions` folder. The uploaded-image workflow currently runs the classical flange detector; it does not pretend to run PatchCore/EfficientAD on arbitrary uploads without a compatible trained checkpoint and inference adapter. Reports preserve missing metrics as unavailable rather than filling them with invented values.
