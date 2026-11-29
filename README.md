# Industrial Defect Detection

A portfolio-grade industrial inspection project combining **classical computer vision** with an optional **deep-learning anomaly-detection pipeline**. The project preserves the original flange and bolt/nut coursework while adding reproducible PatchCore and EfficientAD experiments through Anomalib.

## v0.3 capabilities

### Classical inspection (retained)
- Flange hole counting with configurable Hough Circle Transform parameters.
- Bolt/nut template matching with non-maximum suppression.
- Input validation, JSON reports, and a Streamlit flange demo.

### Deep anomaly detection (new, optional)
- MVTec AD category layout validation (normal-only training split + mixed test split).
- PatchCore training and test evaluation.
- EfficientAD training and test evaluation.
- Export of local evaluation metrics to JSON.
- Reusable anomaly-map normalization and heatmap overlay utilities.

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
pip install -e ".[deep,dev]"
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

4. Validate the layout:

```bash
PYTHONPATH=src python scripts/check_mvtec.py datasets/MVTecAD --category metal_nut
```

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

## Evaluation and interpretation

Anomalib's test pipeline reports model metrics for the selected category. The experiment runner stores the returned metrics in a JSON report. When comparing methods, keep the same category, dataset version, image resolution, and evaluation split. Do not compare results from different categories as if they were a controlled model comparison.

The included `overlay_anomaly_map` helper can blend a predicted anomaly map with an input BGR image for qualitative inspection. A heatmap is a localization aid, not proof that every highlighted pixel is defective.

## Dataset and licensing notes

MVTec AD contains more than 5,000 high-resolution images across 15 object/texture categories, with defect-free training images, test anomalies, and pixel-level annotations. The official license is CC BY-NC-SA 4.0 and explicitly excludes commercial use. Do not redistribute the dataset in this repository or include its images in project ZIPs. This portfolio project contains only the original coursework samples and code.

The original flange coursework images are separate from MVTec AD and are not sufficient to train or validate a general-purpose deep anomaly detector. Do not mix their results with MVTec benchmark results.

## Project structure

```text
src/defect_detection/
├── anomaly/        # MVTec layout checks and anomaly-map utilities
├── classical/      # flange inspection and bolt/nut matching
├── preprocessing/  # image filters
└── reporting/      # JSON inspection reports
scripts/
├── benchmark_flange.py
├── check_mvtec.py
├── inspect_flange.py
└── train_anomaly.py
```

## Known limitations / next steps

- v0.3 provides the training/evaluation integration, not a pre-trained model artifact.
- PatchCore and EfficientAD should be benchmarked on the user's hardware and a locally licensed dataset.
- The coursework flange images need a larger, carefully labeled, part-specific dataset before a deep model can be validated for flange inspection.
- Next: persist per-image prediction maps, add image-level and pixel-level metric comparison, and build a unified UI for classical and deep models.
- Production deployment additionally requires camera/lighting calibration, representative data, acceptance thresholds, latency testing, and monitoring.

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
