# Industrial Defect Detection

A Python computer-vision engineering project that evolves the supplied OpenCV coursework
into reusable industrial inspection modules. The first release focuses on **classical
geometric inspection** (flange hole counting and bolt/nut template matching). Deep-learning
surface-defect detection is a planned experiment and is not claimed as implemented yet.

## Current capabilities

- Safe image loading and reusable denoising / CLAHE preprocessing.
- Configurable flange hole detection with Hough Circle Transform.
- Multi-instance bolt/nut template matching with non-maximum suppression.
- JSON inspection reports and an optional Streamlit flange demo.
- Unit tests for input validation and edge cases.

## Quick start

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e ".[dev,app]"
pytest
```

Run flange inspection:

```bash
python scripts/inspect_flange.py data/samples/flange_pass.png --expected-holes 8
```

Run the optional UI:

```bash
streamlit run app/dashboard.py
```

## Project status

| Component | Status |
|---|---|
| Flange hole inspection | MVP implemented; thresholds need calibration per camera / part |
| Bolt and nut matching | Reusable matching function implemented; classical template matching is sensitive to scale / rotation |
| Deep anomaly detection | Planned; requires a suitable labeled or normal-only industrial dataset |
| Defect localization / segmentation | Planned |
| Production camera integration | Planned |

## Dataset and scientific limitations

The supplied coursework images are small examples, not a statistically representative
industrial benchmark. Do not interpret PASS/FAIL as certified quality assurance. A production
system needs camera calibration, controlled lighting, representative samples, validated
acceptance criteria, and held-out evaluation. Large external datasets must be obtained under
their own licenses; document provenance before use.

## Lineage from the original coursework

- `legacy/flange.py`: original Hough-circle flange exercise.
- `legacy/bolts_nuts.py`: original template-matching exercise.
- Additional image-processing coursework can be migrated incrementally into
  `src/defect_detection/preprocessing/` with tests.

## Roadmap

1. Calibrate and benchmark the classical inspection modules.
2. Add contour-based part geometry and image-quality checks.
3. Add a documented industrial anomaly dataset and PatchCore / EfficientAD experiment.
4. Report image-level and pixel-level metrics, plus qualitative anomaly maps.
5. Add API, model tracking, Docker, and CI workflows after model interfaces stabilize.

## License

Choose a license only after confirming the rights to the source code and all bundled images.
