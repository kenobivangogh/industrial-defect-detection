"""Hardware-aware latency benchmark for a generic ONNX image model."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np


def load_onnx_session(model_path: Path, providers: list[str] | None = None):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("ONNX Runtime is missing. Install with: pip install -e '.[onnx]'") from exc
    available = ort.get_available_providers()
    selected = providers or (["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"])
    return ort.InferenceSession(str(model_path), providers=selected)


def benchmark_session(session, image_paths: list[Path], input_size: tuple[int, int] = (256, 256), warmup: int = 5, repeats: int = 3) -> dict:
    """Benchmark first ONNX input/output; preprocessing is included in latency."""
    if not image_paths:
        raise ValueError("No input images supplied")
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be >= 0 and repeats must be >= 1")
    input_meta = session.get_inputs()[0]
    timings_ms: list[float] = []
    output_shapes = []
    for path in image_paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unable to read image: {path}")
        resized = cv2.resize(image, input_size, interpolation=cv2.INTER_AREA)
        tensor = resized[:, :, ::-1].astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
        for _ in range(warmup):
            session.run(None, {input_meta.name: tensor})
        for _ in range(repeats):
            start = time.perf_counter()
            outputs = session.run(None, {input_meta.name: tensor})
            timings_ms.append((time.perf_counter() - start) * 1000.0)
        output_shapes = [list(np.asarray(output).shape) for output in outputs]
    values = np.asarray(timings_ms, dtype=np.float64)
    mean_ms = float(values.mean())
    return {
        "image_count": len(image_paths), "runs": len(timings_ms), "warmup_per_image": warmup,
        "input_size_wh": list(input_size), "latency_ms_mean": mean_ms,
        "latency_ms_median": float(np.median(values)),
        "latency_ms_p95": float(np.percentile(values, 95)),
        "throughput_fps_from_mean": float(1000.0 / mean_ms) if mean_ms > 0 else None,
        "output_shapes_last_image": output_shapes,
        "timing_scope": "ONNX session.run only; preprocessing excluded from timed region",
        "note": "Record hardware, ONNX Runtime version, execution provider, model input size, and thread settings alongside this report.",
    }
