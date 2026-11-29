"""Export Anomalib prediction batches to portable, inspectable artifacts."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from .visualization import overlay_anomaly_map
from .metrics import evaluate_image_and_pixel


def _field(batch, name):
    if isinstance(batch, dict):
        return batch.get(name)
    return getattr(batch, name, None)


def _numpy(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _as_items(value, count: int, field_name: str):
    array = _numpy(value)
    if array is None:
        return [None] * count
    if array.ndim == 0:
        return [array.item()]
    if array.shape[0] == count:
        return [array[index] for index in range(count)]
    if count == 1:
        return [array]
    raise ValueError(f"Cannot align {field_name} with {count} prediction images")


def export_prediction_batches(batches, output_dir: Path) -> dict:
    """Save each prediction's anomaly map, optional overlay/mask, and a CSV index."""
    output_dir = Path(output_dir)
    maps_dir, overlays_dir, masks_dir = output_dir / "anomaly_maps", output_dir / "overlays", output_dir / "ground_truth_masks"
    maps_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    all_scores, all_labels, all_maps, all_masks = [], [], [], []
    index = 0
    for batch in batches:
        maps = _field(batch, "anomaly_map")
        if maps is None:
            continue
        maps = _numpy(maps)
        if maps.ndim == 2:
            maps = maps[None, ...]
        if maps.ndim == 4 and maps.shape[1] == 1:
            maps = maps[:, 0]
        count = maps.shape[0]
        paths = _as_items(_field(batch, "image_path"), count, "image_path")
        scores = _as_items(_field(batch, "pred_score"), count, "pred_score")
        labels = _as_items(_field(batch, "gt_label"), count, "gt_label")
        masks = _as_items(_field(batch, "gt_mask"), count, "gt_mask")
        for offset in range(count):
            anomaly_map = np.asarray(maps[offset], dtype=np.float32).squeeze()
            if anomaly_map.ndim != 2:
                raise ValueError("Anomalib anomaly_map must be a 2D map per image")
            name = f"{index:05d}"
            np.save(maps_dir / f"{name}.npy", anomaly_map)
            map_u8 = np.clip(anomaly_map * 255 if anomaly_map.max() <= 1.0 else anomaly_map, 0, 255).astype(np.uint8)
            cv2.imwrite(str(maps_dir / f"{name}.png"), map_u8)
            source_path = str(paths[offset]) if paths[offset] is not None else ""
            if source_path and Path(source_path).is_file():
                source = cv2.imread(source_path)
                if source is not None:
                    overlay = overlay_anomaly_map(source, anomaly_map)
                    cv2.imwrite(str(overlays_dir / f"{name}.png"), overlay)
            label = bool(np.asarray(labels[offset]).item()) if labels[offset] is not None else None
            score = float(np.asarray(scores[offset]).item()) if scores[offset] is not None else float(np.max(anomaly_map))
            mask = None
            if masks[offset] is not None:
                mask = np.asarray(masks[offset]).squeeze()
                if mask.ndim == 2:
                    masks_dir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(masks_dir / f"{name}.png"), (mask > 0).astype(np.uint8) * 255)
                    all_maps.append(anomaly_map)
                    all_masks.append(mask)
            all_scores.append(score)
            if label is not None:
                all_labels.append(label)
            rows.append({"id": name, "image_path": source_path, "pred_score": score, "gt_label": label})
            index += 1
    with (output_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "image_path", "pred_score", "gt_label"])
        writer.writeheader()
        writer.writerows(rows)
    metric_labels = [row["gt_label"] for row in rows]
    metrics = evaluate_image_and_pixel(
        all_scores, metric_labels if len(metric_labels) == len(all_scores) and all(v is not None for v in metric_labels) else [],
        all_maps if all_masks else None, all_masks if all_masks else None,
    ) if all_scores and len(metric_labels) == len(all_scores) and all(v is not None for v in metric_labels) else {"image_auroc": None, "image_count": len(all_scores), "pixel_metrics": None}
    summary = {"prediction_count": len(rows), "anomaly_maps": len(list(maps_dir.glob("*.npy"))),
               "overlays": len(list(overlays_dir.glob("*.png"))), "ground_truth_masks": len(all_masks), "metrics": metrics}
    (output_dir / "artifact_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
