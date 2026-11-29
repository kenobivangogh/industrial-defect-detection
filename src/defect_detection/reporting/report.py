"""Save machine-readable inspection reports."""
import json
from pathlib import Path
from datetime import datetime, timezone


def save_report(payload: dict, output_path: str) -> None:
    report = {"created_at": datetime.now(timezone.utc).isoformat(), **payload}
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
