"""Dataset layout checks for MVTec AD categories."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetLayout:
    root: Path
    category: str

    @property
    def category_dir(self) -> Path:
        return self.root / self.category

    @property
    def train_good(self) -> Path:
        return self.category_dir / "train" / "good"

    @property
    def test_dir(self) -> Path:
        return self.category_dir / "test"

    @property
    def ground_truth_dir(self) -> Path:
        return self.category_dir / "ground_truth"

    def validate(self) -> dict[str, int]:
        """Validate expected folders and return image counts."""
        if not self.train_good.is_dir():
            raise FileNotFoundError(f"Missing normal training folder: {self.train_good}")
        if not self.test_dir.is_dir():
            raise FileNotFoundError(f"Missing test folder: {self.test_dir}")
        train_images = _images(self.train_good)
        test_images = _images(self.test_dir)
        if not train_images:
            raise ValueError(f"No training images found in {self.train_good}")
        if not test_images:
            raise ValueError(f"No test images found in {self.test_dir}")
        return {"train_good": len(train_images), "test": len(test_images)}


def _images(folder: Path) -> list[Path]:
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in extensions)
