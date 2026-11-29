"""Dataset layout checks and integrity audit for MVTec AD categories."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
        """Backward-compatible structural validation and image counts."""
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

    def audit(self, check_hashes: bool = True) -> dict:
        """Inspect image readability, defect masks, dimensions and split leakage."""
        counts = self.validate()
        train_images = _images(self.train_good)
        test_images = _images(self.test_dir)
        errors: list[str] = []
        warnings: list[str] = []
        unreadable: list[str] = []
        dimensions: dict[str, tuple[int, int]] = {}

        for path in train_images + test_images:
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None:
                unreadable.append(str(path.relative_to(self.root)))
            else:
                dimensions[str(path.relative_to(self.root))] = (int(image.shape[1]), int(image.shape[0]))
        if unreadable:
            errors.append(f"Unreadable image files: {len(unreadable)}")

        defect_types = sorted(p.name for p in self.test_dir.iterdir() if p.is_dir() and p.name != "good")
        mask_missing: list[str] = []
        mask_unexpected: list[str] = []
        mask_dimension_mismatch: list[str] = []
        for defect_type in defect_types:
            defect_images = _images(self.test_dir / defect_type)
            mask_dir = self.ground_truth_dir / defect_type
            masks = _images(mask_dir)
            mask_by_stem = {p.stem: p for p in masks}
            for image_path in defect_images:
                mask_path = mask_by_stem.get(image_path.stem)
                if mask_path is None:
                    mask_missing.append(str(image_path.relative_to(self.root)))
                    continue
                image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
                mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
                if image is not None and mask is not None and image.shape[:2] != mask.shape[:2]:
                    mask_dimension_mismatch.append(str(image_path.relative_to(self.root)))
            expected_stems = {p.stem for p in defect_images}
            mask_unexpected.extend(str(p.relative_to(self.root)) for p in masks if p.stem not in expected_stems)
        if mask_missing:
            errors.append(f"Missing ground-truth masks for defective test images: {len(mask_missing)}")
        if mask_dimension_mismatch:
            errors.append(f"Image/mask dimension mismatches: {len(mask_dimension_mismatch)}")
        if mask_unexpected:
            warnings.append(f"Ground-truth masks without matching test images: {len(mask_unexpected)}")

        duplicate_hashes: list[str] = []
        if check_hashes:
            train_hashes = {_sha256(p): p for p in train_images}
            for path in test_images:
                digest = _sha256(path)
                if digest in train_hashes:
                    duplicate_hashes.append(
                        f"{train_hashes[digest].relative_to(self.root)} == {path.relative_to(self.root)}"
                    )
            if duplicate_hashes:
                errors.append(f"Exact train/test duplicate images: {len(duplicate_hashes)}")

        return {
            "dataset": "MVTec AD",
            "category": self.category,
            "root": str(self.root.resolve()),
            "counts": {
                **counts,
                "test_good": len(_images(self.test_dir / "good")),
                "test_defective": sum(len(_images(self.test_dir / name)) for name in defect_types),
                "defect_types": defect_types,
                "ground_truth_masks": sum(len(_images(self.ground_truth_dir / name)) for name in defect_types),
            },
            "integrity": {
                "unreadable_images": unreadable,
                "missing_masks": mask_missing,
                "unexpected_masks": mask_unexpected,
                "mask_dimension_mismatches": mask_dimension_mismatch,
                "train_test_exact_duplicates": duplicate_hashes,
            },
            "warnings": warnings,
            "errors": errors,
            "valid": not errors,
            "hash_check_enabled": check_hashes,
        }
