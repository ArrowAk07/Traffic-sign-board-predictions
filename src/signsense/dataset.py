"""Validation utilities for YOLO-format datasets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class DatasetAudit:
    yaml_path: str
    classes: int
    images: int
    labels: int
    missing_labels: list[str]
    missing_images: list[str]
    invalid_rows: list[str]

    @property
    def passed(self) -> bool:
        return not (self.missing_labels or self.missing_images or self.invalid_rows)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["passed"] = self.passed
        return payload


def _resolve_dataset_path(value: str | list[str], root: Path) -> list[Path]:
    values = value if isinstance(value, list) else [value]
    return [(root / item).resolve() if not Path(item).is_absolute() else Path(item) for item in values]


def _label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    try:
        index = parts.index("images")
        parts[index] = "labels"
        return Path(*parts).with_suffix(".txt")
    except ValueError:
        return image_path.parent.parent / "labels" / f"{image_path.stem}.txt"


def audit_dataset(data_yaml: str | Path) -> DatasetAudit:
    """Validate common structural and annotation errors before a costly training run."""

    yaml_path = Path(data_yaml).resolve()
    with yaml_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    names = config.get("names", [])
    class_count = len(names) if isinstance(names, list) else len(names.keys())
    root = yaml_path.parent
    split_values = [config[key] for key in ("train", "val", "test") if key in config]
    if not split_values:
        raise ValueError("data.yaml must declare at least one of train, val, or test")

    images: list[Path] = []
    path_errors: list[str] = []
    for split in split_values:
        for path in _resolve_dataset_path(split, root):
            if path.is_dir():
                images.extend(file for file in path.rglob("*") if file.suffix.lower() in IMAGE_EXTENSIONS)
            elif path.suffix.lower() == ".txt" and path.exists():
                images.extend(Path(line.strip()) for line in path.read_text().splitlines() if line.strip())
            else:
                path_errors.append(f"Dataset path does not exist or is unsupported: {path}")
    if not images:
        path_errors.append("No images found in the declared dataset splits")
    if not class_count:
        path_errors.append("No class names found in data.yaml")
    missing_labels: list[str] = []
    invalid_rows: list[str] = path_errors
    label_files: set[Path] = set()
    for image in images:
        label = _label_path(image)
        if not label.exists():
            missing_labels.append(str(image))
            continue
        label_files.add(label.resolve())
        for row_number, row in enumerate(label.read_text(encoding="utf-8").splitlines(), start=1):
            columns = row.split()
            if len(columns) != 5:
                invalid_rows.append(f"{label}:{row_number} expected 5 values")
                continue
            try:
                class_id, x, y, width, height = map(float, columns)
                if class_id != int(class_id) or not 0 <= int(class_id) < class_count:
                    invalid_rows.append(f"{label}:{row_number} invalid class id")
                elif not all(0 <= value <= 1 for value in (x, y, width, height)):
                    invalid_rows.append(f"{label}:{row_number} coordinates must be normalized")
            except ValueError:
                invalid_rows.append(f"{label}:{row_number} non-numeric value")
    all_labels = {file.resolve() for file in root.rglob("labels/*.txt")}
    missing_images = sorted(str(label) for label in all_labels - label_files)
    return DatasetAudit(
        yaml_path=str(yaml_path),
        classes=class_count,
        images=len(images),
        labels=len(label_files),
        missing_labels=sorted(missing_labels),
        missing_images=missing_images,
        invalid_rows=invalid_rows,
    )
