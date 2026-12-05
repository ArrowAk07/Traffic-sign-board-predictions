"""Reproducible training entry points."""

from __future__ import annotations

from pathlib import Path


def train(data: str | Path, epochs: int = 60, image_size: int = 640, model: str = "yolo11n.pt", seed: int = 42) -> Path:
    """Train a YOLO detector and return its run directory."""

    from ultralytics import YOLO

    detector = YOLO(model)
    result = detector.train(
        data=str(Path(data).resolve()),
        epochs=epochs,
        imgsz=image_size,
        seed=seed,
        deterministic=True,
        project="runs",
        name="traffic-sign",
        exist_ok=False,
        patience=15,
        plots=True,
    )
    return Path(result.save_dir)
