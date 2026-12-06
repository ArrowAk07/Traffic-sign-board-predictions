"""Model inference, annotations, and machine-readable reports."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2

from .alerts import Detection, DriverCue, build_driver_cues


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]


@dataclass(frozen=True)
class PredictionReport:
    source: str
    predictions: list[Prediction]
    cues: list[DriverCue]

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "predictions": [asdict(item) for item in self.predictions], "cues": [asdict(item) for item in self.cues]}


def _load_model(weights: str):
    from ultralytics import YOLO

    return YOLO(weights)


def predict_image(weights: str, image_path: str, confidence: float = 0.4) -> tuple[Any, PredictionReport]:
    """Run local inference on an image and return an annotated BGR frame plus report."""

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    result = _load_model(weights)(image, conf=confidence, verbose=False)[0]
    names = result.names
    predictions = [
        Prediction(
            label=str(names[int(box.cls[0])]),
            confidence=round(float(box.conf[0]), 4),
            bbox_xyxy=tuple(int(value) for value in box.xyxy[0].tolist()),
        )
        for box in result.boxes
    ]
    cues = build_driver_cues(
        (Detection(item.label, item.confidence) for item in predictions),
        minimum_confidence=confidence,
    )
    return result.plot(), PredictionReport(source=str(image_path), predictions=predictions, cues=cues)


def save_prediction(weights: str, source: str, output_dir: str = "outputs", confidence: float = 0.4) -> PredictionReport:
    """Save an annotated image and a JSON report for a still image source."""

    frame, report = predict_image(weights, source, confidence)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    stem = Path(source).stem
    if not cv2.imwrite(str(destination / f"{stem}_annotated.jpg"), frame):
        raise OSError("Could not save annotated image")
    (destination / f"{stem}_report.json").write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return report
