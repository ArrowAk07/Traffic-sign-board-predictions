"""Conservative, explainable rules for turning detections into dashboard cues."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    """A normalized model detection used by the application layer."""

    label: str
    confidence: float


@dataclass(frozen=True)
class DriverCue:
    """A short user-facing suggestion derived from one or more detections."""

    level: str
    title: str
    detail: str


_WARNING_TERMS = ("school", "pedestrian", "crossing", "bump", "speed breaker")
_DIRECTION_TERMS = ("left", "right", "u_turn", "u-turn", "turn")


def _normalise(label: str) -> str:
    return label.replace("_", " ").replace("-", " ").strip().lower()


def build_driver_cues(detections: Iterable[Detection], minimum_confidence: float = 0.45) -> list[DriverCue]:
    """Create deduplicated cues from high-confidence detections.

    The function deliberately makes no claim about vehicle control. It is intended
    for a review interface and keeps the reason for each cue easy to inspect.
    """

    cues: list[DriverCue] = []
    seen: set[tuple[str, str]] = set()
    for detection in detections:
        if detection.confidence < minimum_confidence:
            continue
        label = _normalise(detection.label)
        speed = re.search(r"\b(\d{1,3})\s*(?:km/?h|km)?\b", label)
        if speed:
            cue = DriverCue("info", "Speed limit detected", f"Observed {speed.group(1)} km/h sign.")
        elif any(term in label for term in _WARNING_TERMS):
            cue = DriverCue("warning", "Caution zone", f"Observed {detection.label.replace('_', ' ')}.")
        elif any(term in label for term in _DIRECTION_TERMS):
            cue = DriverCue("info", "Direction sign detected", f"Observed {detection.label.replace('_', ' ')}.")
        else:
            cue = DriverCue("info", "Traffic sign detected", f"Observed {detection.label.replace('_', ' ')}.")
        key = (cue.title, cue.detail)
        if key not in seen:
            cues.append(cue)
            seen.add(key)
    return cues
