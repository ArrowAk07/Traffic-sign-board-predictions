from signsense.alerts import Detection, build_driver_cues


def test_speed_limit_creates_specific_cue() -> None:
    cues = build_driver_cues([Detection("40km", 0.91)])
    assert cues[0].title == "Speed limit detected"
    assert "40" in cues[0].detail


def test_low_confidence_detection_is_ignored() -> None:
    assert build_driver_cues([Detection("school_zone", 0.2)]) == []


def test_duplicate_signs_are_collapsed() -> None:
    cues = build_driver_cues([Detection("Right_turn", 0.8), Detection("Right_turn", 0.7)])
    assert len(cues) == 1
