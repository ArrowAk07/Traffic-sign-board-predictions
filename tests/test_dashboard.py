import runpy
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np

from signsense.inference import Prediction, PredictionReport


def test_upload_analysis_renders_predictions_and_cleans_tempfile(monkeypatch):
    messages = []
    state = {}
    calls = {}
    upload = SimpleNamespace(name="photo.jpg", getvalue=lambda: b"example-image")

    class FakeStreamlit:
        sidebar = nullcontext()
        session_state = state

        def __getattr__(self, name):
            if name == "columns":
                return lambda *args, **kwargs: (nullcontext(), nullcontext())
            if name == "file_uploader":
                return lambda *args, **kwargs: upload
            if name == "slider":
                return lambda *args, **kwargs: 0.4
            if name == "button":
                return lambda *args, **kwargs: True
            if name == "spinner":
                return lambda *args, **kwargs: nullcontext()
            if name == "markdown":
                return lambda value, **kwargs: messages.append(value)
            return lambda *args, **kwargs: None

    def fake_predict(weights, image_path, confidence):
        from pathlib import Path

        calls.update(weights=weights, path=image_path, confidence=confidence)
        assert Path(image_path).read_bytes() == b"example-image"
        report = PredictionReport(image_path, [Prediction("Speed Limit 30", 0.9, (1, 2, 3, 4))], [])
        return np.zeros((10, 10, 3), dtype=np.uint8), report

    monkeypatch.setitem(sys.modules, "streamlit", FakeStreamlit())
    monkeypatch.setattr("signsense.inference.predict_image", fake_predict)
    runpy.run_path("app.py", run_name="__dashboard_test__")

    from pathlib import Path

    assert calls["weights"] == "models/best.pt"
    assert calls["confidence"] == 0.4
    assert not Path(calls["path"]).exists()
    assert state["signsense_result"][2]["source"] == "photo.jpg"
    assert any("Speed Limit 30" in message for message in messages)
