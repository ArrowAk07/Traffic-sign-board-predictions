from types import SimpleNamespace

import numpy as np

from signsense import inference


def test_cues_follow_the_selected_confidence(monkeypatch):
    box = SimpleNamespace(cls=[0], conf=[0.42], xyxy=[SimpleNamespace(tolist=lambda: [1, 2, 3, 4])])
    result = SimpleNamespace(names={0: "Speed Limit 30"}, boxes=[box], plot=lambda: np.zeros((2, 2, 3)))
    monkeypatch.setattr(inference.cv2, "imread", lambda path: np.zeros((2, 2, 3)))
    monkeypatch.setattr(inference, "_load_model", lambda weights: lambda *args, **kwargs: [result])

    _, report = inference.predict_image("model.pt", "image.jpg", confidence=0.4)

    assert len(report.predictions) == 1
    assert len(report.cues) == 1
