# SignSense: Traffic Sign Intelligence

SignSense is a local-first traffic-sign detection project built for reproducible training, image/video inference, and a simple review dashboard. It avoids hosted prediction APIs: models run on your machine and your data stays under your control.

The repository includes a five-epoch trial model at models/best.pt. It detects the 15 classes in the supplied YOLO dataset (traffic lights and speed limits); it was not trained to recognize direction signs and can misclassify them. The training run recorded 0.8715 mAP50 on its validation split; this is not a test-set score and does not guarantee real-world performance.

> **Scope.** This is an assistive computer-vision prototype, not a safety-certified driver-assistance system. Do not use it to operate a vehicle.

## What makes this project useful

- Train an Ultralytics YOLO detector using a standard YOLO dataset.
- Validate labels and surface missing image/label pairs before training.
- Run inference on an image.
- Produce annotated media and a JSON detection report.
- Translate detections into conservative driver-facing cues (for example, `SLOW DOWN` for a speed limit sign).
- Use the Streamlit dashboard to review an image without writing code.

The dashboard includes illustrated examples of supported inputs: circular speed-limit signs (10–120 in steps of 10), STOP signs, and red or green traffic lights. Images should be clear and the sign should be visible. Direction arrows, warning signs and speed values outside the trained classes are not supported and may still be misclassified. Illustrations are guidance, not tested photos; predictions are not guaranteed. Images uploaded to the hosted app are processed on the server.

## Quick start

### Train in Google Colab

Open [the Colab training notebook](https://colab.research.google.com/github/ArrowAk07/Traffic-sign-board-predictions/blob/main/colab-training.ipynb), select a GPU runtime if available, and follow its cells to upload the original ZIP, train for five epochs, evaluate on the test split, and download the results. Colab availability and session limits vary. The dataset ZIP is about 333 MB; uploads and downloads use your internet connection. Five epochs is a trial, and model quality must be evaluated.

After downloading new results, extract the best.pt file into models/best.pt to replace the included trial model for the dashboard.

### Train locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .[dev]
signsense validate --data C:\path\to\data.yaml
signsense train --data C:\path\to\data.yaml --epochs 60
signsense predict --weights models\best.pt --source sample.jpg
streamlit run app.py
```

The supplied archive contains a Roboflow-style YOLO dataset in `2.Real time signs/Data more in real time/`. Extract it locally and edit its `data.yaml` paths to `train/images`, `valid/images`, and `test/images` before using it. This dataset has 15 traffic-light and sign classes, which differ from the classes described elsewhere in the source archive. Keep the extracted dataset outside Git.

## Deploy to Render

This repository includes a Dockerfile and Render Blueprint. In the Render dashboard, create a Blueprint from this repository and deploy the `signsense` web service. Alternatively, create a Docker web service from the repository; Render builds the Dockerfile and supplies the `PORT` environment variable. The included model is loaded by default. A free instance may be slow or run out of memory when loading PyTorch; the deployment has not yet been benchmarked on Render. Free services also spin down when idle. Uploaded images are processed on the server and temporary files are removed after inference.

## Project layout

```text
app.py                         # Streamlit dashboard
src/signsense/
  alerts.py                    # Detection-to-cue rules
  dataset.py                   # Dataset audit
  inference.py                 # Image/video inference and reports
  training.py                  # Reproducible YOLO training wrapper
  cli.py                       # Command-line interface
tests/                         # Fast, dependency-light tests
```

## Commands

| Command | Purpose |
| --- | --- |
| `signsense validate --data PATH` | Check paths, image/label pairs, class ids, and label format. |
| `signsense train --data PATH` | Train a YOLO model and save experiment artifacts under `runs/`. |
| `signsense predict --weights PATH --source IMAGE` | Annotate an image and create a report. |

Only still images are currently supported for inference.

## Dataset contract

Use the conventional YOLO folder layout:

```text
dataset/
  data.yaml
  train/images/  train/labels/
  valid/images/  valid/labels/
  test/images/   test/labels/   # optional
```

`data.yaml` must provide `train`, `val` (or `valid`), and `names`. Paths may be relative to the YAML file.

## Reproducibility

Training uses a seed of 42 and writes metrics and weights to a run under runs/. Record the exact dataset revision and hardware in your project report. Evaluate new models on held-out data before drawing conclusions about accuracy.

## Credits and data

This application is newly structured around local Ultralytics inference. The supplied YOLO dataset identifies itself as [Self Driving Cars version 6](https://universe.roboflow.com/selfdriving-car-qtywx/self-driving-cars-lfjou/dataset/6), CC BY 4.0; retain its attribution files and comply with its licence. The archive and other generated weights are ignored by Git. Ultralytics is separately licensed; check its terms before distribution.

## License

MIT. See [LICENSE](LICENSE).
