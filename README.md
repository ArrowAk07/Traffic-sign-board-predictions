# SignSense: Traffic Sign Intelligence

SignSense is a local-first traffic-sign detection project built for reproducible training, image/video inference, and a simple review dashboard. It avoids hosted prediction APIs: models run on your machine and your data stays under your control.

> **Scope.** This is an assistive computer-vision prototype, not a safety-certified driver-assistance system. Do not use it to operate a vehicle.

## What makes this project useful

- Train an Ultralytics YOLO detector using a standard YOLO dataset.
- Validate labels and surface missing image/label pairs before training.
- Run inference on an image.
- Produce annotated media and a JSON detection report.
- Translate detections into conservative driver-facing cues (for example, `SLOW DOWN` for a speed limit sign).
- Use the Streamlit dashboard to review an image without writing code.

## Quick start

### Train in Google Colab

Open [the Colab training notebook](https://colab.research.google.com/github/ArrowAk07/Traffic-sign-board-predictions/blob/main/colab-training.ipynb), select a GPU runtime if available, and follow its cells to upload the original ZIP, train for five epochs, evaluate on the test split, and download the results. Colab availability and session limits vary. The dataset ZIP is about 333 MB; uploads and downloads use your internet connection. Five epochs is a trial, and model quality must be evaluated.

After downloading the results, extract `traffic-sign/weights/best.pt` into `runs/traffic-sign/weights/best.pt` in this project to use the dashboard's default path.

### Train locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .[dev]
signsense validate --data C:\path\to\data.yaml
signsense train --data C:\path\to\data.yaml --epochs 60
signsense predict --weights runs\traffic-sign\weights\best.pt --source sample.jpg
streamlit run app.py
```

The supplied archive contains a Roboflow-style YOLO dataset in `2.Real time signs/Data more in real time/`. Extract it locally and edit its `data.yaml` paths to `train/images`, `valid/images`, and `test/images` before using it. This dataset has 15 traffic-light and sign classes, which differ from the classes described elsewhere in the source archive. Do not commit the extracted dataset or model weights.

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

Training uses a documented seed (default `42`) and writes Ultralytics metrics/weights to a run under `runs/`. Record the exact dataset revision and hardware in your project report, since detection metrics depend on both. No model or benchmark results are supplied; train and evaluate the model before drawing conclusions about accuracy.

## Credits and data

This application is newly structured around local Ultralytics inference. The supplied YOLO dataset identifies itself as [Self Driving Cars version 6](https://universe.roboflow.com/selfdriving-car-qtywx/self-driving-cars-lfjou/dataset/6), CC BY 4.0; retain its attribution files and comply with its licence. The archive and trained weights are intentionally ignored by Git because they are large binary artifacts. Ultralytics is separately licensed; check its terms before distribution.

## License

MIT. See [LICENSE](LICENSE).
