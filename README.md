# 🚦 SignSense — Traffic Sign Detection

SignSense is a computer-vision project that detects selected traffic signs and traffic lights in an uploaded image. It combines a YOLO object-detection model with a Streamlit interface, a command-line tool, and a reproducible training workflow.

**[Try the live application →](https://signsense-gw0j.onrender.com/)**

> **Project scope:** SignSense is an educational image-review prototype. It can miss signs and produce incorrect labels, including confident ones. It is not a driver-assistance or safety system and must not be used to make driving decisions.

## What the project does

Upload a road image and the model draws a bounding box around each detection, labels it, and shows a confidence score. You can adjust the minimum confidence, download the annotated image, and download a JSON report. The project also provides tools to check a YOLO-format dataset, train a model, and run image inference from the command line.

The model runs on the machine hosting the app rather than sending images to a hosted prediction API. When using the live website, that machine is the Render server; when running locally, it is your computer. Uploaded images are saved temporarily on the app server during analysis and removed afterward.

### Why this is useful

- **A complete ML workflow:** dataset checks, training, inference, and a usable interface in one project.
- **Visual explanations:** boxes, labels, and confidence scores make individual predictions easy to inspect.
- **Reproducible experiments:** training settings, dataset structure, and model outputs are documented.
- **Easy to demonstrate:** the deployed app and included trial weights let visitors try inference without training a model first.
- **Room to investigate model behavior:** the confidence slider and downloadable reports help compare predictions across images.

## Live demo

Open **[signsense-gw0j.onrender.com](https://signsense-gw0j.onrender.com/)**, select an image, and click **Analyze image**. The first request after inactivity may take longer while the free Render service wakes up.

### Example images to try

The model was trained on **15 classes**:

| Category | Trained labels | Example input |
| --- | --- | --- |
| Speed limits | 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110 and 120 | A clear, front-facing circular **30** or **50** speed-limit sign |
| Stop sign | STOP | A red octagonal STOP sign visible in a road scene |
| Traffic lights | Red light, green light | A photograph where a red or green signal is clearly visible |

For a useful first test, choose an image where the sign is reasonably large, in focus, unobstructed and not heavily affected by glare or blur. The dashboard accepts **JPG, JPEG, PNG and WebP** images.

Other images can be uploaded, but the model has no trained class for every possible road sign. In particular, it has not been trained to identify direction arrows, most warning signs, or a **35 mph** sign. It may miss them or give them a different label. The speed-limit labels come from the source dataset; verify units and local context yourself. A confidence score is a model score, not a guarantee of correctness.

## How it works

```text
Image upload → YOLO detector → bounding boxes and labels
                                      ↓
                         annotated image + JSON report
```

1. Streamlit receives an image and a confidence threshold.
2. The application loads the included YOLO weights and runs image inference.
3. Predictions contain a class label, confidence, and bounding-box coordinates.
4. The dashboard displays the annotated image and makes the result available to download.

Inference currently supports **still images only**. Video, live camera input, and real-time alerts are not implemented.

## Model and results

| Item | Current implementation |
| --- | --- |
| Model | Ultralytics YOLO11n, fine-tuned from pretrained weights |
| Included checkpoint | `models/best.pt` |
| Training | Five-epoch trial using the dataset described below |
| Input size | 640 pixels during training |
| Validation mAP@0.50 | **0.8715** on the recorded validation run |

The value above is a **validation result on this particular dataset**, not a test-set result or a guarantee of performance on new roads. The source includes varied image types; results may differ with location, lighting, sign design, distance and camera quality. Classes outside the 15 labels cannot be reliably recognized as their true type. A stronger independent test set and per-class error analysis are needed before comparing this model with others.

## Run locally

### Requirements

- Python **3.10 or newer**. The Docker setup uses Python 3.11.
- Git and enough disk space for Python, PyTorch and the project dependencies.
- An internet connection for the initial dependency installation.

### Setup on Windows

```powershell
git clone https://github.com/ArrowAk07/Traffic-sign-board-predictions.git
cd Traffic-sign-board-predictions

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .

streamlit run app.py
```

Open the local URL printed in the terminal. On macOS or Linux, activate the environment with `source .venv/bin/activate` instead.

The included `models/best.pt` is used by the dashboard. The first model load may take a few seconds, particularly on a CPU.

## Command-line usage

The commands below assume the virtual environment is active and the package is installed. Use the following examples with your own image and dataset paths.

### Predict an image

```powershell
signsense predict --weights models\best.pt --source "C:\path\to\road-image.jpg" --confidence 0.4
```

By default, the command writes an annotated JPEG and a JSON report under `outputs/`. Use `--output-dir` to choose another destination. Lowering `--confidence` may reveal more detections but can also increase false positives.

### Validate a dataset

```powershell
signsense validate --data "C:\path\to\dataset\data.yaml"
```

The audit checks image/label pairs, annotation rows, class IDs, and normalized coordinates. It exits with a non-zero status if it finds reported problems. The tool expects a conventional YOLO dataset with image and label directories.

### Train a model

```powershell
signsense train --data "C:\path\to\dataset\data.yaml" --epochs 60 --image-size 640 --seed 42
```

The default starting model is `yolo11n.pt`; Ultralytics may download its pretrained weights on first use. Training can take a long time on a CPU. The command prints the actual run directory; use its `weights/best.pt` for inference. Runs and datasets are excluded from Git, while the included demonstration checkpoint is tracked.

## Dataset

The included trial model was trained using the **Self Driving Cars, version 6** dataset included in the supplied project archive. The source describes the dataset as [CC BY 4.0](https://universe.roboflow.com/selfdriving-car-qtywx/self-driving-cars-lfjou/dataset/6). Retain its attribution and review the rights of individual source images before redistributing them.

The supplied YOLO export has **4,969 images**: 3,530 training, 801 validation and 638 test images. It is separate from the other image collections in the original archive. To use it locally, extract `2.Real time signs/Data more in real time/` and correct the paths in its `data.yaml` to point to the extracted `train/images`, `valid/images` and `test/images` directories.

An example dataset layout is:

```text
dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Each YOLO label row contains `class_id x_center y_center width height`, with coordinates normalized to the image dimensions. The class names and ordering in `data.yaml` must match the label IDs. Keep the test data separate from model selection and report the dataset version when publishing results.

### Train with Google Colab

The [Colab training notebook](https://colab.research.google.com/github/ArrowAk07/Traffic-sign-board-predictions/blob/main/colab-training.ipynb) walks through uploading the original archive, running a five-epoch trial, evaluating the test split and downloading the results. A GPU may be available depending on Colab capacity. The original archive is approximately 333 MB, so uploading it can take time.

## Deployment

The repository includes a `Dockerfile` and `render.yaml` for Render. The container installs CPU PyTorch, the project package, and the included weights. Render supplies the listening port via `PORT`.

To deploy your own copy, connect the GitHub repository in Render and create a **Blueprint** from the repository’s `main` branch. Render will build the Docker image and provide a public URL. Free services have resource and idle-time limits; inference speed and availability can vary.

## Project structure

```text
├── app.py                         # Streamlit interface
├── models/best.pt                 # Included trial model
├── src/signsense/
│   ├── alerts.py                  # Simple detection-to-cue rules
│   ├── cli.py                     # Command-line commands
│   ├── dataset.py                 # YOLO dataset audit
│   ├── inference.py               # Image predictions and reports
│   └── training.py                # YOLO training wrapper
├── tests/                         # Automated tests
├── colab-training.ipynb           # Cloud training walkthrough
├── Dockerfile                     # Container for deployment
├── render.yaml                    # Render Blueprint
└── pyproject.toml                 # Project configuration
```

## Development and tests

```powershell
python -m pip install -e ".[dev]"
python -m ruff check .
python -m pytest -q
```

GitHub Actions runs linting and tests on pushes and pull requests. Datasets, generated outputs, virtual environments and most model weights are excluded by `.gitignore`.

## Limitations and future improvements

- **Broader Indian sign coverage:** collect and audit properly licensed Indian road-scene data for direction, warning and missing speed-limit classes.
- **More reliable evaluation:** test on independent roads and locations, report precision and recall by class, and inspect false positives and missed signs.
- **Better small-sign performance:** investigate higher-resolution training or carefully evaluated tiling for distant signs.
- **Responsible uncertainty:** improve threshold selection and communicate when a sign may be outside the trained classes.
- **More input options:** add video and webcam support after the image workflow has been thoroughly evaluated.
- **Deployment efficiency:** measure inference latency and memory usage on Render and optimize the model if needed.

These are proposed improvements, not current features. A larger or more diverse dataset alone cannot guarantee reliable detection.

## Credits and licensing

- Dataset: [Self Driving Cars v6 on Roboflow Universe](https://universe.roboflow.com/selfdriving-car-qtywx/self-driving-cars-lfjou/dataset/6), listed as CC BY 4.0 by its provider.
- Detection framework and pretrained model: [Ultralytics](https://www.ultralytics.com/). Ultralytics software and weights have their own license terms; review them separately before use or distribution.
- Interface: [Streamlit](https://streamlit.io/).

Project code is available under the [MIT License](LICENSE). This code license does not replace the terms that apply to datasets, pretrained weights or third-party dependencies.
