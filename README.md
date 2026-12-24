# AI-Based Abnormal Event Detection

Real-time computer vision system that watches CCTV or recorded video and flags four kinds of abnormal events: **accidents, fights, chain snatching and kidnapping**. When an event is detected it draws the detection on screen, plays an audio alert, records the clip and uploads it to the cloud, where authorised users (police, hospital, local authority) review it from a web dashboard.

Built as a final-year B.E. (AI & ML) project.

## About

AI-Based Abnormal Event Detection is a computer-vision project designed to identify unusual or dangerous activity in live camera feeds and recorded videos. It uses a YOLOv8 object-detection model to monitor CCTV footage for accidents, fights, chain snatching and kidnapping.

When an incident is detected, the system highlights it in the video stream, raises an audio alert, saves a short video clip and sends the evidence to the web dashboard. The dashboard allows authorised users to review recorded events and quickly identify the event type, date, time and location.

The project combines real-time video processing, deep learning, alert generation and incident review in one Flask-based application. It was developed as a final-year B.E. (AI & ML) project to demonstrate how AI-assisted surveillance can support faster emergency response.

<!-- Add a demo GIF here: a 5–10 second clip of a detection with the bounding box and label visible. -->
<!-- ![Demo](docs/demo.gif) -->

---

## How it works

```
 Video source (CCTV / RTSP / file)
            │
            ▼
   OpenCV frame capture
            │
            ▼
   YOLOv8 detector (4 classes)  ──► per-class confidence thresholds
            │
            ├──► bounding box + label drawn on frame ──► live stream in Flask
            │
            └──► event detected
                    ├── audio alert (pygame)
                    ├── clip recorded (OpenCV VideoWriter, .mp4)
                    └── clip uploaded to Cloudinary
                                │
                                ▼
                 Flask dashboard (login) lists and replays clips, newest first
```

**Per-class confidence thresholds** cut false alarms on the noisier classes:

| Class           | Threshold |
|-----------------|-----------|
| Chain snatching | 0.60      |
| Kidnapping      | 0.50      |
| Fighting        | 0.50      |
| Accident        | 0.40      |

Saved clips are named `<event>_<date>_<time>_<location>.mp4`, so the dashboard can sort and filter them.

---

## Model and training

| Setting      | Value                                |
|--------------|--------------------------------------|
| Base model   | YOLOv8n (Ultralytics), pretrained    |
| Classes      | accident, fight, chain_snatching, kidnapping |
| Images       | 26,267 (21,939 train / 4,328 val)    |
| Epochs       | 50                                   |
| Image size   | 640                                  |
| Batch size   | 16                                   |
| Hardware     | NVIDIA GPU (CUDA)                    |

### Results (validation set, final epoch)

| Metric      | Value |
|-------------|-------|
| Precision   | 0.62  |
| Recall      | 0.63  |
| mAP@0.5     | 0.62  |
| mAP@0.5:0.95| 0.35  |

Training curves, confusion matrices and sample predictions are in `runs/combined_incidents/yolov8_incident_detector2/`.

> These metrics are for the YOLOv8n run above. The web app loads `best.pt` from the repository root, which is a separate, larger set of weights.

### Dataset

Four public datasets from Roboflow Universe, merged and re-labelled into one 4-class dataset (`datasets/combined_incidents/`):

| Event           | Source | License |
|-----------------|--------|---------|
| Fight           | [violence-detection](https://universe.roboflow.com/school-zmthx/violence-detection-w2xnz/dataset/4) | CC BY 4.0 |
| Kidnapping      | [kidnapannotation](https://universe.roboflow.com/helwan-fhf2m/kidnapannotation/dataset/5) | CC BY 4.0 |
| Chain snatching | [chain-snacthing](https://universe.roboflow.com/rathinam-college-of-arts-and-science-fk4qx/chain-snacthing/dataset/2) | CC BY 4.0 |
| Accident        | Roboflow Universe accident dataset (`datasets/accident-dataset/`) | see source |

---

## Project structure

```
├── flaskapp.py          # Flask web app: login, live stream, clip dashboard
├── YOLO_Video.py        # Detection loop: inference, alerts, recording, upload
├── train.py             # YOLOv8 training on the combined dataset
├── evaluate.py          # Per-class precision / recall / mAP and inference speed (FPS)
├── videoToFrames.py     # Extracts frames from videos for labelling
├── test_surveillance.py # pytest scenarios (detection, false alarms, retries, login)
├── templates/           # HTML pages (login, dashboard, stream)
├── static/              # CSS, images
├── datasets/            # Dataset configs (data.yaml per source + combined)
└── runs/                # Training and validation outputs
```

---

## Setup

**Requirements:** Python 3.10+, an NVIDIA GPU for training (inference also runs on CPU, slower), a free [Cloudinary](https://cloudinary.com) account.

```bash
git clone https://github.com/Maroofshaikh43/AI-Based-Abnormal-Event-Detection.git
cd AI-Based-Abnormal-Event-Detection

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install ultralytics opencv-python flask flask-wtf wtforms cloudinary pygame pyyaml scikit-learn
```

Model weights (`*.pt`) are stored with Git LFS:

```bash
git lfs install
git lfs pull
```

### Configure credentials

Set these as environment variables (never commit them):

```bash
export CLOUDINARY_CLOUD_NAME=your_cloud_name
export CLOUDINARY_API_KEY=your_api_key
export CLOUDINARY_API_SECRET=your_api_secret
export FLASK_SECRET_KEY=any_long_random_string
```

---

## Usage

**Run the web app**

```bash
python flaskapp.py
```

Open `http://localhost:5000`, log in, and start a stream from a video file or camera.

**Train**

```bash
python train.py
```

**Evaluate (per-class metrics and FPS)**

```bash
python evaluate.py
```

---

## Limitations and next steps

- **Overfitting:** training loss keeps falling while validation classification loss stays high, so the model generalises less well than the training curves suggest. More varied footage and stronger augmentation are the next step.
- **Small chain-snatching set:** this class has far fewer images than the others, which hurts its recall. It needs more data or class-balanced sampling.
- **Model size:** YOLOv8n was chosen for speed. A larger model (YOLOv8s/m) should raise mAP at some cost in FPS.
- **Frame-level detection:** each frame is judged on its own. Events like fights and kidnappings unfold over time, so a temporal model (tracking + action recognition) would cut false alarms.

---

## Tech stack

Python · YOLOv8 (Ultralytics) · PyTorch · OpenCV · Flask · Cloudinary · pygame · pytest
