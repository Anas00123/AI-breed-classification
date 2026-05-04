# Livestock Vision Studio

An end-to-end deep learning project for cattle and buffalo breed recognition from images, with a Flask inference API, a Streamlit dashboard UI, and built-in PDF reporting.

## Features

- Two-stage inference pipeline:
  - Gatekeeper model (`EfficientNet-B0`) for livestock validation.
  - Breed classifier (`EfficientNet-B3`) for final breed predictions.
- Confidence enhancement:
  - Base softmax branch.
  - Temperature-scaled branch (transformer-inspired calibration).
  - ARR branch (Adaptive Reliability Re-ranking).
  - Weighted fusion (`ARR=0.60`, `Transformer=0.40`).
- Smart prediction handling:
  - `Invalid Image` rejection for non-livestock/low gatekeeper confidence.
  - `Low Confidence` response for weak breed confidence.
  - Top-3 ranked breed predictions with score and confidence.
- Modern Streamlit UI:
  - Backend health status indicator.
  - Upload preview + image quality estimator (brightness, contrast, sharpness).
  - Camera capture inference (`st.camera_input`).
  - Prediction cards, progress bars, latency display, and analytics charts.
  - Session history with search and average confidence metric.
- Batch intelligence:
  - Multi-image batch prediction in one click.
  - Batch results table with status, confidence, quality score, and latency.
  - Batch distribution chart + status-vs-breed comparison matrix.
  - Auto best-sample selector using combined confidence and quality score.
- Export:
  - Multi-page PDF report from the UI (graphs + paginated records).
  - Separate AKTU-style project PDF generator script.

## Inference Pipeline

1. User uploads an image from the Streamlit app.
2. Flask `/predict` runs gatekeeper validation (`Buffalo`, `Cattle`, `other`).
3. If valid, breed logits are generated from `EfficientNet-B3`.
4. Logits are processed by:
   - Base softmax
   - Temperature-scaled softmax
   - ARR reweighting
5. Fusion probabilities are computed and normalized.
6. Top-3 predictions and debugging analytics are returned to UI.

## Backend API

### `GET /health`
Returns backend status.

Example response:
```json
{"status": "ok"}
```

### `POST /predict`
Accepts multipart form-data with key `file` (image).

Possible response modes:
- `prediction_type: "Invalid Image"`
- `prediction_type: "Low Confidence"`
- `prediction_type: "Breed"`

Response fields can include:
- `animal_type`
- `gatekeeper_confidence`
- `predictions` (top-k list with `breed`, `confidence`, `score`)
- `fusion_debug` (branch-level top3 and accuracy proxy)

## Project Structure

```text
app/
  server.py                 # Flask API for gatekeeper + breed + fusion inference
  streamlit_app.py          # Dashboard UI + charts + PDF export
models/
  gatekeeper_model.pt
  best_breed_classifier_b3.pt
  breed_class_names.json
scripts/
  generate_aktu_report.py   # Generates AKTU style submission PDF
src/
  train.py                  # Breed model training
  train_gatekeeper.py       # Gatekeeper training
  evaluate.py               # Model evaluation utilities
requirements.txt
README.md
COLLEGE_PROJECT_REPORT.md
AKTU_PROJECT_REPORT.pdf
```

## Installation

```bash
pip install -r requirements.txt
```

## Run the Project

Start backend API:
```bash
python app/server.py
```

Start frontend UI (new terminal):
```bash
streamlit run app/streamlit_app.py
```

Default endpoints:
- Backend: `http://127.0.0.1:5000`
- Streamlit: `http://localhost:8501`

## Using the Streamlit App

1. Upload a single image and click **Analyze Breed** for detailed prediction.
2. Optionally use **camera capture** and click **Analyze Camera Image**.
3. Use **batch uploader** to run predictions on multiple images together.
4. Review:
   - confidence charts,
   - model details,
   - batch comparison matrix,
   - auto-selected best sample.
5. Download **Full Report (PDF)** from the history section.

## Screenshots (Add Before Submission)

Add your final UI screenshots in a `screenshots/` folder and reference them below.

Suggested captures:
- Home dashboard
- Single image prediction result
- Camera capture prediction
- Batch analysis table + matrix chart
- Prediction history + PDF download section

Template:

```md
## Screenshots

### 1) Dashboard
![Dashboard](screenshots/dashboard.png)

### 2) Single Prediction
![Single Prediction](screenshots/single_prediction.png)

### 3) Camera Prediction
![Camera Prediction](screenshots/camera_prediction.png)

### 4) Batch Analysis
![Batch Analysis](screenshots/batch_analysis.png)

### 5) History and PDF Report
![History and PDF](screenshots/history_pdf.png)
```

## Generate AKTU-Style PDF Report

```bash
python scripts/generate_aktu_report.py
```

Output:
- `AKTU_PROJECT_REPORT.pdf` (in project root)

## Model and Threshold Configuration

Defined in `app/server.py`:
- `GK_ACCEPT_THRESHOLD = 0.60`
- `BREED_MIN_CONFIDENCE = 0.35`
- `ARR_WEIGHT = 0.60`
- `TRANSFORMER_WEIGHT = 0.40`

## Tips for Better Predictions

- Use clear side-profile cattle/buffalo images.
- Avoid heavy blur and low-light images.
- Keep the animal centered in the frame.
- Use JPG/PNG formats only.
- Prefer high-contrast images for better quality score and model confidence.

## Tech Stack

- Python
- Flask
- Streamlit
- PyTorch / Torchvision
- Pillow
- Matplotlib
- Requests
- NumPy / scikit-learn / tqdm
