# OncoScan AI

End-to-end tumor classification for **brain MRI** and **breast ultrasound** images, with
**Grad-CAM** heatmaps showing which regions drove each prediction. Served through FastAPI and a
Streamlit UI, containerized with Docker, and deployed to Google Kubernetes Engine (GKE) through a
GitLab CI/CD pipeline.

> **Research and educational use only. Not a medical device and not a diagnostic tool.**
> Predictions must never replace review by a qualified clinician.

## Architecture

```mermaid
flowchart LR
    A[Data Acquisition<br/>Kaggle] --> B[Preprocessing<br/>resize, normalize, augment]
    B --> C[Model Development<br/>ResNet50 transfer learning]
    C --> D[Training]
    D --> E[Evaluation<br/>metrics, confusion matrix, Grad-CAM]
    E --> F[GitLab CI/CD]
    F --> G[Docker images<br/>Artifact Registry]
    G --> H[GKE Autopilot]
    H --> I[FastAPI]
    I --> J[Streamlit UI]
    J --> K[Prediction + heatmap]
```

## Datasets

| Task | Dataset | Classes |
|---|---|---|
| Brain MRI | Brain Tumor MRI Dataset (Kaggle, M. Nickparvar) | glioma, meningioma, pituitary, no tumor |
| Breast ultrasound | Breast Ultrasound Images Dataset, BUSI (Kaggle) | benign, malignant, normal |

Two separate models are trained, one per scan type. Brain uses the dataset's own `Training` and
`Testing` folders (training data is split 85/15 into train/validation). BUSI has no official split, so it
is split 70/15/15 per class with a fixed seed.

## Model

- ResNet50 pretrained on ImageNet, final layer replaced with Dropout(0.3) + Linear.
- Grayscale-to-3-channel, resize to 224x224, light augmentation (rotation, flip, brightness/contrast).
- AdamW (lr 1e-4), cosine schedule, class-weighted cross-entropy; best validation checkpoint kept.
- Explainability: Grad-CAM on the last ResNet block (`layer4[-1]`).

## Results (held-out test sets)

### Brain MRI: accuracy 95.0%, macro ROC-AUC 0.990 (1,600 images)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| glioma | 0.994 | 0.823 | 0.900 |
| meningioma | 0.893 | 0.985 | 0.937 |
| no tumor | 0.935 | 1.000 | 0.966 |
| pituitary | 0.993 | 0.993 | 0.993 |

![Brain confusion matrix](docs/brain_confusion_matrix.png)

### Breast ultrasound: accuracy 87.1%, macro ROC-AUC 0.935 (116 images)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| benign | 0.871 | 0.939 | 0.904 | 65 |
| malignant | 0.867 | 0.839 | 0.853 | 31 |
| normal | 0.875 | 0.700 | 0.778 | 20 |

![Breast confusion matrix](docs/breast_confusion_matrix.png)

## Known limitations

- **Glioma recall is 82%.** A meaningful share of gliomas are predicted as meningioma or as
  "no tumor". Missed tumors are the costliest error in this setting, and this is the main weakness
  to address in future versions.
- **The breast test set is tiny** (116 images, only 20 `normal`, 31 `malignant`). One image moves a
  class metric by 3-5 points, so these figures are noisy.
- **No patient-level splitting.** Neither dataset publishes patient IDs, so near-duplicate slices from
  one patient may appear across splits, which can inflate metrics.
- **Single-source public data.** No external validation on other scanners, hospitals or populations.
  Performance on real clinical data is unknown and is likely to be lower.
- Predictions below 70% confidence are flagged `needs_review`; confidence is not calibrated.
- Grad-CAM is a heuristic, not proof the model reasons like a clinician. Check heatmaps for shortcuts
  (for example, highlighting borders or annotations instead of lesions).

## Project structure

```
src/        data.py, model.py, train.py, evaluate.py, gradcam.py
app/        main.py (FastAPI), ui.py (Streamlit)
scripts/    prepare_data.py, gcp_setup.sh
k8s/        deployment.yaml (API), ui.yaml (UI)
tests/      pytest suite
```

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
# GPU: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

python scripts/prepare_data.py --kind brain  --src raw/brain  --dst data/brain
python scripts/prepare_data.py --kind breast --src raw/breast --dst data/breast

python -m src.train    --data data/brain  --out models/brain_model.pt
python -m src.train    --data data/breast --out models/breast_model.pt
python -m src.evaluate --data data/brain  --model models/brain_model.pt
python -m src.evaluate --data data/breast --model models/breast_model.pt

uvicorn app.main:app --reload     # http://localhost:8000/docs
streamlit run app/ui.py           # http://localhost:8501
pytest tests/
```

Or: `docker compose up --build`

## API

| Endpoint | Description |
|---|---|
| `GET /health` | Status and which models are loaded |
| `POST /predict/{brain\|breast}` | Upload an image, returns prediction, confidence, class probabilities, `needs_review` flag and a base64 Grad-CAM overlay |

## Deployment (GCP)

1. GitLab CI runs tests, builds the API and UI images and pushes them to Artifact Registry.
2. The deploy job applies `k8s/` to a GKE Autopilot cluster.
3. Model weights are not baked into the image: pods download them from a GCS bucket
   (`MODEL_GCS_URI`) at startup using Workload Identity.
4. Required GitLab CI/CD variables: `GCP_PROJECT`, `GCP_SA_KEY`.

## Roadmap

- Improve glioma recall (longer training, EfficientNet, stronger augmentation).
- Patient-level splits and external validation.
- Confidence calibration (temperature scaling) and drift monitoring.
- HTTPS ingress and authentication.
- DICOM input with metadata stripping.

## Disclaimer

This project is for research and learning. It has not been clinically validated or approved by any
regulator, and must not be used to make medical decisions.