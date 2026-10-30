import io
import os
from contextlib import asynccontextmanager

import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from src.data import eval_tfm
from src.gradcam import explain
from src.model import load_checkpoint

MODEL_DIR = os.getenv("MODEL_DIR", "models")
MODEL_GCS_URI = os.getenv("MODEL_GCS_URI")  # e.g. gs://my-bucket/oncoscan/v1
LOW_CONF = float(os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.70"))
MAX_BYTES = 10 * 1024 * 1024
SCANS = ["brain", "breast"]

MODELS: dict = {}


def _download_from_gcs():
    from google.cloud import storage
    bucket_name, _, prefix = MODEL_GCS_URI.removeprefix("gs://").partition("/")
    client = storage.Client()
    os.makedirs(MODEL_DIR, exist_ok=True)
    for scan in SCANS:
        blob = client.bucket(bucket_name).blob(f"{prefix}/{scan}_model.pt".lstrip("/"))
        if blob.exists():
            blob.download_to_filename(f"{MODEL_DIR}/{scan}_model.pt")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if MODEL_GCS_URI:
        _download_from_gcs()
    for scan in SCANS:
        path = f"{MODEL_DIR}/{scan}_model.pt"
        if os.path.exists(path):
            MODELS[scan] = load_checkpoint(path)
            print(f"loaded {scan} model")
        else:
            print(f"WARNING: {path} not found, /predict/{scan} disabled")
    yield
    MODELS.clear()


app = FastAPI(title="OncoScan AI", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": list(MODELS)}


@app.post("/predict/{scan_type}")
async def predict(scan_type: str, file: UploadFile = File(...)):
    if scan_type not in MODELS:
        raise HTTPException(404, f"No model loaded for '{scan_type}'")
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "File too large (max 10 MB)")
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Invalid image file")

    model, classes = MODELS[scan_type]
    x = eval_tfm(img).unsqueeze(0)
    with torch.no_grad():
        probs = F.softmax(model(x), 1)[0]
    idx = int(probs.argmax())
    conf = float(probs[idx])
    return {
        "prediction": classes[idx],
        "confidence": conf,
        "needs_review": conf < LOW_CONF,
        "probabilities": {c: float(p) for c, p in zip(classes, probs)},
        "gradcam_png_b64": explain(model, x, img, idx),
        "disclaimer": "Research use only. Not a medical diagnosis.",
    }
