import io

import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.main import MODELS, app
from src.data import eval_tfm
from src.model import build_model

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


def _img_bytes():
    arr = (np.random.rand(300, 300) * 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_preprocessing_shape():
    img = Image.fromarray((np.random.rand(256, 256) * 255).astype("uint8"))
    assert eval_tfm(img).shape == (3, 224, 224)


def test_model_forward():
    m = build_model(4, pretrained=False).eval()
    assert m(torch.randn(1, 3, 224, 224)).shape == (1, 4)


def test_health_and_predict():
    MODELS["brain"] = (build_model(4, pretrained=False).eval(), CLASSES)
    client = TestClient(app)  # no startup -> uses injected dummy model
    assert client.get("/health").status_code == 200
    r = client.post("/predict/brain", files={"file": ("a.png", _img_bytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in CLASSES
    assert len(body["gradcam_png_b64"]) > 100
    MODELS.clear()


def test_rejects_bad_input():
    client = TestClient(app)
    assert client.post("/predict/unknown", files={"file": ("a.png", b"x")}).status_code == 404
    MODELS["brain"] = (build_model(4, pretrained=False).eval(), CLASSES)
    assert client.post("/predict/brain", files={"file": ("a.png", b"notanimage")}).status_code == 400
    MODELS.clear()
