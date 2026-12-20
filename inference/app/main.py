from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Histogram

from .model_arch import build_model, transform_image

MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))
CHECKPOINT = MODEL_DIR / "best_model.pth"
LABELS_FILE = MODEL_DIR / "labels.json"
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "224"))
LOW_CONFIDENCE_THRESHOLD = float(os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.60"))
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "8")) * 1024 * 1024)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(title="AgroLeaf AI Inference Service", version="1.0.0")
Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)
INFERENCE_SECONDS = Histogram("agroleaf_model_inference_seconds", "Model inference duration in seconds")
model = None
class_names: list[str] = []
load_error: str | None = None


@app.on_event("startup")
def load_model():
    global model, class_names, load_error
    try:
        if not CHECKPOINT.exists() or not LABELS_FILE.exists():
            raise FileNotFoundError(f"Model files not found in {MODEL_DIR}")
        labels = json.loads(LABELS_FILE.read_text(encoding="utf-8"))
        class_names = labels["class_names"]
        if len(class_names) != 38:
            raise ValueError(f"Expected 38 class names, found {len(class_names)}")
        model_instance = build_model(num_classes=len(class_names))
        try:
            state = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
        except TypeError:
            state = torch.load(CHECKPOINT, map_location=DEVICE)
        model_instance.load_state_dict(state)
        model_instance.to(DEVICE)
        model_instance.eval()
        model = model_instance
        load_error = None
    except Exception as exc:  # Keep process alive; readiness reports the missing model.
        model = None
        load_error = str(exc)
        print(f"MODEL LOAD ERROR: {load_error}", flush=True)


@app.get("/health/live")
def live():
    return {"status": "alive", "service": "inference"}


@app.get("/health/ready")
def ready():
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model not ready: {load_error or 'unknown error'}")
    return {"status": "ready", "num_classes": len(class_names), "device": str(DEVICE)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model belum tersedia. Jalankan training dan pasang checkpoint: {load_error}")
    if file.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(status_code=415, detail="Format file harus JPG atau PNG.")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="File kosong.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Ukuran gambar terlalu besar.")
    try:
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Gambar tidak dapat dibaca.") from exc

    tensor = transform_image(image, IMAGE_SIZE).unsqueeze(0).to(DEVICE)
    start = time.perf_counter()
    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
    duration = time.perf_counter() - start
    INFERENCE_SECONDS.observe(duration)
    top_values, top_indices = torch.topk(probabilities, k=min(3, len(class_names)))
    top_predictions = [
        {"class_name": class_names[int(index)], "confidence": float(value)}
        for value, index in zip(top_values.cpu().tolist(), top_indices.cpu().tolist())
    ]
    best = top_predictions[0]
    warning = None
    if best["confidence"] < LOW_CONFIDENCE_THRESHOLD:
        warning = "Confidence rendah. Ulangi foto dengan pencahayaan baik atau konfirmasi kepada penyuluh/ahli."
    return {
        "predicted_class": best["class_name"],
        "confidence": best["confidence"],
        "top_predictions": top_predictions,
        "warning": warning,
        "inference_ms": round(duration * 1000, 2),
        "scope": "Skrining awal untuk 38 kelas PlantVillage; bukan diagnosis ahli.",
    }
