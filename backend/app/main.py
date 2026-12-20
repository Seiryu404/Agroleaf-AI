from __future__ import annotations

import io
import os
from datetime import timezone

import requests
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator
from PIL import Image, UnidentifiedImageError
from sqlalchemy import text
from sqlalchemy.orm import Session

from .database import Base, engine, get_db
from .models import PredictionHistory

MODEL_SERVICE_URL = os.getenv("MODEL_SERVICE_URL", "http://localhost:8001").rstrip("/")
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "8")) * 1024 * 1024)
ALLOWED_TYPES = {"image/jpeg", "image/png"}

app = FastAPI(title="AgroLeaf AI Backend API", version="1.0.0", description="API for leaf image prediction and prediction history.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["*"])
Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)


@app.on_event("startup")
def startup():
    # Ensure the application history table exists. For production, replace with Alembic migrations.
    Base.metadata.create_all(bind=engine)


@app.get("/health/live")
def live():
    return {"status": "alive", "service": "backend"}


@app.get("/health/ready")
def ready(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        model_health = requests.get(f"{MODEL_SERVICE_URL}/health/ready", timeout=2)
        model_health.raise_for_status()
        return {"status": "ready", "database": "ok", "model_service": "ok"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Dependency not ready: {exc}") from exc


@app.get("/api/health")
def api_health():
    return {"application": "AgroLeaf AI", "status": "running"}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Format file harus JPG atau PNG.")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="File kosong.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Ukuran gambar melebihi {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    try:
        with Image.open(io.BytesIO(content)) as image:
            image.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Isi file bukan gambar yang valid.") from exc

    try:
        response = requests.post(
            f"{MODEL_SERVICE_URL}/predict",
            files={"file": (file.filename or "leaf-image", content, file.content_type)},
            timeout=(5, 90),
        )
        response.raise_for_status()
        result = response.json()
    except requests.RequestException as exc:
        raise HTTPException(status_code=503, detail=f"Model inference service tidak tersedia: {exc}") from exc

    record = PredictionHistory(
        original_filename=(file.filename or "leaf-image")[:255],
        predicted_class=result["predicted_class"],
        confidence=float(result["confidence"]),
        top_predictions=result.get("top_predictions", []),
        warning=result.get("warning"),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return {"id": record.id, **result, "created_at": record.created_at.replace(tzinfo=timezone.utc).isoformat()}


@app.get("/api/history")
def history(limit: int = 20, db: Session = Depends(get_db)):
    limit = max(1, min(limit, 100))
    rows = db.query(PredictionHistory).order_by(PredictionHistory.created_at.desc()).limit(limit).all()
    return [
        {
            "id": row.id,
            "filename": row.original_filename,
            "predicted_class": row.predicted_class,
            "confidence": row.confidence,
            "top_predictions": row.top_predictions,
            "warning": row.warning,
            "created_at": row.created_at.replace(tzinfo=timezone.utc).isoformat(),
        }
        for row in rows
    ]
