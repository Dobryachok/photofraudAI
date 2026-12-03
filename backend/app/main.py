"""photofraudAI prototype API."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from app.db import init_db, list_checks
from app.pipeline.run import analyze_image

MAX_BYTES = 15 * 1024 * 1024
ALLOWED_TYPES = {
    "image/jpeg": {b"\xff\xd8\xff"},
    "image/jpg": {b"\xff\xd8\xff"},
    "image/png": {b"\x89PNG"},
    "image/webp": {b"RIFF"},
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(title="photofraudAI", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/v1/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/v1/history")
def history(limit: int = 8) -> dict:
    safe_limit = max(1, min(limit, 30))
    return {"items": list_checks(safe_limit)}


@app.post("/api/v1/analyze")
async def analyze(file: UploadFile = File(...)) -> dict:
    payload = await file.read()
    filename = file.filename or "photo"
    if not payload:
        raise HTTPException(status_code=400, detail="Файл пустой.")
    if len(payload) > MAX_BYTES:
        raise HTTPException(status_code=400, detail="Файл больше 15 МБ.")
    if not _accepted(payload, file.content_type):
        raise HTTPException(status_code=400, detail="Нужен файл JPG, PNG или WebP.")
    try:
        with Image.open(io.BytesIO(payload)) as probe:
            probe.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Не удалось прочитать изображение.") from exc

    try:
        return analyze_image(payload, filename)
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Не удалось прочитать изображение.") from exc


def _accepted(payload: bytes, content_type: str | None) -> bool:
    kind = (content_type or "").split(";")[0].strip().lower()
    if kind in ALLOWED_TYPES:
        return any(payload.startswith(magic) for magic in ALLOWED_TYPES[kind])
    return payload.startswith((b"\xff\xd8\xff", b"\x89PNG")) or (
        payload.startswith(b"RIFF") and payload[8:12] == b"WEBP"
    )
