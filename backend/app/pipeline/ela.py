"""Error Level Analysis heatmap and a localized-edit score."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

MAX_SIDE = 1400
JPEG_QUALITY = 90


def analyze(image: Image.Image, source_format: str | None) -> dict:
    rgb = image.convert("RGB")
    rgb.thumbnail((MAX_SIDE, MAX_SIDE))
    original = np.asarray(rgb, dtype=np.float32)

    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    buffer.seek(0)
    recompressed = np.asarray(Image.open(buffer).convert("RGB"), dtype=np.float32)

    error = np.max(np.abs(original - recompressed), axis=2)
    block = 16
    height, width = error.shape
    trimmed_h = height - height % block
    trimmed_w = width - width % block
    tiles = error[:trimmed_h, :trimmed_w].reshape(
        trimmed_h // block, block, trimmed_w // block, block
    )
    block_means = tiles.mean(axis=(1, 3))
    median = float(np.median(block_means)) + 1e-3
    low = float(np.percentile(block_means, 10))
    high = float(np.percentile(block_means, 90))
    spread = max(high - median, median - low)
    ratio = spread / median

    score = int(np.clip((ratio - 0.18) / 0.55 * 100, 0, 100))
    is_jpeg = (source_format or "").upper() in {"JPEG", "JPG"}
    if not is_jpeg:
        score = int(score * 0.5)

    heatmap = _heatmap_png(error)
    if not is_jpeg:
        explanation = (
            "Файл не JPEG: его сначала сжали в JPEG с качеством 90. "
            f"Неравномерность блоков {ratio:.2f}. Для PNG и WebP карта слабее указывает на правку."
        )
    elif score >= 50:
        explanation = (
            f"Ошибки сжатия собраны в отдельных блоках (неравномерность {ratio:.2f}). "
            "Так выглядят вставка или локальная ретушь после исходного сохранения."
        )
    else:
        explanation = (
            f"Ошибки сжатия распределены довольно ровно (неравномерность {ratio:.2f}). "
            "Очага локальной вставки не видно."
        )
    return {
        "score": score,
        "explanation": explanation,
        "heatmap_png_base64": heatmap,
        "source_is_jpeg": is_jpeg,
    }


def _heatmap_png(error: np.ndarray) -> str:
    # Absolute scale: a normal JPEG differs by only a few levels after recompression.
    # Those levels stay transparent so the map does not paint noise as a finding.
    gray = np.clip((error - 5.0) / 20.0, 0, 1)
    alpha = np.clip(gray * 220, 0, 220).astype(np.uint8)
    alpha = (alpha // 20) * 20
    color = (_colorize(gray) // 24) * 24
    rgba = np.dstack([color, alpha])
    image = Image.fromarray(rgba, mode="RGBA")
    image.thumbnail((420, 420))
    output = io.BytesIO()
    image.save(output, format="PNG", optimize=True)
    return base64.b64encode(output.getvalue()).decode("ascii")


def _colorize(gray: np.ndarray) -> np.ndarray:
    stops = np.array(
        [
            [18, 52, 140],
            [24, 168, 214],
            [246, 208, 46],
            [236, 104, 28],
            [176, 24, 36],
        ],
        dtype=np.float32,
    )
    positions = np.array([0.0, 0.32, 0.58, 0.8, 1.0], dtype=np.float32)
    flat = gray.reshape(-1)
    index = np.searchsorted(positions, flat, side="right") - 1
    index = np.clip(index, 0, len(positions) - 2)
    span = positions[index + 1] - positions[index]
    local = (flat - positions[index]) / np.maximum(span, 1e-6)
    left = stops[index]
    right = stops[index + 1]
    mixed = left + (right - left) * local[:, None]
    return mixed.reshape(*gray.shape, 3).astype(np.uint8)
