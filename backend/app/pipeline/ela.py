"""Localized JPEG anomaly.

Recompression at the file's own quality is ignored: its error is almost zero
everywhere and would look like a finding. Among the other qualities we look for
a large smooth patch whose error is much lower than the rest of the frame.
Ordinary photos have a few quiet blocks; a pasted blur covers a whole region.
"""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

MAX_SIDE = 512
BLOCK = 16
QUALITIES = (60, 75, 85, 92)
QUIET = 0.38
# Real photos in the calibration set stay under 0.01 of windows this quiet.
FRACTION_FLOOR = 0.035


def analyze(image: Image.Image, source_format: str | None) -> dict:
    rgb_image = image.convert("RGB")
    rgb_image.thumbnail((MAX_SIDE, MAX_SIDE))
    rgb = np.asarray(rgb_image, dtype=np.float32)
    texture = _texture(rgb.mean(axis=2))

    best: dict | None = None
    for quality in QUALITIES:
        measured = _measure(rgb, texture, quality)
        if measured is None:
            continue
        if best is None or measured["fraction"] > best["fraction"]:
            best = measured

    fraction = 0.0 if best is None else best["fraction"]
    ratio = None if best is None else best["ratio"]
    if best is not None and fraction >= FRACTION_FLOOR and best["p10"] < 0.46:
        score = int(np.clip((fraction - FRACTION_FLOOR) / 0.12 * 100, 0, 100))
    else:
        score = 0

    is_jpeg = (source_format or "").upper() in {"JPEG", "JPG"}
    if not is_jpeg:
        score = int(score * 0.65)

    heatmap = _heatmap_png(ratio, score)
    if score >= 45:
        explanation = (
            f"Крупный участок кадра сжимается заметно тише остального "
            f"({fraction:.0%} окон). Так выглядит вставленная размытая или гладкая заплатка."
        )
    elif score >= 18:
        explanation = (
            f"Есть заметное пятно с чужим сжатием ({fraction:.0%} окон). "
            "Для уверенной правки этого мало, но на карте участок виден."
        )
    else:
        explanation = (
            "Ошибки сжатия распределены по кадру ровно. "
            "Крупной вставки с чужим качеством не видно."
        )
    return {
        "score": score,
        "explanation": explanation,
        "heatmap_png_base64": heatmap,
        "source_is_jpeg": is_jpeg,
        "window_ratio": None if best is None else round(best["p10"], 3),
    }


def _texture(gray: np.ndarray) -> np.ndarray:
    horizontal = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    vertical = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    return horizontal + vertical


def _jpeg_error(rgb: np.ndarray, quality: int) -> np.ndarray:
    buffer = io.BytesIO()
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    recompressed = np.asarray(Image.open(buffer).convert("RGB"), dtype=np.float32)
    return np.mean((rgb - recompressed) ** 2, axis=2)


def _measure(rgb: np.ndarray, texture: np.ndarray, quality: int) -> dict | None:
    error = _jpeg_error(rgb, quality)
    # The quality the file was already saved at produces almost no error.
    if float(np.median(error)) < 0.8 and float(np.percentile(error, 90)) < 2.5:
        return None
    height, width = error.shape
    trimmed_h = height - height % BLOCK
    trimmed_w = width - width % BLOCK
    view_h = trimmed_h // BLOCK
    view_w = trimmed_w // BLOCK
    if view_h < 6 or view_w < 6:
        return None
    error_blocks = error[:trimmed_h, :trimmed_w].reshape(view_h, BLOCK, view_w, BLOCK).mean(axis=(1, 3))
    texture_blocks = texture[:trimmed_h, :trimmed_w].reshape(view_h, BLOCK, view_w, BLOCK).mean(axis=(1, 3))
    error_blocks = error_blocks[1:-1, 1:-1]
    texture_blocks = texture_blocks[1:-1, 1:-1]
    floor = max(float(np.percentile(texture_blocks, 30)), 1.5)
    mask = texture_blocks >= floor
    normalized = error_blocks / (texture_blocks + 4.0)
    usable = normalized[mask]
    if usable.size < 12:
        return None
    median = float(np.median(usable)) + 1e-6
    ratio = np.where(mask, normalized / median, np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(np.nan_to_num(ratio, nan=0.0), (3, 3))
    covered = np.lib.stride_tricks.sliding_window_view(mask, (3, 3))
    covered_mean = covered.mean(axis=(2, 3))
    # Empty slices of the mask must not count as a quiet window.
    means = windows.sum(axis=(2, 3)) / np.maximum(covered.sum(axis=(2, 3)), 1)
    valid = means[covered_mean >= 0.66]
    if valid.size < 8:
        return None
    fraction = float(np.mean(valid < QUIET))
    return {
        "fraction": fraction,
        "p10": float(np.percentile(valid, 10)),
        "ratio": np.where(np.isfinite(ratio), ratio, 1.0),
    }


def _heatmap_png(ratio: np.ndarray | None, score: int) -> str:
    if ratio is None or score < 18:
        rgba = np.zeros((8, 8, 4), dtype=np.uint8)
    else:
        anomaly = np.clip((QUIET + 0.15 - ratio) / 0.4, 0, 1)
        anomaly = np.repeat(np.repeat(anomaly, BLOCK, axis=0), BLOCK, axis=1)
        alpha = np.clip(anomaly * 210, 0, 210).astype(np.uint8)
        alpha = (alpha // 30) * 30
        color = (_colorize(anomaly) // 24) * 24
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
    flat = np.asarray(gray, dtype=np.float32).reshape(-1)
    index = np.clip(np.searchsorted(positions, flat, side="right") - 1, 0, len(positions) - 2)
    span = positions[index + 1] - positions[index]
    local = (flat - positions[index]) / np.maximum(span, 1e-6)
    mixed = stops[index] + (stops[index + 1] - stops[index]) * local[:, None]
    return mixed.reshape(*gray.shape, 3).astype(np.uint8)
