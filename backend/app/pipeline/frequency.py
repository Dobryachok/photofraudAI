"""FFT / power-spectrum peak check for periodic generation artifacts."""

from __future__ import annotations

import numpy as np
from PIL import Image

ANALYSIS_SIZE = 256
# 8x8 JPEG blocks land on these bins of a 256-px spectrum.
JPEG_HARMONICS = (32, 64, 96, 128)


def analyze(image: Image.Image) -> dict:
    gray = np.asarray(image.convert("L").resize((ANALYSIS_SIZE, ANALYSIS_SIZE)), dtype=np.float32)
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = np.abs(spectrum)
    profile = _radial_profile(magnitude)
    log_profile = np.log1p(profile)
    smooth = np.convolve(log_profile, np.ones(9) / 9, mode="same")
    residual = log_profile - smooth
    residual[:6] = 0
    residual[-4:] = 0

    peak_index = int(np.argmax(residual))
    peak = float(residual[peak_index])
    jpeg_aligned = any(abs(peak_index - harmonic) <= 2 for harmonic in JPEG_HARMONICS)
    if jpeg_aligned:
        peak *= 0.35

    score = int(np.clip((peak - 0.18) / 0.9 * 100, 0, 100))
    if jpeg_aligned and score < 55:
        explanation = (
            f"Самый заметный пик спектра совпадает с сеткой JPEG 8×8 (бин {peak_index}). "
            "Такой пик бывает у обычного сжатого фото и слабо говорит о генерации."
        )
    elif jpeg_aligned:
        explanation = (
            f"Пик на бине {peak_index} попадает в сетку JPEG, но он сильнее, чем у обычного снимка "
            f"(остаток {peak:.2f}). Это всё ещё глобальный признак, не карта."
        )
    elif score >= 55:
        explanation = (
            f"В спектре есть периодический пик (бин {peak_index}, остаток {peak:.2f}), "
            "который не объясняется обычной JPEG-сеткой. Это глобальный признак, не карта."
        )
    else:
        explanation = (
            "Спектр близок к естественному спаду мощности: выраженных пиков генерации не видно."
        )
    return {"score": score, "explanation": explanation, "peak_bin": peak_index, "jpeg_aligned": jpeg_aligned}


def _radial_profile(magnitude: np.ndarray) -> np.ndarray:
    height, width = magnitude.shape
    cy, cx = height // 2, width // 2
    yy, xx = np.ogrid[:height, :width]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2).astype(np.int32)
    limit = min(cy, cx)
    sums = np.bincount(radius.ravel(), weights=magnitude.ravel(), minlength=limit + 1)
    counts = np.bincount(radius.ravel(), minlength=limit + 1)
    return sums[:limit] / np.maximum(counts[:limit], 1)
