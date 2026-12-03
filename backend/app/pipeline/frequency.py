"""Spectral check for a sharp periodic grid in the high-pass residual.

Food photos and ordinary JPEG noise have a lumpy residual spectrum. A synthetic
grid or a strong screen pattern leaves one peak far above that lump. Mild
upsampling overlaps real photos, so it is not scored.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

CROP = 448
# Peaks measured on ordinary JPEGs stay under ~35. Scoring starts above that.
PEAK_FLOOR = 100.0


def analyze(image: Image.Image) -> dict:
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    gray = _center_crop(gray, CROP)
    peak = _periodicity(gray)
    score = int(np.clip((peak - PEAK_FLOOR) / 180.0 * 100, 0, 100))
    if score >= 55:
        explanation = (
            f"В высокочастотном остатке есть узкий периодический пик (сила {peak:.0f}). "
            "Так выглядит синтетическая сетка или экран, а не текстура обычного снимка."
        )
    elif score >= 25:
        explanation = (
            f"Периодичность остатка повышенная (сила {peak:.0f}), но до сетки генератора не дотягивает."
        )
    else:
        explanation = "Спектр остатка без узкой сетки: на генерацию по этому признаку не похоже."
    return {"score": score, "explanation": explanation, "peak": round(peak, 2)}


def _center_crop(gray: np.ndarray, size: int) -> np.ndarray:
    height, width = gray.shape
    side = min(size, height, width)
    top = (height - side) // 2
    left = (width - side) // 2
    return gray[top : top + side, left : left + side]


def _periodicity(gray: np.ndarray) -> float:
    if gray.shape[0] < 32 or gray.shape[1] < 32:
        return 0.0
    peaks = [_axis_peak(gray), _axis_peak(gray.T)]
    return float(max(peaks))


def _axis_peak(gray: np.ndarray) -> float:
    derivative = gray[:, 2:] - 2.0 * gray[:, 1:-1] + gray[:, :-2]
    spectrum = np.mean(np.abs(np.fft.rfft(derivative, axis=1)), axis=0)
    if spectrum.size < 20:
        return 0.0
    spectrum = spectrum[4:-2]
    smooth = np.convolve(spectrum, np.ones(11) / 11, mode="same")
    residual = spectrum - smooth
    scale = float(np.median(np.abs(residual))) + 1e-6
    return float(residual.max() / scale)
