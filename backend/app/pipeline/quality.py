"""Laplacian variance as a blur gate for confidence."""

from __future__ import annotations

import numpy as np
from PIL import Image

BLUR_THRESHOLD = 80.0


def laplacian_variance(image: Image.Image) -> float:
    gray = np.asarray(image.convert("L").resize((512, 512)), dtype=np.float32)
    center = gray[1:-1, 1:-1]
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4 * center
    )
    return float(lap.var())
