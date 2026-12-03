"""Perceptual hashes for duplicate lookup."""

from __future__ import annotations

import imagehash
from PIL import Image


def compute(image: Image.Image) -> tuple[str, str]:
    rgb = image.convert("RGB")
    perceptual = imagehash.phash(rgb)
    difference = imagehash.dhash(rgb)
    return str(perceptual), str(difference)
