"""EXIF, XMP and C2PA manifest inspection."""

from __future__ import annotations

import io
import re
from typing import Any

import exifread
from PIL import Image
from PIL.ExifTags import TAGS

EDITOR_MARKERS = (
    "photoshop",
    "adobe photoshop",
    "gimp",
    "facetune",
    "lightroom",
    "snapseed",
    "meitu",
    "faceapp",
    "beautyplus",
    "photoleap",
    "picsart",
    "remini",
    "lensa",
    "capture one",
    "pixelmator",
    "affinity photo",
)

AI_TOOL_MARKERS = (
    "midjourney",
    "stable diffusion",
    "dall-e",
    "dalle",
    "firefly",
    "novelai",
    "leonardo.ai",
    "leonardo",
    "comfyui",
    "automatic1111",
    "dreamstudio",
    "bing image creator",
    "ideogram",
    "flux",
)


def inspect(data: bytes, image: Image.Image) -> dict[str, Any]:
    tags = _read_exif(data, image)
    xmp_text = _extract_xmp(data)
    software = _first(
        tags.get("software"),
        _xmp_value(xmp_text, "CreatorTool"),
        _xmp_value(xmp_text, "Software"),
    )
    camera_make = tags.get("make")
    camera_model = tags.get("model")
    camera = " ".join(part for part in (camera_make, camera_model) if part) or None
    when = tags.get("datetime_original") or tags.get("datetime")
    c2pa = "manifest_present" if _has_c2pa(data) else "absent"

    embedded_editor, embedded_ai = _scan_payload(data)
    haystack = " ".join(
        part
        for part in (software, embedded_editor, embedded_ai, xmp_text[:4000] if xmp_text else None)
        if part
    ).lower()
    editor = _match_marker(haystack, EDITOR_MARKERS) or embedded_editor
    ai_tool = _match_marker(haystack, AI_TOOL_MARKERS) or embedded_ai
    if embedded_editor and not software:
        software = embedded_editor

    anomalies: list[str] = []
    if editor:
        anomalies.append(f"В метаданных указан редактор: {editor}.")
    if ai_tool:
        anomalies.append(f"В метаданных указан генератор изображений: {ai_tool}.")
    if (
        tags.get("datetime")
        and tags.get("datetime_original")
        and tags["datetime"][:10] != tags["datetime_original"][:10]
    ):
        anomalies.append("Дата съёмки и дата изменения файла не совпадают.")
    if c2pa == "manifest_present":
        anomalies.append("В файле найден манифест C2PA. Криптоподпись в прототипе не проверяется.")

    if ai_tool:
        score = 92
        explanation = (
            f"Метаданные называют инструмент генерации ({ai_tool}). "
            "Это прямой след ИИ в файле, а не вывод по пикселям."
        )
    elif editor:
        score = 76
        explanation = (
            f"ПО в метаданных: {software}. Это след редактора вроде Photoshop, "
            "а не доказательство нейросетевой генерации."
        )
    else:
        score = 20 if any("Дата съёмки" in item for item in anomalies) else 0
        software_note = f"ПО: {software}. " if software else "Тег ПО пуст. "
        c2pa_note = (
            "Манифест C2PA найден, но подпись здесь не проверяется."
            if c2pa == "manifest_present"
            else "Подпись C2PA отсутствует — само по себе это не признак фрода."
        )
        explanation = software_note + c2pa_note

    return {
        "camera": camera,
        "software": software,
        "datetime": when,
        "c2pa": c2pa,
        "anomalies": anomalies,
        "editor_detected": bool(editor),
        "ai_tool_detected": bool(ai_tool),
        "score": score,
        "explanation": explanation,
    }


def _read_exif(data: bytes, image: Image.Image) -> dict[str, str | None]:
    found: dict[str, str | None] = {
        "make": None,
        "model": None,
        "software": None,
        "datetime": None,
        "datetime_original": None,
    }
    try:
        tags = exifread.process_file(io.BytesIO(data), details=False)
    except Exception:
        tags = {}
    mapping = {
        "Image Make": "make",
        "Image Model": "model",
        "Image Software": "software",
        "Image DateTime": "datetime",
        "EXIF DateTimeOriginal": "datetime_original",
    }
    for source, target in mapping.items():
        value = tags.get(source)
        if value is not None:
            text = str(value).strip()
            if text and text != "0":
                found[target] = text

    if not any(found.values()):
        raw = image.getexif()
        for key, value in raw.items():
            name = TAGS.get(key, "")
            text = str(value).strip() if value is not None else ""
            if not text:
                continue
            lowered = name.lower()
            if lowered == "make":
                found["make"] = text
            elif lowered == "model":
                found["model"] = text
            elif lowered == "software":
                found["software"] = text
            elif lowered == "datetime":
                found["datetime"] = text
            elif lowered == "datetimeoriginal":
                found["datetime_original"] = text
    return found


def _extract_xmp(data: bytes) -> str:
    start = data.find(b"<x:xmpmeta")
    if start < 0:
        start = data.find(b"<?xpacket begin")
    if start < 0:
        return ""
    end = data.find(b"</x:xmpmeta>", start)
    chunk = data[start : end + len(b"</x:xmpmeta>")] if end > start else data[start : start + 20000]
    return chunk.decode("utf-8", errors="ignore")


def _xmp_value(xmp: str, field: str) -> str | None:
    if not xmp:
        return None
    match = re.search(rf"{field}=\"([^\"]+)\"", xmp)
    if match:
        return match.group(1).strip() or None
    return None


def _scan_payload(data: bytes) -> tuple[str | None, str | None]:
    """Catch editor and generator traces that are not in the Software tag."""
    editor = None
    if b"8BIM" in data or b"Photoshop" in data:
        editor = "photoshop"
    elif b"GIMP" in data or b"gimp xcf" in data.lower():
        editor = "gimp"

    lowered = data.lower()
    ai_tool = None
    if b"Negative prompt" in data or (b"Steps:" in data and b"Sampler" in data):
        ai_tool = "stable diffusion"
    else:
        for marker in (b"midjourney", b"stable diffusion", b"novelai", b"comfyui", b"automatic1111"):
            if marker in lowered:
                ai_tool = marker.decode("ascii")
                break
    return editor, ai_tool


def _has_c2pa(data: bytes) -> bool:
    lowered = data.lower()
    return b"c2pa" in lowered or b"urn:c2pa" in lowered or b"jumbf" in lowered


def _match_marker(haystack: str, markers: tuple[str, ...]) -> str | None:
    for marker in markers:
        if marker in haystack:
            return marker
    return None


def _first(*values: str | None) -> str | None:
    for value in values:
        if value:
            return value
    return None
