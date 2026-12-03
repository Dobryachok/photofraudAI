"""Run the prototype forensic pipeline on one uploaded image."""

from __future__ import annotations

import io

from PIL import Image, ImageOps

from app.db import find_closest, insert_check
from app.pipeline.ela import analyze as analyze_ela
from app.pipeline.frequency import analyze as analyze_frequency
from app.pipeline.fusion import combine
from app.pipeline.metadata import inspect as inspect_metadata
from app.pipeline.phash import compute as compute_hashes
from app.pipeline.quality import BLUR_THRESHOLD, laplacian_variance

DUPLICATE_BITS = 5


def analyze_image(data: bytes, filename: str) -> dict:
    with Image.open(io.BytesIO(data)) as source:
        source_format = source.format
        image = ImageOps.exif_transpose(source)
        image.load()

    metadata = inspect_metadata(data, image)
    phash, dhash = compute_hashes(image)
    frequency = analyze_frequency(image)
    ela = analyze_ela(image, source_format)
    sharpness = round(laplacian_variance(image), 1)
    blurry = sharpness < BLUR_THRESHOLD
    if blurry:
        ela["score"] = min(int(ela["score"] * 0.15), 20)
        ela["explanation"] = (
            "Кадр размыт, поэтому карту сжатия почти не учитываем в балле. "
            "На таком кадре очаги ошибок сжатия ненадёжны."
        )

    closest = find_closest(phash, dhash)
    matched = closest is not None and closest["distance"] <= DUPLICATE_BITS
    duplicate = {
        "match": matched,
        "distance": None if closest is None else int(closest["distance"]),
        "matched_filename": closest["filename"] if matched else None,
        "matched_at": closest["created_at"] if matched and closest else None,
        "method": closest["method"] if closest else None,
    }
    if matched:
        duplicate_explanation = (
            f"Совпадение с «{closest['filename']}» по {closest['method']}: "
            f"расстояние Хэмминга {closest['distance']} при пороге {DUPLICATE_BITS}."
        )
    elif closest is None:
        duplicate_explanation = "В истории проверок ещё нет снимков для сравнения."
    else:
        duplicate_explanation = (
            f"Ближайший снимок «{closest['filename']}» дальше порога: "
            f"Хэмминг {closest['distance']} (порог {DUPLICATE_BITS}). Повтор не засчитан."
        )

    fused = combine(
        metadata=metadata,
        frequency=frequency,
        ela=ela,
        duplicate=duplicate,
        sharpness=sharpness,
        blurry=blurry,
    )
    check_id = insert_check(
        filename=filename,
        ai_share=fused["ai_share"],
        confidence=fused["confidence"],
        verdict=fused["verdict"],
        policy=fused["policy"],
        phash=phash,
        dhash=dhash,
    )

    signals = [
        {
            "id": "metadata",
            "name": "Метаданные",
            "score": metadata["score"],
            "explanation": metadata["explanation"],
        },
        {
            "id": "duplicate",
            "name": "Повтор снимка",
            "score": fused["duplicate_score"],
            "explanation": duplicate_explanation,
        },
        {
            "id": "frequency",
            "name": "Спектр",
            "score": frequency["score"],
            "explanation": frequency["explanation"],
        },
        {
            "id": "ela",
            "name": "Карта сжатия",
            "score": ela["score"],
            "explanation": ela["explanation"],
        },
    ]
    if blurry:
        signals.append(
            {
                "id": "sharpness",
                "name": "Резкость",
                "score": 0,
                "explanation": (
                    f"Дисперсия Лапласиана {sharpness:.0f} ниже порога {BLUR_THRESHOLD:.0f}. "
                    "Кадр размыт, уверенность снижена, решение уходит на ручную проверку."
                ),
            }
        )

    return {
        "id": check_id,
        "filename": filename,
        "ai_share": fused["ai_share"],
        "confidence": fused["confidence"],
        "verdict": fused["verdict"],
        "policy": fused["policy"],
        "summary": fused["summary"],
        "signals": signals,
        "metadata": {
            "camera": metadata["camera"],
            "software": metadata["software"],
            "datetime": metadata["datetime"],
            "c2pa": metadata["c2pa"],
            "anomalies": metadata["anomalies"],
            "editor_detected": metadata["editor_detected"],
            "ai_tool_detected": metadata["ai_tool_detected"],
        },
        "duplicate": {
            "match": duplicate["match"],
            "distance": duplicate["distance"],
            "matched_filename": duplicate["matched_filename"],
            "method": duplicate["method"] if duplicate["match"] else None,
        },
        "heatmap_png_base64": ela["heatmap_png_base64"],
        "sharpness": sharpness,
        "blurry": blurry,
        "limitations": fused["limitations"],
    }
