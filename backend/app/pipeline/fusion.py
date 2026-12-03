"""Combine forensic signals into a score, verdict and arbitration policy."""

from __future__ import annotations

LIMITATIONS = (
    "Прототип считает классические форензик-признаки: EXIF/XMP, наличие манифеста C2PA, "
    "перцептивный хеш, спектр FFT и Error Level Analysis. Дообученный ансамбль CNN/CLIP "
    "и Grad-CAM для HoReCa не подключены. Тепловая карта — это неоднородность JPEG-сжатия, "
    "а не карта активации нейросети. Балл 0–100 — эвристика, а не обещанная точность 90%."
)


def combine(
    *,
    metadata: dict,
    frequency: dict,
    ela: dict,
    duplicate: dict,
    sharpness: float,
    blurry: bool,
) -> dict:
    meta_score = int(metadata["score"])
    freq_score = int(frequency["score"])
    ela_score = int(ela["score"])
    dup_score = 92 if duplicate["match"] else _near_duplicate_score(duplicate.get("distance"))

    ai_share = int(
        round(
            0.34 * freq_score
            + 0.33 * ela_score
            + 0.23 * meta_score
            + 0.10 * dup_score
        )
    )
    if duplicate["match"]:
        ai_share = max(ai_share, 72)
    if metadata["ai_tool_detected"]:
        ai_share = max(ai_share, 90)
    ai_share = int(max(0, min(100, ai_share)))

    freq_high = freq_score >= 55
    edit_high = metadata["editor_detected"] or (ela_score >= 50 and not blurry)
    clean_camera = (
        bool(metadata.get("camera"))
        and not metadata["editor_detected"]
        and not metadata["ai_tool_detected"]
        and ela_score < 35
    )
    conflict = (clean_camera and freq_score >= 60) or (
        metadata["editor_detected"] and ela_score < 20 and freq_score < 40
    )

    if metadata["ai_tool_detected"]:
        verdict = "ai"
    elif blurry and not freq_high and not edit_high:
        verdict = "inconclusive"
    elif freq_high and not edit_high:
        verdict = "ai"
    elif edit_high and not freq_high:
        verdict = "edited"
    elif freq_high and edit_high:
        verdict = "ai" if freq_score >= ela_score and not metadata["editor_detected"] else "edited"
    elif max(freq_score, ela_score) < 40 and meta_score < 50:
        verdict = "real"
    else:
        verdict = "inconclusive"

    confidence = 0.62
    dominant = max(freq_score, ela_score, meta_score, dup_score)
    second = sorted((freq_score, ela_score, meta_score, dup_score))[-2]
    if dominant - second >= 25:
        confidence += 0.16
    if not blurry:
        confidence += 0.08
    if blurry:
        confidence -= 0.32
    if conflict:
        confidence -= 0.24
    if verdict == "real" and ai_share < 25:
        confidence += 0.08
    confidence = round(max(0.15, min(0.92, confidence)), 2)

    policy = _policy(ai_share, confidence, blurry, conflict)
    summary = _summary(verdict, policy, ai_share, blurry, conflict, duplicate["match"])
    return {
        "ai_share": ai_share,
        "confidence": confidence,
        "verdict": verdict,
        "policy": policy,
        "summary": summary,
        "conflict": conflict,
        "limitations": LIMITATIONS,
        "duplicate_score": dup_score,
    }


def _near_duplicate_score(distance: int | None) -> int:
    if distance is None:
        return 0
    if distance <= 8:
        return 35
    if distance <= 12:
        return 15
    return 0


def _policy(ai_share: int, confidence: float, blurry: bool, conflict: bool) -> str:
    if blurry or conflict or confidence < 0.5:
        return "manual_review"
    if ai_share >= 85 and confidence >= 0.72:
        return "block"
    if ai_share >= 60:
        return "manual_review"
    if ai_share >= 40:
        return "mark"
    return "pass"


def _summary(
    verdict: str,
    policy: str,
    ai_share: int,
    blurry: bool,
    conflict: bool,
    duplicate: bool,
) -> str:
    labels = {
        "real": "Снимок больше похож на обычное фото",
        "edited": "Есть следы локальной правки или редактора",
        "ai": "Есть признаки генерации",
        "inconclusive": "Данных недостаточно для уверенного вывода",
    }
    policies = {
        "pass": "заявку можно пропустить",
        "mark": "заявку стоит пометить",
        "manual_review": "кейс лучше отправить на ручную проверку",
        "block": "при такой уверенности заявку отклоняют",
    }
    notes: list[str] = []
    if blurry:
        notes.append("Кадр размыт, поэтому уверенность снижена.")
    if conflict:
        notes.append("Сигналы расходятся, поэтому уверенность снижена.")
    if duplicate:
        notes.append("Похожий снимок уже был в истории проверок.")
    extra = (" " + " ".join(notes)) if notes else ""
    return f"{labels[verdict]} (подозрительность {ai_share} из 100): {policies[policy]}.{extra}"
