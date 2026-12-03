"""Combine forensic signals into a score, verdict and arbitration policy."""

from __future__ import annotations

LIMITATIONS = (
    "Прототип смотрит метаданные и служебные блоки файла, периодичность остатка, "
    "неоднородность JPEG-сжатия и повтор снимка по хешу. Это не дообученный детектор еды: "
    "современная генерация без следов в файле и без периодической сетки может остаться тихой. "
    "Тепловая карта показывает участок с чужим сжатием, а не Grad-CAM."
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
    dup_score = 88 if duplicate["match"] else 0
    editor = bool(metadata["editor_detected"])
    ai_tool = bool(metadata["ai_tool_detected"])

    # Empty metadata used to add a flat 12 points to every photo.
    meta_weight = meta_score if editor or ai_tool else min(meta_score, 8)
    # A repeated upload is reported on its own card. It must not turn a clean
    # photo into a high fraud score.
    dup_weight = min(dup_score, 36)
    ai_share = int(round(0.42 * freq_score + 0.42 * ela_score + 0.16 * meta_weight))
    ai_share = max(ai_share, freq_score if freq_score >= 55 else 0)
    # A large quiet patch is rare on a real photo. Lift it into the review band.
    if ela_score >= 18:
        ai_share = max(ai_share, max(ela_score, 62))
    if editor:
        ai_share = max(ai_share, 70)
    if ai_tool:
        ai_share = max(ai_share, 92)
    if duplicate["match"]:
        ai_share = min(100, ai_share + 8)
    ai_share = int(max(0, min(100, ai_share + dup_weight * 0.05)))

    freq_high = freq_score >= 55
    edit_high = editor or (ela_score >= 18 and not blurry)
    conflict = (
        bool(metadata.get("camera"))
        and not editor
        and not ai_tool
        and freq_high
        and ela_score < 30
    )

    if ai_tool:
        verdict = "ai"
    elif blurry and not freq_high and not edit_high:
        verdict = "inconclusive"
    elif freq_high and not edit_high:
        verdict = "ai"
    elif edit_high and not freq_high:
        verdict = "edited"
    elif freq_high and edit_high:
        verdict = "edited" if editor and ela_score >= freq_score else "ai"
    elif max(freq_score, ela_score) < 35 and not editor:
        verdict = "real"
    else:
        verdict = "inconclusive"

    confidence = 0.58
    if editor or ai_tool:
        confidence += 0.2
    if freq_high or ela_score >= 18:
        confidence += 0.12
    if verdict == "real" and ai_share < 30:
        confidence += 0.16
    if not blurry:
        confidence += 0.06
    if blurry:
        confidence -= 0.28
    if conflict:
        confidence -= 0.18
    confidence = round(max(0.18, min(0.92, confidence)), 2)

    policy = _policy(ai_share, confidence, blurry, conflict, duplicate["match"], editor, ai_tool)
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


def _policy(
    ai_share: int,
    confidence: float,
    blurry: bool,
    conflict: bool,
    duplicate: bool,
    editor: bool,
    ai_tool: bool,
) -> str:
    if blurry and not editor and not ai_tool:
        return "manual_review"
    if conflict or (confidence < 0.45 and not editor and not ai_tool):
        return "manual_review"
    if ai_tool or (ai_share >= 85 and confidence >= 0.72 and not duplicate):
        return "block"
    if editor and ai_share >= 70:
        return "manual_review"
    if ai_share >= 60:
        return "manual_review"
    if duplicate or ai_share >= 40:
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
        notes.append("В файле есть данные камеры, а спектр с ними спорит.")
    if duplicate:
        notes.append("Такой снимок уже проверяли: это повтор, а не отдельное доказательство генерации.")
    extra = (" " + " ".join(notes)) if notes else ""
    return f"{labels[verdict]} (подозрительность {ai_share} из 100): {policies[policy]}.{extra}"
