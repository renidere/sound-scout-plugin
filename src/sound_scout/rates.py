"""Темп записи и фрагментов по готовым интервалам Silero и словам ASR (0040)."""

import math
from bisect import bisect_right
from decimal import Decimal

from sound_scout import asr, gigaam, prominence, schema

NAME = schema.RATE_MEASUREMENT
LIMITATIONS = [
    "Шаг Silero — 32 мс. Границы фрагментов не обозначают границы фраз.",
    "ASR может пропускать слова и сдвигать их границы.",
    "На коротком интервале одно слово сильно меняет темп.",
]


def _finite(value: object) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def _interval(item: dict, duration_s: float) -> tuple[float, float] | None:
    start, end = item.get("start"), item.get("end")
    if not _finite(start) or not _finite(end):
        return None
    start, end = max(0.0, start), min(duration_s, end)
    return (start, end) if start < end else None


def _seconds(start: float, end: float) -> Decimal:
    # Сравниваем порог и равные пересечения по десятичным таймкодам JSON.
    return Decimal(str(end)) - Decimal(str(start))


def speech_fragments(spans: list[dict], duration_s: float) -> list[dict]:
    """Границы групп и время речи без повторного счёта перекрытий (правило v1)."""
    fragments = []
    for start, end in sorted(i for span in spans if (i := _interval(span, duration_s))):
        if not fragments or _seconds(fragments[-1]["end"], start) * 1000 >= schema.FRAGMENT_GAP_MS:
            fragments.append({"start": start, "end": end, "speech_s": _seconds(start, end)})
        else:
            current = fragments[-1]
            if end > current["end"]:
                current["speech_s"] += _seconds(max(start, current["end"]), end)
                current["end"] = end
    for fragment in fragments:
        fragment["speech_s"] = float(fragment["speech_s"])
    return fragments


def fragment_overlaps(interval: tuple[float, float], fragments: list[dict], ends: list[float]):
    """Положительные пересечения в порядке фрагментов, с точными десятичными разностями."""
    start, end = interval
    for i in range(bisect_right(ends, start), len(fragments)):
        fragment = fragments[i]
        if fragment["start"] >= end:
            break
        yield i, _seconds(max(start, fragment["start"]), min(end, fragment["end"]))


def _counts(
    raw: dict | None, duration_s: float, fragments: list[dict], settings: dict
) -> list[tuple[int | None, str | None]]:
    """Сначала запись, затем фрагменты. Пропущенный список влияет только на свой интервал."""
    try:
        trusted, _ = asr.trusted_segments(raw)
    except ValueError:
        return [(None, "asr_unavailable")] * (1 + len(fragments))

    counts = [0] * (1 + len(fragments))
    missing, invalid = set(), set()
    skipped = outside = 0
    ends = [fragment["end"] for fragment in fragments]
    for segment in trusted:
        words = segment.get("words")
        if not isinstance(words, list) or any(
            not isinstance(w, dict) or not isinstance(w.get("word"), str) for w in words
        ):
            missing.add(0)
            interval = _interval(segment, duration_s) or (0, duration_s)
            missing.update(i + 1 for i, _ in fragment_overlaps(interval, fragments, ends))
            continue
        for word in words:
            if not prominence.normalize(word["word"]):
                continue
            interval = _interval(word, duration_s)
            if interval is None:
                skipped += 1
                invalid.add(0)
                affected = _interval(segment, duration_s) or (0, duration_s)
                invalid.update(i + 1 for i, _ in fragment_overlaps(affected, fragments, ends))
                continue
            counts[0] += 1
            # max оставляет первое из равных пересечений.
            best = max(
                fragment_overlaps(interval, fragments, ends), key=lambda pair: pair[1], default=None
            )
            if best is None:
                outside += 1
            else:
                counts[best[0] + 1] += 1

    settings["invalid_word_times"] = skipped
    settings["words_outside_fragments"] = outside if not missing else None
    result = []
    for i, count in enumerate(counts):
        if i in missing:
            result.append((None, "missing_words"))
        elif not count:
            result.append((0, "invalid_word_times" if i in invalid else "no_trusted_words"))
        else:
            result.append((count, None))
    return result


def _rate(count: int | None, seconds: float | None, reason: str | None):
    if seconds is None:
        return None, "vad_unavailable"
    if seconds == 0:
        return None, "no_speech"
    if reason:
        return None, reason
    assert count
    value = 60 * count / seconds
    return (value, None) if math.isfinite(value) else (None, "invalid_duration")


def measure_rates(raw: dict | None, spans: list[dict] | None, duration_s: float) -> dict:
    """`raw` — проверенный asr/raw.json, `spans` — значение измерения speech_spans."""
    settings = {
        "speech_source": "speech_spans",
        "word_source": "transcript.raw",
        "fragment_rule": "v1: split Silero union at gaps >= gap_ms; [start, end)",
        "gap_ms": schema.FRAGMENT_GAP_MS,
        "word_count_rule": "trusted segments[].words[] with letters or digits and positive "
        "duration inside recording; include repeats",
        "assignment": "largest positive overlap; earliest fragment on tie; else recording only",
    }
    limitations = LIMITATIONS.copy()
    if isinstance(raw, dict):
        is_gigaam = raw.get("engine") == gigaam.ENGINE
        settings["word_time_source"] = "gigaam_e2e" if is_gigaam else "faster-whisper"
        if is_gigaam:
            limitations.append("Границы слов GigaAM E2E приблизительны (#222), без поправки.")
    entry = {
        "name": NAME,
        "value": None,
        "unit": "words/min",
        "method": "60 × word_count / duration_s; 60 × word_count / speech_s",
        "settings": settings,
        "limitations": limitations,
        "reason": None,
    }
    if not _finite(duration_s) or duration_s <= 0:
        entry["reason"] = "invalid_duration"
        return entry

    fragments = speech_fragments(spans or [], duration_s)
    speech = math.fsum(f["speech_s"] for f in fragments) if spans is not None else None
    rows = [{"start": 0.0, "end": duration_s, "speech_s": speech}, *fragments]
    counts = _counts(raw, duration_s, fragments, settings)
    if spans is None:
        settings.pop("words_outside_fragments", None)
    if skipped := settings.get("invalid_word_times"):
        limitations.append(f"Подсчёт неполный. Пропущено слов с неверным временем: {skipped}.")
    for i, (row, (count, reason)) in enumerate(zip(rows, counts, strict=True)):
        duration = float(_seconds(row["start"], row["end"]))
        row.update(scope="fragment" if i else "recording", duration_s=duration, word_count=count)
        row["speech_wpm"], row["speech_reason"] = _rate(count, duration, reason)
        row["articulation_wpm"], row["articulation_reason"] = _rate(count, row["speech_s"], reason)
    entry["value"] = rows
    return entry
