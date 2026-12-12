"""Медианы и разности по фрагментам 0040 на шкале исходной записи (#225)."""

import numpy as np

from sound_scout import acoustics, rates, schema

NAME = schema.FRAGMENT_MEASUREMENT
LIMITATIONS = [
    f"Шаг Silero — {acoustics.VAD_WINDOW_MS} мс. Порог разрыва — параметр алгоритма; "
    "границы фрагментов не обозначают границы фраз.",
    "Уровень dBFS зависит от записи, усиления и обработки сигнала. Это цифровой уровень.",
    "При измерении F0 возможны ошибки на октаву.",
    "Индексы слов сравнимы только внутри одного исходного сегмента ASR "
    "по указателю transcript_ref. Они не подтверждают смысловой акцент.",
]


def measure_fragments(
    mono: np.ndarray,
    rate: int,
    spans: list[dict] | None,
    duration_s: float,
    word_prominence: dict | None,
) -> dict:
    word_source = word_prominence["settings"].get("word_time_source") if word_prominence else None
    limitations = LIMITATIONS.copy()
    if word_source == "gigaam_e2e":
        limitations.append("Границы слов GigaAM E2E приблизительны (#222), без поправки.")
    entry = {
        "name": NAME,
        "value": None,
        "unit": "mixed",
        "method": "median of speech frame values; current minus previous fragment",
        "settings": {
            "fragment_rule": "v1: split Silero union at gaps >= gap_ms; [start, end)",
            "gap_ms": schema.FRAGMENT_GAP_MS,
            "speech_source": "speech_spans",
            "vad_window_ms": acoustics.VAD_WINDOW_MS,
            "signal": "working mono at native sample rate",
            "sample_rate": rate,
            "gain_db": 0.0,
            "frames": "centres inside both the fragment and the speech mask",
            "aggregation": "median of finite frame values; F0 > 0",
            "step_s": acoustics.STEP_S,
            "rms_window_s": acoustics.RMS_WINDOW_S,
            "rms_reference": "full scale 1.0",
            "f0_algorithm": "praat to_pitch_ac",
            "f0_floor_hz": acoustics.F0_FLOOR_HZ,
            "f0_ceiling_hz": acoustics.F0_CEILING_HZ,
            "f0_silence_threshold": acoustics.F0_SILENCE_THRESHOLD,
            "f0_voicing_threshold": acoustics.F0_VOICING_THRESHOLD,
            "min_track_s": acoustics.MIN_TRACK_SECONDS,
            "word_refs": "zero-based indices in word_prominence.value; largest positive overlap, "
            "earliest fragment on tie",
            "word_time_source": word_source,
            "word_normalization": "original ASR segment from transcript_ref; no renormalization",
        },
        "limitations": limitations,
        "reason": None,
    }
    if spans is None:
        entry["reason"] = "vad_unavailable"
        return entry
    fragments = rates.speech_fragments(spans, duration_s)
    if not fragments:
        entry["reason"] = "no_speech"
        return entry

    refs = _word_refs(fragments, word_prominence)
    missing_words = (
        "word_prominence_unavailable" if word_prominence is None else "no_overlapping_words"
    )
    # Повторяем только порог длины трека. Остальные ошибки передаём границе этапа.
    track = (
        None
        if mono.shape[0] < rate * acoustics.MIN_TRACK_SECONDS
        else acoustics.acoustic_track(mono, rate, spans)
    )
    rows = []
    for fragment, assigned in zip(fragments, refs, strict=True):
        start, end = fragment["start"], fragment["end"]
        row = {
            "start": start,
            "end": end,
            "word_refs": assigned or None,
            "word_reason": None if assigned else missing_words,
        }
        rms, rms_reason, f0, f0_reason = _medians(track, start, end)
        row.update(rms_dbfs=rms, rms_reason=rms_reason, f0_hz=f0, f0_reason=f0_reason)
        previous = rows[-1] if rows else None
        for metric, delta_key, reason_key in schema.FRAGMENT_DELTAS:
            row[delta_key], row[reason_key] = schema.fragment_delta(row, previous, metric)
        rows.append(row)
    entry["value"] = rows
    return entry


def _medians(track: dict | None, start: float, end: float) -> tuple:
    if track is None:
        return None, "track_too_short", None, "track_too_short"
    left, right = np.searchsorted(track["times_s"], (start, end))
    window = slice(left, right)
    speech = track["speech"][window]
    if not speech.any():
        return None, "no_speech_frames", None, "no_speech_frames"
    levels, pitch = track["rms_dbfs"][window], track["f0_hz"][window]
    levels = levels[speech & np.isfinite(levels)]
    pitch = pitch[speech & np.isfinite(pitch) & (pitch > 0)]
    rms, rms_reason = (float(np.median(levels)), None) if levels.size else (None, "no_rms_frames")
    f0, f0_reason = (float(np.median(pitch)), None) if pitch.size else (None, "no_voiced_frames")
    return rms, rms_reason, f0, f0_reason


def _word_refs(fragments: list[dict], word_prominence: dict | None) -> list[list[int]]:
    refs = [[] for _ in fragments]
    if word_prominence is None:
        return refs
    ends = [fragment["end"] for fragment in fragments]
    for index, word in enumerate(word_prominence["value"]):
        start, end = word["start"], word["end"]
        if start >= end:
            continue
        best = max(
            rates.fragment_overlaps((start, end), fragments, ends),
            key=lambda overlap: overlap[1],
            default=None,
        )
        if best is not None:
            refs[best[0]].append(index)
    return refs
