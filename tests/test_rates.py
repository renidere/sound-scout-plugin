"""Темп на заданных таймкодах ASR и Silero, без моделей."""

import json

import pytest

from sound_scout import rates
from tests.test_prominence import segment, transcript


def span(start, end):
    return {"start": start, "end": end}


def word(start, end, text=" раз"):
    return {"word": text, **span(start, end)}


def raw(*words):
    return transcript(segment(list(words), 0, 12))


def test_ten_words_in_twelve_seconds_with_six_seconds_of_speech():
    words = [word(t + i / 2, t + (i + 1) / 2, "пример") for t in (1, 4.4) for i in range(5)]
    entry = rates.measure_rates(raw(*words), [span(1, 4), span(4.4, 7.4)], 12)
    recording, fragment = entry["value"]
    assert entry["unit"] == "words/min" and entry["reason"] is None
    assert "пример" not in json.dumps(entry, ensure_ascii=False)
    assert recording == {
        "scope": "recording",
        "start": 0,
        "end": 12,
        "duration_s": 12,
        "speech_s": 6,
        "word_count": 10,
        "speech_wpm": 50,
        "articulation_wpm": 100,
        "speech_reason": None,
        "articulation_reason": None,
    }
    assert fragment == dict(
        recording, scope="fragment", start=1, end=7.4, duration_s=6.4, speech_wpm=93.75
    )
    settings = entry["settings"]
    assert settings["gap_ms"] == 800
    assert settings["speech_source"] == "speech_spans"
    assert settings["word_source"] == "transcript.raw"
    assert settings["words_outside_fragments"] == 0


@pytest.mark.parametrize(("start", "groups"), [(4.799999, 1), (4.8, 2), (4.800001, 2)])
def test_gap_threshold_and_union_clipped_to_source(start, groups):
    spans = [span(start, 15), span(2, 4), span(-1, 3), span(1, 2), span(14, 15)]
    assert len(rates.speech_fragments(spans, 12)) == groups
    recording, *fragments = rates.measure_rates(None, spans, 12)["value"]
    assert recording["speech_s"] == pytest.approx(4 + 12 - start)
    assert fragments[0]["start"] == 0 and fragments[-1]["end"] == 12
    assert all(
        r["word_count"] is None and r["speech_reason"] == "asr_unavailable" for r in fragments
    )


def test_each_word_counts_once_in_the_largest_positive_overlap_earliest_on_tie():
    spans = [span(1, 2), span(3, 4), span(5, 6)]
    words = [
        word(1.7, 3.3),  # равные пересечения по 0,3 с
        word(1.9, 3.5, " 7!"),
        word(2, 3),  # только касание
        word(4.3, 4.8),
        word(-1, 0.5),
        word(5.5, 13),
        word(3, 4, " —"),
    ]
    data = raw(*words)
    data["segments"][0]["words"][0]["probability"] = 0
    data["segments"].append(segment(words, 0, 12, suspect=True))
    data.update(engine="gigaam", outputs={"raw": raw(*words)})
    entry = rates.measure_rates(data, spans, 12)
    assert [r["word_count"] for r in entry["value"]] == [6, 1, 1, 1]
    assert entry["settings"]["words_outside_fragments"] == 3
    assert entry["settings"]["word_time_source"] == "gigaam_e2e"
    assert "validation" not in entry


def test_short_internal_pause_belongs_to_the_fragment_but_not_to_speech_time():
    entry = rates.measure_rates(raw(word(1.1, 1.3)), [span(0, 1), span(1.5, 2.5)], 3)
    recording, fragment = entry["value"]
    assert recording["speech_wpm"] == 20
    assert fragment["speech_wpm"] == 24 and fragment["articulation_wpm"] == 30


@pytest.mark.parametrize(
    ("spans", "speech", "reason"), [(None, None, "vad_unavailable"), ([], 0, "no_speech")]
)
def test_speech_rate_survives_missing_speech_time(spans, speech, reason):
    [row] = rates.measure_rates(raw(word(1, 2)), spans, 12)["value"]
    assert row["speech_s"] == speech
    assert row["speech_wpm"] == 5 and row["speech_reason"] is None
    assert row["articulation_wpm"] is None and row["articulation_reason"] == reason


@pytest.mark.parametrize("duration", [None, 0, -1, float("nan"), float("inf")])
def test_no_recording_interval(duration):
    entry = rates.measure_rates(raw(word(1, 2)), [span(0, 1)], duration)
    assert entry["value"] is None and entry["reason"] == "invalid_duration"
    json.dumps(entry, allow_nan=False)


@pytest.mark.parametrize(
    ("data", "count", "reason"),
    [
        (None, None, "asr_unavailable"),
        ({}, None, "asr_unavailable"),
        (transcript(), 0, "no_trusted_words"),
        (
            transcript({"text": "текст", "suspect_hallucination": False, "words": []}),
            0,
            "no_trusted_words",
        ),
        (
            transcript({"text": "текст", "suspect_hallucination": False, "words": [None]}),
            None,
            "missing_words",
        ),
        (raw(word(0, 1, "?!")), 0, "no_trusted_words"),
        (raw(word(1, 1)), 0, "invalid_word_times"),
        (raw(word(1, None)), 0, "invalid_word_times"),
    ],
)
def test_unknown_counts_differ_from_checked_lists_with_no_usable_words(data, count, reason):
    entry = rates.measure_rates(data, [span(0, 2)], 12)
    for row in entry["value"]:
        assert row["word_count"] == count
        assert row["speech_wpm"] is row["articulation_wpm"] is None
        assert row["speech_reason"] == row["articulation_reason"] == reason


def test_missing_list_only_affects_intersecting_intervals():
    data = transcript(
        segment([word(1, 2)], 1, 2),
        {"start": 3, "end": 4, "text": "два", "suspect_hallucination": False},
    )
    entry = rates.measure_rates(data, [span(1, 2), span(3, 4), span(5, 6)], 12)
    recording, first, second, third = entry["value"]
    assert first["word_count"] == 1 and first["articulation_wpm"] == 60
    assert third["word_count"] == 0 and third["speech_reason"] == "no_trusted_words"
    for row in (recording, second):
        assert row["word_count"] is row["speech_wpm"] is row["articulation_wpm"] is None
        assert row["speech_reason"] == row["articulation_reason"] == "missing_words"


def test_bad_times_do_not_erase_valid_words_or_leak_nonfinite_values():
    data = raw(word(0, 1), word(float("nan"), 1), word(0, float("inf")), word(12, 14), word(3, 2))
    entry = rates.measure_rates(data, [span(0, 2)], 12)
    assert entry["settings"]["invalid_word_times"] == 4
    assert "неполный" in " ".join(entry["limitations"])
    assert [r["word_count"] for r in entry["value"]] == [1, 1]
    json.dumps(entry, allow_nan=False)
