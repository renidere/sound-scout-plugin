"""Фрагменты 0040 на синтетических сигналах, без ASR и без подмены акустического трека."""

import numpy as np
import pytest

from sound_scout import acoustics, fragment_acoustics

RATE = 16_000


def tone(seconds: float, amplitude: float, frequency: float) -> np.ndarray:
    return amplitude * np.sin(2 * np.pi * frequency * np.arange(round(seconds * RATE)) / RATE)


def measure(samples, intervals, words=None):
    spans = [{"start": start, "end": end} for start, end in intervals]
    return fragment_acoustics.measure_fragments(samples, RATE, spans, len(samples) / RATE, words)


def test_fragment_rms_change_is_independent_of_f0():
    samples = np.concatenate([tone(0.5, 0.1, 150), np.zeros(12_800), tone(0.5, 0.2, 150)])
    entry = measure(samples, [(0, 0.5), (1.3, 1.8)])
    first, second = entry["value"]
    assert (first["start"], first["end"], second["start"], second["end"]) == (0, 0.5, 1.3, 1.8)
    assert first["rms_dbfs"] == pytest.approx(20 * np.log10(0.1 / np.sqrt(2)), abs=0.1)
    assert first["delta_rms_db"] is None and first["delta_rms_reason"] == "first_fragment"
    assert second["delta_rms_db"] == pytest.approx(20 * np.log10(2), abs=0.1)
    assert second["delta_f0_hz"] == pytest.approx(0, abs=0.1)
    assert entry["settings"]["fragment_rule"].startswith("v1:")
    assert entry["settings"]["gap_ms"] == 800 and entry["settings"]["vad_window_ms"] == 32


def test_fragment_f0_change_is_independent_of_rms():
    samples = np.concatenate([tone(0.5, 0.1, 150), np.zeros(12_800), tone(0.5, 0.1, 225)])
    first, second = measure(samples, [(0, 0.5), (1.3, 1.8)])["value"]
    assert first["f0_hz"] == pytest.approx(150, abs=0.5)
    assert second["f0_hz"] == pytest.approx(225, abs=0.5)
    assert second["delta_f0_hz"] == pytest.approx(75, abs=0.5)
    assert second["delta_rms_db"] == pytest.approx(0, abs=0.1)


def test_unvoiced_fragment_keeps_rms_and_breaks_only_pitch_deltas():
    noise = np.random.default_rng(42).uniform(-0.2, 0.2, RATE // 2)
    gap = np.zeros(12_800)
    samples = np.concatenate([tone(0.5, 0.1, 150), gap, noise, gap, tone(0.5, 0.1, 225)])
    first, unvoiced, last = measure(samples, [(0, 0.5), (1.3, 1.8), (2.6, 3.1)])["value"]
    assert first["f0_hz"] is not None and last["f0_hz"] is not None
    assert unvoiced["rms_dbfs"] is not None and unvoiced["rms_reason"] is None
    assert (unvoiced["f0_hz"], unvoiced["f0_reason"]) == (None, "no_voiced_frames")
    assert unvoiced["delta_rms_db"] > 3 and last["delta_rms_db"] < -3
    assert (unvoiced["delta_f0_hz"], unvoiced["delta_f0_reason"]) == (None, "current_unavailable")
    assert (last["delta_f0_hz"], last["delta_f0_reason"]) == (None, "previous_unavailable")


def test_frames_in_short_internal_gap_do_not_contribute():
    samples = np.concatenate([tone(0.2, 0.1, 150), tone(0.7, 0.5, 300), tone(0.2, 0.1, 150)])
    [row] = measure(samples, [(0, 0.2), (0.9, 1.1)])["value"]
    assert (row["start"], row["end"]) == (0, 1.1)
    assert row["rms_dbfs"] == pytest.approx(20 * np.log10(0.1 / np.sqrt(2)), abs=0.1)
    assert row["f0_hz"] == pytest.approx(150, abs=0.5)


def test_without_detected_speech_or_on_short_audio_no_additional_track_runs(monkeypatch):
    def forbidden(*args):
        pytest.fail("unnecessary acoustic track")

    monkeypatch.setattr(acoustics, "acoustic_track", forbidden)
    silence = np.zeros(RATE)
    for spans, reason in ((None, "vad_unavailable"), ([], "no_speech")):
        entry = fragment_acoustics.measure_fragments(silence, RATE, spans, 1.0, None)
        assert (entry["value"], entry["reason"]) == (None, reason)
    words = {"settings": {}, "value": [{"start": 0.02, "end": 0.04, "value": None}]}
    [short] = measure(silence[:800], [(0.01, 0.05)], words)["value"]
    assert (short["start"], short["end"], short["word_refs"]) == (0.01, 0.05, [0])
    assert (short["rms_dbfs"], short["rms_reason"]) == (None, "track_too_short")
    assert (short["f0_hz"], short["f0_reason"]) == (None, "track_too_short")


def test_speech_mask_without_frames_differs_from_silent_speech_frames():
    first, second = measure(np.zeros(2 * RATE), [(0, 0.001), (1, 1.9)])["value"]
    assert first["rms_reason"] == first["f0_reason"] == "no_speech_frames"
    assert second["rms_reason"] == "no_rms_frames" and second["f0_reason"] == "no_voiced_frames"
    assert second["delta_rms_reason"] == second["delta_f0_reason"] == "current_unavailable"


def test_word_links_keep_source_order_ties_and_rows_with_null_indices():
    intervals = [(0.2, 1), (2, 3), (4, 5)]
    tie = {"start": 0.8, "end": 2.2, "value": 2}
    assert intervals[0][1] - tie["start"] < tie["end"] - intervals[1][0]
    words = {
        "settings": {"word_time_source": "gigaam_e2e"},
        "value": [
            tie,
            {"start": 0.9, "end": 2.2, "value": -2},
            {"start": 1.0, "end": 2.0, "value": 0},
            {"start": 4.1, "end": 4.1, "value": None},
            {"start": 0.2, "end": 0.4, "value": None},
        ],
    }
    entry = measure(tone(5, 0.1, 150), intervals, words)
    first, second, third = entry["value"]
    assert first["word_refs"] == [0, 4]
    assert second["word_refs"] == [1]
    assert third["word_refs"] is None
    assert third["word_reason"] == "no_overlapping_words"
    assert entry["settings"]["word_time_source"] == "gigaam_e2e"
    assert "original ASR segment" in entry["settings"]["word_normalization"]
    assert any("Границы слов GigaAM E2E приблизительны" in s for s in entry["limitations"])
    assert "validation" not in entry
