"""Replay the transcript rule on synthetic words only."""

import copy
from types import SimpleNamespace

import pytest

from sound_scout import gigaam_candidates

EMPTY = {"status": "completed", "reason": None, "items": []}


def segment(text, *, start=0, slots=None, suspect=False):
    words = text.split()
    slots = list(range(len(words))) if slots is None else slots
    return {
        "start": start,
        "end": start + (slots[-1] + 1) / 4,
        "text": text,
        "words": [
            {"word": word, "start": start + i / 4, "end": start + (i + 1) / 4}
            for word, i in zip(words, slots, strict=True)
        ],
        "suspect_hallucination": suspect,
    }


def output(*segments):
    return {"text": " ".join(s["text"] for s in segments), "segments": list(segments)}


def dual(raw, e2e):
    return {"outputs": {"raw": output(*raw), "e2e": output(*e2e)}}


@pytest.mark.parametrize("kept_slot", [1, 2])
def test_raw_only_repetition_keeps_both_occurrences(kept_slot):
    raw = dual(
        [segment("мы уже уже готовы")],
        [segment("«Мы УЖЕ готовы!»", slots=[0, kept_slot, 3])],
    )
    before = copy.deepcopy(raw)
    assert gigaam_candidates.detect(raw, 1) == {
        **EMPTY,
        "items": [
            {
                "kind": "repetition",
                "evidence_basis": "transcript",
                "certainty": "uncertain",
                "start": 0.25,
                "end": 0.75,
                "raw_words": [
                    "$.outputs.raw.segments[0].words[1]",
                    "$.outputs.raw.segments[0].words[2]",
                ],
                "e2e_words": ["$.outputs.e2e.segments[0].words[1]"],
            }
        ],
    }
    assert raw == before


def test_self_correction_requires_marker_and_replacement_in_both_heads():
    raw = dual(
        [segment("берём синий вернее красный образец")],
        [segment("Берем синий, вернее красный образец.")],
    )
    assert gigaam_candidates.detect(raw, 2) == {
        **EMPTY,
        "items": [
            {
                "kind": "self_correction",
                "evidence_basis": "transcript",
                "certainty": "uncertain",
                "start": 0.25,
                "end": 1.0,
                **{
                    f"{head}_words": [f"$.outputs.{head}.segments[0].words[{i}]" for i in (1, 2, 3)]
                    for head in ("raw", "e2e")
                },
            }
        ],
    }


@pytest.mark.parametrize(
    ("raw", "e2e", "slots"),
    [
        ("мы уже готовы", "Мы УЖЕ готовы.", None),
        ("мы видим два образца", "мы видим 2 образца", None),
        ("мы берём сто один образец", "мы берём 101 образец", [0, 1, 2, 4]),
        ("берём синий образец", "берём красный образец", None),
        ("берём синий вернее образец", "берём синий вернее образец", None),
        ("берём синий вернее синий образец", "берём синий вернее синий образец", None),
        ("берём синий точнее красный образец", "берём синий точнее красный образец", None),
        ("берём синий вернее красный образец", "берём красный образец", [0, 3, 4]),
        ("мы уже уже готовы", "мы уже уже готовы", None),
        ("мы уже уже", "мы уже", None),
        ("мы уже уже готовы поэтому мы", "мы уже готовы", [0, 1, 3]),
        ("мы уже уже готовы", "мы уже готовы и готовы", [0, 1, 3, 4, 5]),
        ("мы чуть-чуть чуть-чуть готовы", "мы чуть-чуть готовы", [0, 1, 3]),
        ("мы уже , уже готовы", "мы уже готовы", [0, 1, 4]),
        ("мы 2 2 готовы", "мы 2 готовы", [0, 1, 3]),
        ("мы уже уже готовы", "готовы уже мы", [0, 1, 3]),
    ],
)
def test_normalization_and_ambiguous_text_do_not_create_candidates(raw, e2e, slots):
    assert gigaam_candidates.detect(dual([segment(raw)], [segment(e2e, slots=slots)]), 10) == EMPTY


@pytest.mark.parametrize("head", ["raw", "e2e"])
def test_neither_head_can_supply_suspect_words(head):
    raw = dual([segment("мы уже уже готовы")], [segment("мы уже готовы", slots=[0, 1, 3])])
    raw["outputs"][head]["segments"][0]["suspect_hallucination"] = True
    assert gigaam_candidates.detect(raw, 1) == EMPTY


@pytest.mark.parametrize("suspect", [False, True])
def test_longform_segments_are_not_joined_and_suspect_neighbors_make_pairing_ambiguous(suspect):
    raw = segment("мы уже уже готовы", start=31)
    e2e = segment("мы уже готовы", start=31, slots=[0, 1, 3])
    raw["end"] = 32.5
    neighbor = segment("дальше", start=32, suspect=suspect)
    assert gigaam_candidates.detect(dual([raw], [e2e, neighbor]), 33) == EMPTY
    split = [segment("мы уже", start=31), segment("уже готовы", start=31.5)]
    assert gigaam_candidates.detect(dual(split, [e2e]), 33) == EMPTY


@pytest.mark.parametrize("start", [0.5, 0.0])
def test_overlapping_or_out_of_order_segments_make_alignment_unusable(start):
    raw = dual([segment("мы уже готовы", start=0.25), segment("дальше", start=start)], [])
    assert gigaam_candidates.detect(raw, 2)["reason"] == "unusable_dual_output"


@pytest.mark.parametrize(
    ("head", "word_i", "start", "end"),
    [
        ("raw", 1, 0.25, 0.25),
        ("raw", 1, 0.25, 0.51),
        ("raw", 1, 0.25, float("inf")),
        ("raw", 0, -0.01, 0.25),
        ("raw", 3, 0.75, 1.01),
        ("e2e", 0, 0.25, 0.3),  # anchor only touches RAW
        ("e2e", 1, 0.1, 0.24),  # anchors overlap, repeated word does not
    ],
)
def test_word_windows_need_valid_and_overlapping_source_times(head, word_i, start, end):
    a = segment("мы уже уже готовы")
    b = segment("мы уже готовы", slots=[0, 2, 3])
    if head == "e2e" and word_i == 1:
        b["words"][0]["end"] = 0.1
    {"raw": a, "e2e": b}[head]["words"][word_i].update(start=start, end=end)
    assert gigaam_candidates.detect(dual([a], [b]), 1) == EMPTY


def test_source_end_and_correction_marker_overlap_are_required():
    raw = dual(
        [segment("берём синий вернее красный образец")],
        [segment("берём синий вернее красный образец")],
    )
    assert gigaam_candidates.detect(raw, 1.24) == EMPTY
    _, color, marker, replacement, _ = raw["outputs"]["e2e"]["segments"][0]["words"]
    color["end"], marker["start"], marker["end"], replacement["start"] = 0.4, 0.4, 0.5, 0.5
    assert gigaam_candidates.detect(raw, 1.25) == EMPTY


def test_missing_output_differs_from_received_empty_output():
    raw = dual([], [])
    assert gigaam_candidates.detect(raw, 1) == EMPTY
    del raw["outputs"]["raw"]
    raw["segments"] = []
    assert gigaam_candidates.detect(raw, 1) == {
        "status": "unavailable",
        "reason": "missing_dual_output",
        "items": [],
    }


def test_work_limit_counts_segments_and_words_in_both_heads():
    left = segment("мы")
    right = segment("они")
    left["words"] *= gigaam_candidates.MAX_RECORDS // 2
    right["words"] *= gigaam_candidates.MAX_RECORDS // 2 - 2
    raw = dual([left], [right])
    assert gigaam_candidates.detect(raw, 1) == EMPTY
    right["words"].append(right["words"][0])
    assert gigaam_candidates.detect(raw, 1) == {
        "status": "unavailable",
        "reason": "work_limit",
        "items": [],
    }


def test_deadline_discards_candidates_already_found(monkeypatch):
    raw = dual(
        [segment("мы уже уже готовы")],
        [segment("мы уже готовы", slots=[0, 1, 3])],
    )
    now = 0
    matches = gigaam_candidates._matches

    def expires_after_first_match(*args):
        nonlocal now
        for match in matches(*args):
            yield match
            now = 1

    monkeypatch.setattr(gigaam_candidates, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(gigaam_candidates, "_matches", expires_after_first_match)
    assert gigaam_candidates.detect(raw, 1, deadline=1) == {
        "status": "unavailable",
        "reason": "deadline",
        "items": [],
    }
