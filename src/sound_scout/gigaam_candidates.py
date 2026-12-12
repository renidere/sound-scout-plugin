"""Conservative transcript candidates from the two saved GigaAM heads (#226)."""

import time
import unicodedata
from collections.abc import Callable, Iterator

from sound_scout import asr

MAX_RECORDS = 8192
HEADS = ("raw", "e2e")
MARKER = "вернее"
type Span = tuple[float, float]


class _Unavailable(ValueError):
    pass


def unavailable(reason: str) -> dict:
    return {"status": "unavailable", "reason": reason, "items": []}


def detect(raw: object, duration_s: float, *, deadline: float | None = None) -> dict:
    """Apply the rule to a decoded `asr/raw.json` document; no model or audio is needed."""

    def check_deadline() -> None:
        if deadline is not None and time.monotonic() >= deadline:
            raise _Unavailable("deadline")

    try:
        check_deadline()
        segments = _bounded_segments(raw, check_deadline)
        ranges, trusted = {}, {}
        for head in HEADS:
            ranges[head] = _segment_ranges(segments[head], check_deadline)
            trusted[head] = {id(s) for s in asr.trusted_segments({"segments": segments[head]})[0]}
        matches = []
        for i, j in _pairs(ranges["raw"], ranges["e2e"], check_deadline):
            left, right = segments["raw"][i], segments["e2e"][j]
            if id(left) not in trusted["raw"] or id(right) not in trusted["e2e"]:
                continue
            matches.extend(_matches(i, j, left, right, duration_s, check_deadline))
        matches.sort(key=lambda match: match[0])
        check_deadline()
    except _Unavailable as error:
        return unavailable(str(error))
    except ValueError:
        return unavailable("unusable_dual_output")
    return {"status": "completed", "reason": None, "items": [item for _, item in matches]}


def _bounded_segments(raw: object, check_deadline: Callable[[], None]) -> dict[str, list[dict]]:
    if not isinstance(raw, dict):
        raise ValueError
    outputs = raw.get("outputs")
    if outputs is None:
        raise _Unavailable("missing_dual_output")
    if not isinstance(outputs, dict):
        raise ValueError
    if any(outputs.get(head) is None for head in HEADS):
        raise _Unavailable("missing_dual_output")
    segments = {}
    count = 0
    for head in HEADS:
        output = outputs[head]
        if not isinstance(output, dict) or not isinstance(output.get("segments"), list):
            raise ValueError
        segments[head] = output["segments"]
        count += len(segments[head])
        if count > MAX_RECORDS:
            raise _Unavailable("work_limit")
        for segment in segments[head]:
            check_deadline()
            if not isinstance(segment, dict) or not isinstance(segment.get("words"), list):
                raise ValueError
            count += len(segment["words"])
            if count > MAX_RECORDS:
                raise _Unavailable("work_limit")
    return segments


def _times(item: object) -> Span | None:
    if not isinstance(item, dict):
        return None
    start, end = item.get("start"), item.get("end")
    if all(type(t) in (int, float) for t in (start, end)) and 0 <= start <= end < float("inf"):
        return start, end
    return None


def _segment_ranges(segments: list[dict], check_deadline: Callable[[], None]) -> list[Span]:
    spans = []
    previous_end = 0
    for segment in segments:
        check_deadline()
        span = _times(segment)
        if span is None or span[0] < previous_end:
            raise ValueError
        spans.append(span)
        previous_end = span[1]
    return spans


def _overlap(a: Span, b: Span) -> bool:
    return max(a[0], b[0]) < min(a[1], b[1])


def _pairs(
    raw: list[Span], e2e: list[Span], check_deadline: Callable[[], None]
) -> Iterator[tuple[int, int]]:
    """Count all positive overlaps before checking trust; None marks a non-unique match."""
    raw_match, e2e_match = {}, {}
    i = j = 0
    while i < len(raw) and j < len(e2e):
        check_deadline()
        if _overlap(raw[i], e2e[j]):
            raw_match[i] = None if i in raw_match else j
            e2e_match[j] = None if j in e2e_match else i
        raw_end, e2e_end = raw[i][1], e2e[j][1]
        i += raw_end <= e2e_end
        j += e2e_end <= raw_end
    for i, j in raw_match.items():
        check_deadline()
        if j is not None and e2e_match[j] == i:
            yield i, j


def _form(word: object) -> str | None:
    text = word.get("word") if isinstance(word, dict) else None
    if not isinstance(text, str):
        return None
    start, end = 0, len(text)
    while start < end and (text[start].isspace() or unicodedata.category(text[start])[0] == "P"):
        start += 1
    while end > start and (
        text[end - 1].isspace() or unicodedata.category(text[end - 1])[0] == "P"
    ):
        end -= 1
    text = text[start:end].casefold().replace("ё", "е")
    if text and all(c.isalpha() and unicodedata.name(c, "").startswith("CYRILLIC ") for c in text):
        return text
    return None


def _forms(
    words: list, check_deadline: Callable[[], None]
) -> tuple[list[str | None], dict[str, int | None]]:
    forms, unique = [], {}
    for i, word in enumerate(words):
        check_deadline()
        form = _form(word)
        forms.append(form)
        if form is not None:
            unique[form] = None if form in unique else i
    return forms, unique


def word_spans(words: list, segment: dict, duration_s: float) -> list[Span] | None:
    """Check a contiguous sequence of words without adjusting any source time."""
    bounds = _times(segment)
    if bounds is None:
        return None
    previous_end, end = bounds
    end = min(end, duration_s)
    spans = []
    for word in words:
        span = _times(word)
        if span is None or not previous_end <= span[0] < span[1] <= end:
            return None
        spans.append(span)
        previous_end = span[1]
    return spans


def _matches(
    raw_i: int,
    e2e_i: int,
    raw: dict,
    e2e: dict,
    duration_s: float,
    check_deadline: Callable[[], None],
) -> Iterator[tuple[tuple[float, int, int, int, int], dict]]:
    raw_forms, raw_unique = _forms(raw["words"], check_deadline)
    e2e_forms, e2e_unique = _forms(e2e["words"], check_deadline)
    for i in range(len(raw_forms) - 3):
        check_deadline()
        left, first, middle, last = raw_forms[i : i + 4]
        if first is None or left is None or raw_unique[left] != i:
            continue
        if first == middle:
            kind, length, right = "repetition", 4, last
            expected = [left, first, right]
        elif middle == MARKER and i + 4 < len(raw_forms) and last is not None:
            kind, length, right = "self_correction", 5, raw_forms[i + 4]
            if first == last or MARKER in (first, last):
                continue
            expected = [left, first, MARKER, last, right]
        else:
            continue
        if right is None or raw_unique[right] != i + length - 1:
            continue
        if left in expected[1:-1] or right in expected[1:-1]:
            continue
        j = e2e_unique.get(left)
        e2e_length = len(expected)
        if (
            j is None
            or e2e_unique.get(right) != j + e2e_length - 1
            or e2e_forms[j : j + e2e_length] != expected
        ):
            continue
        a = word_spans(raw["words"][i : i + length], raw, duration_s)
        b = word_spans(e2e["words"][j : j + e2e_length], e2e, duration_s)
        if not a or not b or not (_overlap(a[0], b[0]) and _overlap(a[-1], b[-1])):
            continue
        if kind == "repetition":
            aligned = any(_overlap(span, b[1]) for span in a[1:-1])
        else:
            aligned = all(_overlap(s, t) for s, t in zip(a[1:-1], b[1:-1], strict=True))
        if aligned:
            start = min(a[1][0], b[1][0])
            end = max(a[-2][1], b[-2][1])
            yield (
                (start, raw_i, i + 1, e2e_i, j + 1),
                {
                    "kind": kind,
                    "evidence_basis": "transcript",
                    "certainty": "uncertain",
                    "start": start,
                    "end": end,
                    "raw_words": [
                        f"$.outputs.raw.segments[{raw_i}].words[{k}]"
                        for k in range(i + 1, i + length - 1)
                    ],
                    "e2e_words": [
                        f"$.outputs.e2e.segments[{e2e_i}].words[{k}]"
                        for k in range(j + 1, j + e2e_length - 1)
                    ],
                },
            )
