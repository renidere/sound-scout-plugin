"""Isolated GigaAM process. Its stdout is one bounded JSON document consumed by `gigaam.py`."""

import importlib.metadata
import json
import math
import os
import platform
import socket
import sys
import time
from pathlib import Path

PACKAGES = (
    "gigaam",
    "torch",
    "torchaudio",
    "numpy",
    "onnx",
    "onnxruntime",
    "soundfile",
    "sentencepiece",
    "hydra-core",
    "omegaconf",
    "tqdm",
)
SAMPLE_RATE = 16_000
LONGFORM_THRESHOLD_SECONDS = 30.0
VAD_STEP_SECONDS = 0.04
CPU_THREADS = 4
BLOCKED_EVENTS = {
    "socket.connect",
    "socket.getaddrinfo",
    "socket.gethostbyname",
    "socket.gethostbyaddr",
    "socket.getnameinfo",
    "socket.sendto",
    "socket.sendmsg",
}


def _offline() -> None:
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        ORT_DISABLE_TELEMETRY="1",
    )

    def deny(event: str, args: tuple[object, ...]) -> None:
        internet_bind = event == "socket.bind" and getattr(args[0], "family", None) in {
            socket.AF_INET,
            socket.AF_INET6,
        }
        if event in BLOCKED_EVENTS or internet_bind:
            raise RuntimeError(f"network access is disabled in the GigaAM runtime: {event}")

    sys.addaudithook(deny)


def _identity() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "packages": {name: _version(name) for name in PACKAGES},
        "network_guard_active": True,
    }


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _transcribe(
    source: Path, models: Path, audio_path: Path, request_path: Path
) -> dict[str, object]:
    import numpy as np

    request = json.loads(request_path.read_text(encoding="utf-8"))
    samples = np.load(audio_path, allow_pickle=False)
    if samples.dtype != np.float32 or samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("GigaAM input must be a finite one-dimensional float32 array")
    duration_s = len(samples) / SAMPLE_RATE
    if request.get("duration_s") != duration_s:
        raise ValueError("GigaAM input duration does not match its request")
    wav_path = audio_path.with_suffix(".wav")
    try:
        import soundfile as sf

        sf.write(wav_path, samples, SAMPLE_RATE, subtype="FLOAT")
        sys.path.insert(0, str(source))
        import gigaam
        import torch

        torch.set_num_threads(CPU_THREADS)
        torch.set_num_interop_threads(1)
        load_started = time.monotonic()
        model = gigaam.load_model(
            str(models / "v4_rnnt.ckpt"),
            device="cpu",
            fp16_encoder=False,
            use_flash=False,
            download_root=str(models),
        )
        model_load_ms = round((time.monotonic() - load_started) * 1000)
        inference_started = time.monotonic()
        if duration_s > LONGFORM_THRESHOLD_SECONDS:
            result = model.transcribe_longform(
                str(wav_path),
                word_timestamps=True,
                vad=_vad_from_spans(request["speech_spans"]),
                fr_num_workers=0,
            )
            method = "transcribe_longform"
            outputs = {name: _longform_output(head) for name, head in _heads(result).items()}
        else:
            result = model.transcribe(str(wav_path), word_timestamps=True)
            method = "transcribe"
            outputs = {
                name: _short_output(head, duration_s) for name, head in _heads(result).items()
            }
        inference_ms = round((time.monotonic() - inference_started) * 1000)
        return {
            "outputs": outputs,
            "implementation": f"{type(model).__module__}.{type(model).__qualname__}",
            "method": method,
            "timing": {"model_load_ms": model_load_ms, "inference_ms": inference_ms},
            "network_guard_active": True,
        }
    finally:
        wav_path.unlink(missing_ok=True)


def _heads(result: object) -> dict[str, object]:
    if not isinstance(result, dict) or result.keys() != {"raw", "e2e"}:
        raise ValueError("v4_rnnt must return exactly RAW and E2E heads")
    return result


def _short_output(result: object, duration_s: float) -> dict[str, object]:
    text = _text(result)
    words = [_word(item) for item in (getattr(result, "words", None) or [])]
    if text.strip() and not words:
        raise ValueError("GigaAM returned text without word timestamps")
    segments = []
    if text.strip():
        segments = [
            {
                "start": words[0]["start"] if words else 0.0,
                "end": words[-1]["end"] if words else duration_s,
                "text": text,
                "words": words,
            }
        ]
    return {"text": text, "segments": segments}


def _longform_output(result: object) -> dict[str, object]:
    segments = []
    for item in getattr(result, "segments", []):
        text = _text(item)
        words = [_word(word) for word in (getattr(item, "words", None) or [])]
        if text.strip() and not words:
            raise ValueError("GigaAM returned a longform segment without word timestamps")
        segments.append(
            {
                "start": _time(item.start),
                "end": _time(item.end),
                "text": text,
                "words": words,
            }
        )
    return {"text": _text(result), "segments": segments}


def _text(value: object) -> str:
    text = getattr(value, "text", None)
    if not isinstance(text, str):
        raise ValueError("GigaAM output text is not a string")
    return text


def _word(value: object) -> dict[str, object]:
    text = getattr(value, "text", None)
    if not isinstance(text, str):
        raise ValueError("GigaAM word text is not a string")
    return {"start": _time(value.start), "end": _time(value.end), "word": text}


def _time(value: object) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError("GigaAM returned an invalid timestamp")
    return number


def _vad_from_spans(spans: object):
    if not isinstance(spans, list):
        raise ValueError("speech_spans must be a list")

    def probabilities(audio) -> object:
        import numpy as np

        values = np.zeros(math.ceil(len(audio) / SAMPLE_RATE / VAD_STEP_SECONDS), dtype=np.float32)
        for span in spans:
            start = max(0, math.floor(float(span["start"]) / VAD_STEP_SECONDS))
            end = min(len(values), math.ceil(float(span["end"]) / VAD_STEP_SECONDS))
            values[start:end] = 1.0
        return values

    return probabilities


def main() -> None:
    _offline()
    if len(sys.argv) < 2:
        raise ValueError("expected identity or transcribe")
    if sys.argv[1] == "identity" and len(sys.argv) == 3:
        document = _identity()
    elif sys.argv[1] == "transcribe" and len(sys.argv) == 6:
        document = _transcribe(*(Path(value) for value in sys.argv[2:]))
    else:
        raise ValueError("invalid GigaAM worker arguments")
    sys.stdout.write(json.dumps(document, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
