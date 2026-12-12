"""Одноразовые команды пишут JSON в stdout. Resident отвечает по локальному сокету на fd 0."""

import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import re
import signal
import socket
import stat
import sys
import tempfile
import time
import tomllib
import wave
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
ASR_RETURN_RESERVE_SECONDS = 2
RESIDENT_REQUEST_SECONDS = 180
VAD_BYTES = 5_417_979
VAD_SHA256 = "b0673c0184bc30c4839e6e878d1a9d70c86fa538a29e55b24c382ddcb9afb2bf"
VAD_THRESHOLDS = {
    "threshold": 0.5,
    "neg_threshold": 0.35,
    "min_speech_duration": 0.1,
    "min_silence_duration": 0.1,
}
CPU_THREADS = 4
MODEL_FILES = ("v4_rnnt.ckpt", "v4_rnnt_raw_tokenizer.model", "v4_rnnt_e2e_tokenizer.model")
MAX_OUTPUT_BYTES = 8 * 1024**2
AUDIO_FILE = "gigaam-input.npy"
REQUEST_FILE = "gigaam-request.json"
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


def _load(source: Path, models: Path, cuda: bool):
    sys.path.insert(0, str(source))
    import gigaam
    import torch

    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(1)
    if cuda:
        if not torch.cuda.is_available():
            raise SystemExit(45)
        # Оставляем запас для контекста драйвера вне аллокатора PyTorch.
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(0.75, (2.7 * 1024**3) / total), 0)
    started = time.monotonic()
    model = gigaam.load_model(
        str(models / "v4_rnnt.ckpt"),
        device="cuda" if cuda else "cpu",
        fp16_encoder=cuda,
        use_flash=False,
        download_root=str(models),
    )
    if cuda:
        parameter = next(model.encoder.parameters())
        if not parameter.is_cuda or parameter.dtype != torch.float16:
            raise SystemExit(46)
        torch.cuda.synchronize()
    return model, round((time.monotonic() - started) * 1000)


def vad_checkpoint(models: Path | None) -> tuple[dict, bytes | None]:
    """Один снимок для сверки и загрузки: не открываем путь повторно после проверки."""
    settings = {
        "device": "cpu",
        "sample_rate": SAMPLE_RATE,
        "step_s": VAD_STEP_SECONDS,
        "sha256": VAD_SHA256,
        **VAD_THRESHOLDS,
    }
    try:
        if models is None:
            raise FileNotFoundError
        fd = os.open(models / "vad.ckpt", os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size != VAD_BYTES:
                return {"settings": settings, "error": "invalid"}, None
            with os.fdopen(fd, "rb", closefd=False) as f:
                data = f.read(VAD_BYTES + 1)
        finally:
            os.close(fd)
    except FileNotFoundError:
        return {"settings": settings, "error": "missing"}, None
    except OSError:
        return {"settings": settings, "error": "unreadable"}, None
    if hashlib.sha256(data).hexdigest() != VAD_SHA256:
        return {"settings": settings, "error": "invalid"}, None
    return {"settings": settings, "error": None}, data


def valid_spans(spans: object, duration_s: float) -> bool:
    if not isinstance(spans, list):
        return False
    previous = 0.0
    for pair in spans:
        if not isinstance(pair, list | tuple) or len(pair) != 2:
            return False
        start, end = pair
        if not all(type(t) in (float, int) for t in pair):
            return False
        if not previous <= start < end <= duration_s:
            return False
        previous = end
    return True


def _native_vad(models: Path, expected: dict, samples, deadline: float) -> dict:
    try:
        identity, data = vad_checkpoint(models)
        if identity != expected:
            return {"error": "changed"}
        if data is None:
            return {"error": identity["error"]}
        if time.monotonic() >= deadline:
            return {"error": "deadline"}

        from collections import defaultdict
        from typing import Any

        import numpy as np
        import torch
        from gigaam import vad_utils
        from omegaconf import DictConfig
        from omegaconf.base import ContainerMetadata, Metadata
        from omegaconf.nodes import AnyNode

        allowed = [defaultdict, dict, ContainerMetadata, Metadata, DictConfig, AnyNode, Any]
        with torch.serialization.safe_globals(allowed):
            checkpoint = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        vad = vad_utils.GigaAMVAD(checkpoint["cfg"])
        vad.load_state_dict(checkpoint["state_dict"], strict=True)
        vad.eval()
        if vad.step_sec != VAD_STEP_SECONDS:
            return {"error": "step"}
        if time.monotonic() >= deadline:
            return {"error": "deadline"}
        probs = vad.speech_probs(torch.from_numpy(samples)).numpy()
        if probs.ndim != 1 or not len(probs) or not np.all((probs >= 0) & (probs <= 1)):
            return {"error": "probabilities"}
        duration_s = len(samples) / SAMPLE_RATE
        spans = vad_utils.speech_timestamps(probs, vad.step_sec, duration_s, **VAD_THRESHOLDS)
        if not valid_spans(spans, duration_s):
            return {"error": "intervals"}
        return {"spans": spans}
    except Exception:
        # Ошибка необязательного измерения не должна потерять уже полученный текст ASR.
        return {"error": "failed"}


def _transcribe(
    source: Path, models: Path, audio_path: Path, request_path: Path, resident=None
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
        model, model_load_ms = _load(source, models, False) if resident is None else (resident, 0)
        inference_started = time.monotonic()
        if duration_s > LONGFORM_THRESHOLD_SECONDS:
            result = model.transcribe_longform(
                str(wav_path),
                word_timestamps=True,
                vad=_vad_from_spans(request["speech_spans"]),
                fr_num_workers=0,
                **({"fr_batch_size": 1} if resident is not None else {}),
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
        document = {
            "outputs": outputs,
            "implementation": f"{type(model).__module__}.{type(model).__qualname__}",
            "method": method,
            "timing": {"model_load_ms": model_load_ms, "inference_ms": inference_ms},
            "network_guard_active": True,
        }
        if "gigaam_vad" in request:
            document["gigaam_vad"] = _native_vad(
                models, request["gigaam_vad"], samples, request.get("vad_deadline", 0.0)
            )
        return document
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


def source_files(source: Path) -> list[Path]:
    files = sorted((source / "gigaam").glob("*.py")) + [source / "pyproject.toml"]
    required = {source / "gigaam" / "__init__.py", source / "gigaam" / "model.py"}
    if not required.issubset(files) or not all(stat.S_ISREG(p.stat().st_mode) for p in files):
        raise ValueError("not a GigaAM source checkout")
    return files


def source_digest(source: Path, check) -> str:
    digest = hashlib.sha256()
    for path in source_files(source):
        check()
        relative = path.relative_to(source).as_posix().encode("utf-8")
        for part in (relative, path.read_bytes()):
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
    return digest.hexdigest()


def _serve(config: Path) -> None:
    """Один владелец, один запрос за раз. Без слушающего сокета и произвольных путей."""
    os.umask(0o077)
    signal.alarm(60)
    worker_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    settings = tomllib.loads(config.read_text(encoding="utf-8"))
    cfg = settings["asr"]
    if (cfg["engine"], cfg["model"], cfg["gigaam_device"]) != ("gigaam", "v4_rnnt", "cuda"):
        raise ValueError("invalid CUDA configuration")
    root = Path(settings["data_root"]).resolve() / "runs"
    source, models = Path(cfg["gigaam_source"]), Path(cfg["gigaam_model_dir"])
    hashes = {}
    for name in MODEL_FILES:
        with (models / name).open("rb") as f:
            hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
    identity = {
        "files": hashes,
        "tree": source_digest(source, lambda: None),
        "worker_sha256": worker_sha256,
        "environment": _identity(),
    }
    with socket.socket(fileno=os.dup(0)) as channel:
        if channel.family != socket.AF_UNIX:
            raise ValueError("local channel required")
        model, _ = _load(source, models, True)
        # ffmpeg открывает путь по имени. У безымянного файла нет остатка даже после SIGKILL.
        with tempfile.TemporaryFile(dir=root.parent) as tmp:
            with wave.open(tmp, "wb") as wav:
                wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))
                wav.writeframes(bytes(SAMPLE_RATE * 2))
            tmp.flush()
            path = f"/proc/{os.getpid()}/fd/{tmp.fileno()}"
            _heads(model.transcribe(path, word_timestamps=True))
        channel.sendall(b"R")
        signal.alarm(0)
        with channel.makefile("rb") as requests:
            while line := requests.readline(4097):
                signal.alarm(RESIDENT_REQUEST_SECONDS)
                if len(line) > 4096 or not line.endswith(b"\n"):
                    raise ValueError("invalid request size")
                request = json.loads(line)
                run = request["run"]
                if not re.fullmatch("[a-f0-9]{32}", run):
                    raise ValueError("invalid run")
                if request["identity"] != identity:
                    channel.sendall(b'{"error":"identity_mismatch"}\n')
                    raise SystemExit(43)
                folder = root / run / "asr"
                audio, meta = folder / AUDIO_FILE, folder / REQUEST_FILE
                if any(p.resolve() != p for p in (audio, meta)):
                    raise ValueError("unexpected run path")
                result = _transcribe(source, models, audio, meta, resident=model)
                result.update(run=run, device="cuda", fp16_encoder=True)
                data = json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
                if len(data) > MAX_OUTPUT_BYTES:
                    raise ValueError("oversized response")
                channel.sendall(data + b"\n")
                del data, result, request, line
                signal.alarm(0)


def main() -> None:
    _offline()
    if len(sys.argv) < 2:
        raise ValueError("expected identity or transcribe")
    if sys.argv[1] == "resident" and len(sys.argv) == 4:
        # Изолированный Python не содержит пакета sound_scout; proc зависит только от stdlib.
        sys.path.insert(0, str(Path(__file__).parent))
        from proc import die_with_parent

        sys.path.pop(0)
        die_with_parent(int(sys.argv[3]))
        try:
            _serve(Path(sys.argv[2]))
        except FileNotFoundError:
            raise SystemExit(40) from None
        except ImportError:
            raise SystemExit(41) from None
        except MemoryError:
            raise SystemExit(42) from None
        except Exception as error:
            raise SystemExit(42 if type(error).__name__ == "OutOfMemoryError" else 44) from None
        return
    if sys.argv[1] == "identity" and len(sys.argv) == 3:
        document = _identity()
    elif sys.argv[1] == "transcribe" and len(sys.argv) == 6:
        document = _transcribe(*(Path(value) for value in sys.argv[2:]))
    else:
        raise ValueError("invalid GigaAM worker arguments")
    sys.stdout.write(json.dumps(document, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
