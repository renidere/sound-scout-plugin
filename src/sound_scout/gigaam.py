"""The bounded, offline subprocess boundary for the isolated GigaAM runtime (R09–R12).

The main environment keeps its onnxruntime version. The operator selects the already installed
interpreter, source checkout and model directory in `asr`; neither CLI nor MCP accepts them.
"""

import contextlib
import hashlib
import io
import json
import math
import os
import re
import socket
import stat
import threading
import time
from collections.abc import Callable, Mapping
from itertools import pairwise
from pathlib import Path

import numpy as np

from sound_scout import gigaam_worker, guard, paths, proc
from sound_scout.config import MIB, Config
from sound_scout.runs import Run

ENGINE = "gigaam"
MODEL_NAME = "v4_rnnt"
IMPLEMENTATION = "gigaam.model.GigaAMDualASR"
MODEL_FILES = gigaam_worker.MODEL_FILES
RUNTIME_PACKAGES = gigaam_worker.PACKAGES
WORKER = Path(__file__).with_name("gigaam_worker.py")
MAX_OUTPUT_BYTES = gigaam_worker.MAX_OUTPUT_BYTES
AUDIO_FILE = gigaam_worker.AUDIO_FILE
REQUEST_FILE = gigaam_worker.REQUEST_FILE
VAD_REASONS = {
    "missing": "Нет файла весов GigaAM VAD (vad.ckpt)",
    "unreadable": "Не удалось прочитать vad.ckpt",
    "invalid": "Размер или SHA-256 файла vad.ckpt не совпадает с эталоном",
    "changed": "После проверки изменились веса или настройки GigaAM VAD",
    "deadline": "Недостаточно времени для расчёта GigaAM VAD до завершения запроса",
    "step": "Шаг GigaAM VAD отличается от 40 мс",
    "probabilities": "GigaAM VAD не вернул корректные вероятности речи",
    "intervals": "GigaAM VAD вернул некорректные интервалы речи",
    "failed": "Сбой загрузки или расчёта GigaAM VAD",
    "response": "Нет корректного ответа GigaAM VAD",
}
IDENTITY_OUTPUT_BYTES = 64 * 1024
IDENTITY_TIMEOUT_SECONDS = 30
_REVISION = re.compile(r"[0-9a-f]{40}")
_PROBE_CACHE: dict[tuple[object, ...], dict[str, object]] = {}
_PROBE_CACHE_LOCK = threading.Lock()


class GigaAMError(Exception):
    """The isolated process failed or returned a response outside its contract."""


class _ProbeStopped(Exception):
    pass


def probe(
    config: Config,
    *,
    deadline: float | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[dict[str, object], str | None]:
    """Content identity without inference, bounded and cached by source and file metadata."""
    asr = config.asr
    python = _configured_path(asr.gigaam_python)
    source = _configured_path(asr.gigaam_source)
    models = _configured_path(asr.gigaam_model_dir)
    empty: dict[str, object] = {
        "model": {"name": MODEL_NAME, "revision": None, "files": {}},
        "code": {"name": "GigaAM", "revision": None, "tree_sha256": None},
        "environment": {"python": None, "packages": {}, "network_guard_active": False},
    }

    def should_stop() -> bool:
        return (cancelled is not None and cancelled()) or (
            deadline is not None and time.monotonic() >= deadline
        )

    if should_stop():
        return empty, "GigaAM identity probe was cancelled or exceeded its deadline"
    if python is None or not _regular_file(python) or not os.access(python, os.X_OK):
        return empty, "asr.gigaam_python is not an executable regular file"
    if source is None or not source.is_dir():
        return empty, "asr.gigaam_source is not an existing directory"
    revision = _source_revision(source)
    if revision is None:
        return empty, "asr.gigaam_source has no readable Git revision"
    if models is None or not models.is_dir():
        return empty, "asr.gigaam_model_dir is not an existing directory"
    try:
        cache_key = _probe_cache_key(python, source, models, revision)
        worker_code = {}
        if asr.gigaam_device == "cuda":
            worker_code["worker_sha256"] = hashlib.sha256(WORKER.read_bytes()).hexdigest()
            cache_key += (worker_code["worker_sha256"],)
    except (OSError, ValueError):
        return empty, "asr.gigaam_source or asr.gigaam_model_dir is not readable"
    with _PROBE_CACHE_LOCK:
        cached = _PROBE_CACHE.get(cache_key)
    if cached is not None:
        return cached, None
    try:
        files = {}
        for name in MODEL_FILES:
            path = models / name
            files[name] = {
                "bytes": path.stat().st_size,
                "sha256": _sha256_file(path, should_stop),
            }
        tree_sha256 = _source_tree_sha256(source, should_stop)
    except _ProbeStopped:
        return empty, "GigaAM identity probe was cancelled or exceeded its deadline"
    except (OSError, ValueError):
        return empty, "asr.gigaam_source or asr.gigaam_model_dir is not readable"
    environment, reason = _environment(config, python, source, deadline, should_stop)
    result = {
        "model": {
            "name": MODEL_NAME,
            "revision": files[MODEL_FILES[0]]["sha256"],
            "files": files,
        },
        "code": {
            "name": "GigaAM",
            "revision": revision,
            "tree_sha256": tree_sha256,
            **worker_code,
        },
        "environment": environment,
    }
    if reason is None:
        with _PROBE_CACHE_LOCK:
            _PROBE_CACHE[cache_key] = result
    return result, reason


def local_channel() -> socket.socket | None:
    if not stat.S_ISSOCK(os.fstat(0).st_mode):
        return None
    channel = socket.socket(fileno=os.dup(0))
    if channel.family != socket.AF_UNIX or channel.type != socket.SOCK_STREAM:
        channel.close()
        return None
    return channel


def _resident(config: Config, run_id: str, identity: dict) -> dict:
    channel = local_channel()
    if channel is None:
        raise GigaAMError("CUDA requires a resident GigaAM worker on a local socket pair")
    expected = {
        "files": {k: v["sha256"] for k, v in identity["model"]["files"].items()},
        "tree": identity["code"]["tree_sha256"],
        "worker_sha256": identity["code"]["worker_sha256"],
        "environment": identity["environment"],
    }
    with channel:
        channel.settimeout(config.budgets.worker_deadline_seconds)
        channel.sendall(json.dumps({"run": run_id, "identity": expected}).encode() + b"\n")
        with channel.makefile("rb") as stream:
            data = stream.readline(MAX_OUTPUT_BYTES + 2)
    if not data.endswith(b"\n") or len(data) > MAX_OUTPUT_BYTES + 1:
        raise GigaAMError("resident worker disconnected or returned an oversized response")
    result = json.loads(data)
    if result == {"error": "identity_mismatch"}:
        raise GigaAMError("resident worker identity changed; restart required")
    if (
        result.get("run") != run_id
        or result.get("device") != "cuda"
        or result.get("fp16_encoder") is not True
        or result.get("implementation") != IMPLEMENTATION
    ):
        raise GigaAMError("unexpected resident worker response")
    return result


def _run_transcription(config: Config, audio_path: Path, request_path: Path) -> dict[str, object]:
    """Run one isolated CPU inference."""
    os.environ.update(guard.OFFLINE_ENV)
    guard.disable_telemetry()
    python = _configured_path(config.asr.gigaam_python)
    source = _configured_path(config.asr.gigaam_source)
    models = _configured_path(config.asr.gigaam_model_dir)
    assert python is not None and source is not None and models is not None
    argv = [
        str(python),
        "-I",
        str(WORKER),
        "transcribe",
        str(source),
        str(models),
        str(audio_path),
        str(request_path),
    ]
    try:
        result = proc.run(
            argv,
            timeout=config.budgets.worker_deadline_seconds,
            max_output_bytes=MAX_OUTPUT_BYTES,
            memory_bytes=config.budgets.max_subprocess_memory_mib * MIB,
        )
    except OSError as error:
        raise GigaAMError(f"cannot start the GigaAM runtime: {error.strerror or error}") from None
    if result.timed_out:
        raise GigaAMError("GigaAM subprocess timed out")
    if result.truncated:
        raise GigaAMError("GigaAM subprocess output exceeded its limit")
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()[-1000:]
        raise GigaAMError(f"GigaAM subprocess exited {result.returncode}: {detail}")
    try:
        document = json.loads(result.stdout)
    except (ValueError, UnicodeDecodeError) as error:
        raise GigaAMError(f"GigaAM subprocess returned invalid JSON: {error}") from None
    if not isinstance(document, dict) or not isinstance(document.get("outputs"), dict):
        raise GigaAMError("GigaAM subprocess response has no outputs object")
    if document["outputs"].keys() != {"raw", "e2e"}:
        raise GigaAMError("GigaAM subprocess must return exactly RAW and E2E outputs")
    return document


def _hallucination_rule() -> dict[str, object]:
    from sound_scout import asr

    return {
        "silent_span_rms_dbfs": asr.SILENT_SPAN_RMS_DBFS,
        "min_vad_speech_s": asr.MIN_VAD_SPEECH_S,
        "vad": "silero_vad",
    }


def vad_identity(config: Config) -> dict:
    identity, _ = gigaam_worker.vad_checkpoint(_configured_path(config.asr.gigaam_model_dir))
    return identity


def _record_vad(vad: dict, response: object, duration_s: float) -> None:
    if isinstance(response, dict):
        error = response.get("error")
        if response.keys() == {"error"} and isinstance(error, str) and error in VAD_REASONS:
            vad["error"] = error
            return
        if vad["error"] is None and response.keys() == {"spans"}:
            if gigaam_worker.valid_spans(response["spans"], duration_s):
                vad["spans"] = response["spans"]
            else:
                vad["error"] = "intervals"
            return
    vad["error"] = vad["error"] or "response"


def pause_measurement(vad: dict, duration_s: float) -> dict:
    reason = VAD_REASONS.get(vad["error"])
    gaps = None
    if "spans" not in vad:
        reason = reason or "Этап ASR не вернул результат GigaAM VAD"
    elif reason is None:
        gaps = [
            {"start": end, "end": start}
            for (_, end), (start, _) in pairwise(vad["spans"])
            if end < start
        ]
        if gaps and gaps[-1]["end"] > duration_s:
            reason, gaps = VAD_REASONS["intervals"], None
    return {
        "name": "pause_spans",
        "value": gaps,
        "unit": "s",
        "method": "gigaam_vad",
        "settings": vad["settings"],
        "limitations": [
            "GigaAM VAD: границы разрывов между интервалами речи приблизительны.",
            "Точность на естественных паузах не проверена. Разрыв не доказывает дефект речи.",
        ],
        "reason": reason,
    }


def transcribe(
    mono16k: np.ndarray,
    run: Run,
    config: Config,
    vad: dict | None = None,
    deadline: float | None = None,
):
    """Transcribe the prepared source signal and write the standard immutable ASR artifacts.

    With a VAD request, update the caller's `vad` dict in place with `spans` or `error`
    from the worker. The raw transcript never includes this measurement.
    """
    from sound_scout import acoustics, asr, doctor

    started = time.monotonic()
    asr._require_audio(mono16k, config)
    asr_dir = paths.resolve_output(run.path, asr.ASR_DIR_NAME, config)
    raw_path = asr_dir / asr.RAW_FILE_NAME
    if os.path.lexists(raw_path):
        raise asr.AsrError(
            asr.TRANSCRIPT_EXISTS,
            f"{asr.ASR_DIR_NAME}/{asr.RAW_FILE_NAME} is already in the run; "
            "the raw transcript is not rewritten",
        )
    versions, package_reason = doctor.distribution_versions("asr")
    identity, model_reason = probe(config)
    if package_reason is not None:
        return asr.Transcription("unavailable", package_reason, asr._elapsed_ms(started))
    if model_reason is not None:
        return asr.Transcription("unavailable", model_reason, asr._elapsed_ms(started))
    try:
        speech_spans = acoustics.speech_activity(mono16k, asr.SAMPLE_RATE)
    except acoustics.VadUnavailable as error:
        return asr.Transcription(
            "unavailable",
            f"{asr.VAD_UNAVAILABLE_REASON}: {error.reason}",
            asr._elapsed_ms(started),
        )
    audio_path = asr_dir / AUDIO_FILE
    request_path = asr_dir / REQUEST_FILE
    duration_s = len(mono16k) / asr.SAMPLE_RATE
    audio_buffer = io.BytesIO()
    np.save(audio_buffer, mono16k, allow_pickle=False)
    request = {"duration_s": duration_s, "speech_spans": speech_spans}
    if vad is not None:
        request["gigaam_vad"] = vad
        if deadline is None:
            deadline = started + config.budgets.worker_deadline_seconds
        if config.asr.gigaam_device == "cuda":
            deadline = min(deadline, started + gigaam_worker.RESIDENT_REQUEST_SECONDS)
        request["vad_deadline"] = deadline - gigaam_worker.ASR_RETURN_RESERVE_SECONDS
    try:
        asr._write_files(
            asr_dir,
            {
                AUDIO_FILE: audio_buffer.getvalue(),
                REQUEST_FILE: asr._json_bytes(request),
            },
            config,
        )
        cuda = config.asr.gigaam_device == "cuda"
        document = (
            _resident(config, run.run_id, identity)
            if cuda
            else _run_transcription(config, audio_path, request_path)
        )
        method = "transcribe_longform" if duration_s > 30.0 else "transcribe"
        if document.get("method") != method:
            raise GigaAMError(f"GigaAM used {document.get('method')!r}, expected {method!r}")
        if document.get("network_guard_active") is not True:
            raise GigaAMError("GigaAM subprocess did not confirm its network guard")
        outputs = _outputs(document["outputs"], duration_s)
        timing = document.get("timing")
        if not isinstance(timing, Mapping) or any(
            not isinstance(timing.get(name), int) or timing[name] < 0
            for name in ("model_load_ms", "inference_ms")
        ):
            raise GigaAMError("GigaAM subprocess returned invalid timing")
    except Exception as error:  # a stage boundary: the reason is reported, not raised (R11)
        return asr.Transcription(
            "failed", f"{type(error).__name__}: {error}", asr._elapsed_ms(started)
        )
    finally:
        for path in (audio_path, request_path, audio_path.with_suffix(".wav")):
            with contextlib.suppress(OSError):
                path.unlink()
    if vad is not None:
        _record_vad(vad, document.get("gigaam_vad"), duration_s)
    for output in outputs.values():
        output["segments"] = asr.flag_segments(output["segments"], mono16k, speech_spans)
    segments = outputs["e2e"]["segments"]
    raw = {
        "format_version": asr.RAW_FORMAT_VERSION,
        "kind": "transcript_raw",
        "run_id": run.run_id,
        "engine": ENGINE,
        "model": {
            "name": MODEL_NAME,
            "revision": identity["model"]["revision"],
            "implementation": document.get("implementation"),
            "code_revision": identity["code"]["revision"],
            "device": config.asr.gigaam_device,
            "local_files_only": True,
        },
        "code": identity["code"],
        "environment": identity["environment"],
        "inference": {
            "language": "ru",
            "word_timestamps": True,
            "method": method,
            "longform_threshold_s": 30.0,
            "device": config.asr.gigaam_device,
            "fp16_encoder": cuda,
            **({"resident": True, "fr_batch_size": 1} if cuda else {}),
            "use_flash": False,
            "cpu_threads": 4,
            "longform_vad": "existing Silero VAD speech spans",
            "longform_vad_limitation": (
                "binary 0/1 probabilities can split continuous speech at segment boundaries"
            ),
        },
        "audio": {
            "sample_rate": asr.SAMPLE_RATE,
            "frames": int(len(mono16k)),
            "duration_s": duration_s,
            "sha256": hashlib.sha256(np.ascontiguousarray(mono16k).tobytes()).hexdigest(),
            "timescale": "source",
            "offset_s": 0.0,
        },
        "info": {"language": "ru", "duration": duration_s},
        "outputs": outputs,
        "segments": segments,
        "text": outputs["e2e"]["text"],
        "flags": [asr.SUSPECT_HALLUCINATION]
        if any(
            segment[asr.SUSPECT_HALLUCINATION]
            for output in outputs.values()
            for segment in output["segments"]
        )
        else [],
        "hallucination_rule": _hallucination_rule(),
        "speech_spans": speech_spans,
        "text_postprocessing": "GigaAM RAW and E2E outputs preserved; E2E is the segment view",
        "timing": dict(timing),
        "versions": asr._versions(versions),
    }
    receipt = {
        "receipt_version": asr.RAW_FORMAT_VERSION,
        "engine": ENGINE,
        "model": identity["model"],
        "code": identity["code"],
        "environment": identity["environment"],
        "files": [
            {"name": name, **identity["model"]["files"][name]}
            for name in sorted(identity["model"]["files"])
        ],
        "device": config.asr.gigaam_device,
        **({"resident": True, "fp16_encoder": True} if cuda else {}),
        "local_files_only": True,
        "offline_env": {name: os.environ.get(name) for name in guard.OFFLINE_ENV},
        "network_guard_active": guard.network_guard_active(),
        "versions": asr._versions(versions),
        "platform": doctor.platform_info(),
        "audio_uploaded": False,
        "paid_inference_called": False,
    }
    raw_bytes = asr._json_bytes(raw)
    asr._write_artifacts(asr_dir, raw_bytes, asr._json_bytes(receipt), config)
    return asr.Transcription(
        "completed",
        None,
        asr._elapsed_ms(started),
        raw_path=raw_path,
        receipt_path=asr_dir / asr.MODEL_RECEIPT_FILE_NAME,
        raw_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        raw=raw,
    )


def _outputs(value: object, duration_s: float) -> dict[str, dict[str, object]]:
    if not isinstance(value, Mapping) or value.keys() != {"raw", "e2e"}:
        raise GigaAMError("GigaAM outputs must contain exactly RAW and E2E")
    outputs = {}
    for name, output in value.items():
        if not isinstance(output, Mapping) or not isinstance(output.get("text"), str):
            raise GigaAMError(f"GigaAM {name} output has no text")
        segments = output.get("segments")
        if not isinstance(segments, list):
            raise GigaAMError(f"GigaAM {name} output has no segment list")
        checked = []
        for segment in segments:
            if not isinstance(segment, Mapping) or not isinstance(segment.get("text"), str):
                raise GigaAMError(f"GigaAM {name} segment has no text")
            start, end = _times(segment, duration_s)
            words = segment.get("words")
            if not isinstance(words, list):
                raise GigaAMError(f"GigaAM {name} segment has no word list")
            checked_words = []
            for word in words:
                if not isinstance(word, Mapping) or not isinstance(word.get("word"), str):
                    raise GigaAMError(f"GigaAM {name} word has no text")
                word_start, word_end = _times(word, duration_s)
                checked_words.append({"start": word_start, "end": word_end, "word": word["word"]})
            if segment["text"].strip() and not checked_words:
                raise GigaAMError(f"GigaAM {name} text has no word timestamps")
            checked.append(
                {
                    "start": start,
                    "end": end,
                    "text": segment["text"],
                    "words": checked_words,
                }
            )
        outputs[name] = {"text": output["text"], "segments": checked}
    return outputs


def _times(value: Mapping[str, object], duration_s: float) -> tuple[float, float]:
    start, end = value.get("start"), value.get("end")
    if not all(
        isinstance(item, int | float) and not isinstance(item, bool) and math.isfinite(item)
        for item in (start, end)
    ):
        raise GigaAMError("GigaAM timestamps must be finite numbers")
    if start < 0 or end < start or end > duration_s + 0.1:
        raise GigaAMError("GigaAM timestamps are outside the source timescale")
    return float(start), float(end)


def write_smoke_receipt(transcription, config: Config, test: str, input_label: str) -> Path:
    """Write a receipt only for a real current GigaAMDualASR run with unflagged words."""
    from sound_scout import doctor

    raw = transcription.raw
    if transcription.status != "completed" or raw is None:
        raise doctor.ReceiptRejected(
            f"asr stage is {transcription.status!r}: {transcription.reason}"
        )
    identity, reason = probe(config)
    if reason is not None:
        raise doctor.ReceiptRejected(f"configured GigaAM runtime is unavailable: {reason}")
    if raw["model"]["revision"] != identity["model"]["revision"]:
        raise doctor.ReceiptRejected("transcription used a different GigaAM model")
    if raw["model"]["device"] != config.asr.gigaam_device:
        raise doctor.ReceiptRejected("transcription used a different GigaAM device")
    if raw["code"] != identity["code"] or raw["environment"] != identity["environment"]:
        raise doctor.ReceiptRejected("transcription used a different GigaAM code or environment")
    if transcription.flags:
        raise doctor.ReceiptRejected(f"transcription is flagged {list(transcription.flags)}")
    words = [word for segment in raw["segments"] for word in segment.get("words") or []]
    if not words:
        raise doctor.ReceiptRejected("transcription has no words")
    implementation = raw["model"].get("implementation")
    if implementation != IMPLEMENTATION:
        raise doctor.ReceiptRejected(
            f"transcription came from {implementation!r}, not {IMPLEMENTATION!r}; "
            "a substituted model proves no capability"
        )
    smoke = {
        "test": test,
        "input": input_label,
        "engine": ENGINE,
        "implementation": implementation,
        "model_revision": identity["model"]["revision"],
        "code_revision": identity["code"]["revision"],
        "environment_python": identity["environment"]["python"],
        "duration_s": raw["audio"]["duration_s"],
        "audio_sha256": raw["audio"]["sha256"],
        "segments": len(raw["segments"]),
        "words": len(words),
        "flags": list(transcription.flags),
        "elapsed_ms": transcription.elapsed_ms,
        **raw["timing"],
        "raw_sha256": transcription.raw_sha256,
    }
    return doctor.write_receipt("asr", config, smoke)


def _environment(
    config: Config,
    python: Path,
    source: Path,
    deadline: float | None,
    cancelled: Callable[[], bool],
) -> tuple[dict[str, object], str | None]:
    timeout = min(IDENTITY_TIMEOUT_SECONDS, config.budgets.max_subprocess_seconds)
    if deadline is not None:
        timeout = min(timeout, deadline - time.monotonic())
    if timeout <= 0 or cancelled():
        return _empty_environment(), "GigaAM identity probe was cancelled or exceeded its deadline"
    try:
        result = proc.run(
            [str(python), "-I", str(WORKER), "identity", str(source)],
            timeout=timeout,
            max_output_bytes=IDENTITY_OUTPUT_BYTES,
            memory_bytes=config.budgets.max_subprocess_memory_mib * MIB,
            cancelled=cancelled,
        )
    except OSError as error:
        return _empty_environment(), f"cannot start the GigaAM runtime: {error.strerror or error}"
    if result.cancelled:
        return _empty_environment(), "GigaAM runtime identity was cancelled"
    if result.timed_out:
        return _empty_environment(), "GigaAM runtime identity timed out"
    if result.returncode != 0 or result.truncated:
        return _empty_environment(), "GigaAM runtime identity process failed"
    try:
        document = json.loads(result.stdout)
    except (ValueError, UnicodeDecodeError):
        return _empty_environment(), "GigaAM runtime identity returned invalid JSON"
    if not isinstance(document, dict) or not isinstance(document.get("packages"), dict):
        return _empty_environment(), "GigaAM runtime identity has an invalid shape"
    packages = document["packages"]
    missing = [name for name in RUNTIME_PACKAGES if not isinstance(packages.get(name), str)]
    environment = {
        "python": document.get("python"),
        "packages": {name: packages.get(name) for name in RUNTIME_PACKAGES},
        "network_guard_active": document.get("network_guard_active") is True,
    }
    if missing:
        return environment, f"GigaAM runtime is missing packages: {', '.join(missing)}"
    if not environment["network_guard_active"]:
        return environment, "GigaAM runtime network guard is not active"
    return environment, None


def _empty_environment() -> dict[str, object]:
    return {"python": None, "packages": {}, "network_guard_active": False}


def _configured_path(value: str | None) -> Path | None:
    return Path(value) if value is not None else None


def _regular_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(path.stat().st_mode)
    except OSError:
        return False


def _source_revision(source: Path) -> str | None:
    git = source / ".git"
    try:
        if git.is_file():
            marker = git.read_text(encoding="utf-8").strip()
            if not marker.startswith("gitdir: "):
                return None
            git = (source / marker.removeprefix("gitdir: ")).resolve()
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if _REVISION.fullmatch(head):
            return head
        if not head.startswith("ref: "):
            return None
        ref = head.removeprefix("ref: ")
        if not ref.startswith("refs/") or ".." in ref.split("/"):
            return None
        common = git
        commondir = git / "commondir"
        if commondir.is_file():
            common = (git / commondir.read_text(encoding="utf-8").strip()).resolve()
        try:
            value = (common / ref).read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            value = ""
            for line in (common / "packed-refs").read_text(encoding="utf-8").splitlines():
                if line.endswith(f" {ref}"):
                    value = line.split(" ", 1)[0]
                    break
        return value if _REVISION.fullmatch(value) else None
    except (OSError, UnicodeDecodeError):
        return None


def _probe_cache_key(python: Path, source: Path, models: Path, revision: str) -> tuple[object, ...]:
    paths = [python, *gigaam_worker.source_files(source), *(models / name for name in MODEL_FILES)]

    def token(path: Path) -> tuple[object, ...]:
        info = path.stat()
        return str(path), info.st_size, info.st_mtime_ns, stat.S_IMODE(info.st_mode)

    return revision, *(token(path) for path in paths)


def _source_tree_sha256(source: Path, cancelled: Callable[[], bool] | None = None) -> str:
    """Hash the executable Python sources and manifest, including uncommitted code changes."""

    def check() -> None:
        if cancelled is not None and cancelled():
            raise _ProbeStopped

    return gigaam_worker.source_digest(source, check)


def _sha256_file(path: Path, cancelled: Callable[[], bool] | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(MIB):
            if cancelled is not None and cancelled():
                raise _ProbeStopped
            digest.update(chunk)
    return digest.hexdigest()


def _clear_probe_cache() -> None:
    with _PROBE_CACHE_LOCK:
        _PROBE_CACHE.clear()
