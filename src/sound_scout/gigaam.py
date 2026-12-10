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
import stat
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

from sound_scout import guard, paths, proc
from sound_scout.config import MIB, Config
from sound_scout.runs import Run

ENGINE = "gigaam"
MODEL_NAME = "v4_rnnt"
IMPLEMENTATION = "gigaam.model.GigaAMDualASR"
MODEL_FILES = (
    "v4_rnnt.ckpt",
    "v4_rnnt_raw_tokenizer.model",
    "v4_rnnt_e2e_tokenizer.model",
)
RUNTIME_PACKAGES = (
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
WORKER = Path(__file__).with_name("gigaam_worker.py")
MAX_OUTPUT_BYTES = 8 * MIB
AUDIO_FILE = "gigaam-input.npy"
REQUEST_FILE = "gigaam-request.json"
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
        },
        "environment": environment,
    }
    if reason is None:
        with _PROBE_CACHE_LOCK:
            _PROBE_CACHE[cache_key] = result
    return result, reason


def _run_transcription(config: Config, audio_path: Path, request_path: Path) -> dict[str, object]:
    """Run one inference in the configured interpreter; no retries, service or network."""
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


def transcribe(mono16k: np.ndarray, run: Run, config: Config):
    """Transcribe the prepared source signal and write the standard immutable ASR artifacts."""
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
    try:
        asr._write_files(
            asr_dir,
            {
                AUDIO_FILE: audio_buffer.getvalue(),
                REQUEST_FILE: asr._json_bytes(request),
            },
            config,
        )
        document = _run_transcription(config, audio_path, request_path)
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
            "device": asr.DEVICE,
            "local_files_only": True,
        },
        "code": identity["code"],
        "environment": identity["environment"],
        "inference": {
            "language": "ru",
            "word_timestamps": True,
            "method": method,
            "longform_threshold_s": 30.0,
            "device": asr.DEVICE,
            "fp16_encoder": False,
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
        "device": asr.DEVICE,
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


def _source_files(source: Path) -> list[Path]:
    files = sorted((source / "gigaam").glob("*.py")) + [source / "pyproject.toml"]
    required = {source / "gigaam" / "__init__.py", source / "gigaam" / "model.py"}
    if not required.issubset(files) or not all(_regular_file(path) for path in files):
        raise ValueError("not a GigaAM source checkout")
    return files


def _probe_cache_key(python: Path, source: Path, models: Path, revision: str) -> tuple[object, ...]:
    paths = [python, *_source_files(source), *(models / name for name in MODEL_FILES)]

    def token(path: Path) -> tuple[object, ...]:
        info = path.stat()
        return str(path), info.st_size, info.st_mtime_ns, stat.S_IMODE(info.st_mode)

    return revision, *(token(path) for path in paths)


def _source_tree_sha256(source: Path, cancelled: Callable[[], bool] | None = None) -> str:
    """Hash the executable Python sources and manifest, including uncommitted code changes."""
    digest = hashlib.sha256()
    for path in _source_files(source):
        if cancelled is not None and cancelled():
            raise _ProbeStopped
        relative = path.relative_to(source).as_posix().encode("utf-8")
        content = path.read_bytes()
        for part in (relative, content):
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
    return digest.hexdigest()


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
