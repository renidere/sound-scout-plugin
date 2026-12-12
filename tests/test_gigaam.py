"""GigaAM adapter contracts. The fake subprocess proves no model capability."""

import copy
import dataclasses
import hashlib
import json
import os
import socket
import stat
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sound_scout import (
    app,
    asr,
    doctor,
    findings,
    gigaam,
    gigaam_candidates,
    gigaam_worker,
    proc,
    report,
    schema,
    smoke,
)
from sound_scout.config import Asr, Config
from sound_scout.runs import RequestMismatch, open_run
from tests.test_gigaam_candidates import output as candidate_output
from tests.test_gigaam_candidates import segment as candidate_segment
from tests.test_ingest import write_wav
from tests.test_prominence import utterance

REVISION = "323ca6982c2238f9a7dd728e769dce09e1bcb908"
IDENTITY = {"audio": None, "model": None, "preprocessing": None, "ranges": None}


@pytest.fixture
def gigaam_config(tmp_path: Path) -> Config:
    recordings, data = tmp_path / "recordings", tmp_path / "data"
    source, models = tmp_path / "GigaAM", tmp_path / "models"
    for directory in (recordings, data, source / ".git", source / "gigaam", models):
        directory.mkdir(parents=True)
    python = tmp_path / "bin" / "python"
    python.parent.mkdir()
    python.write_bytes(b"python")
    python.chmod(0o755)
    (source / ".git" / "HEAD").write_text(REVISION + "\n", encoding="utf-8")
    (source / "gigaam" / "__init__.py").write_text("# test\n", encoding="utf-8")
    (source / "gigaam" / "model.py").write_text("# test\n", encoding="utf-8")
    (source / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    for name in gigaam.MODEL_FILES:
        (models / name).write_bytes(name.encode("utf-8"))
    return Config(
        allowed_roots=(recordings,),
        data_root=data,
        asr=Asr(
            engine="gigaam",
            model="v4_rnnt",
            gigaam_python=str(python),
            gigaam_source=str(source),
            gigaam_model_dir=str(models),
        ),
    )


def result(stdout: dict | None = None, **kwargs) -> proc.RunResult:
    values = {
        "returncode": 0,
        "stdout": json.dumps(stdout or {}, ensure_ascii=False).encode("utf-8"),
        "stderr": b"",
        "timed_out": False,
        "truncated": False,
        "duration_seconds": 0.01,
    }
    return proc.RunResult(**(values | kwargs))


def fake_outputs(duration_s: float) -> dict[str, object]:
    if duration_s > 30:
        start, end = 30.25, min(duration_s, 31.0)
    else:
        start, end = 0.25, min(duration_s, 1.0)
    words = [{"start": start, "end": end, "word": "привет"}]
    return {
        "raw": {
            "text": "привет",
            "segments": [{"start": start, "end": end, "text": "привет", "words": words}],
        },
        "e2e": {
            "text": "Привет.",
            "segments": [{"start": start, "end": end, "text": "Привет.", "words": words}],
        },
    }


@pytest.fixture
def vad_reply():
    return {}


@pytest.fixture
def fake_process(monkeypatch: pytest.MonkeyPatch, vad_reply):
    calls: list[list[str]] = []
    requests: list[dict] = []

    def run(argv, **kwargs):
        calls.append(list(argv))
        command = argv[3]
        if command == "identity":
            return result(
                {
                    "python": "3.13.test",
                    "packages": {name: "1.test" for name in gigaam.RUNTIME_PACKAGES},
                    "network_guard_active": True,
                }
            )
        assert command == "transcribe"
        request = json.loads(Path(argv[-1]).read_text(encoding="utf-8"))
        requests.append(request)
        duration_s = request["duration_s"]
        method = "transcribe_longform" if duration_s > 30 else "transcribe"
        return result(
            {
                "outputs": fake_outputs(duration_s),
                "implementation": gigaam.IMPLEMENTATION,
                "method": method,
                "timing": {"model_load_ms": 10, "inference_ms": 20},
                "network_guard_active": True,
                **vad_reply,
            }
        )

    monkeypatch.setattr(gigaam, "proc", SimpleNamespace(run=run))
    return calls, requests


@pytest.fixture
def in_process(monkeypatch):
    def execute(request, config, run, backend, identity, cancel, deadline):
        app._run_stages(request, config, run, backend, identity, deadline)

    monkeypatch.setattr(app, "_execute", execute)


@pytest.fixture
def vad_weights(monkeypatch, gigaam_config):
    path = Path(gigaam_config.asr.gigaam_model_dir) / "vad.ckpt"
    data = b"synthetic"
    path.write_bytes(data)
    monkeypatch.setattr(gigaam_worker, "VAD_BYTES", len(data))
    monkeypatch.setattr(gigaam_worker, "VAD_SHA256", hashlib.sha256(data).hexdigest())
    return path


def transcribe(config: Config, seconds: float = 2.0):
    run = open_run("gigaam", IDENTITY, config.data_root)
    audio = np.full(round(seconds * asr.SAMPLE_RATE), 0.1, dtype=np.float32)
    return gigaam.transcribe(audio, run, config)


def test_gigaam_probe_names_code_model_and_environment_without_paths(
    gigaam_config: Config, fake_process
) -> None:
    identity, reason = gigaam.probe(gigaam_config)

    assert reason is None
    assert identity["code"]["revision"] == REVISION
    assert len(identity["code"]["tree_sha256"]) == 64
    checkpoint = gigaam_config.asr.gigaam_model_dir + "/v4_rnnt.ckpt"
    assert (
        identity["model"]["revision"] == hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    )
    assert identity["model"]["files"]["v4_rnnt.ckpt"]["bytes"] == len(b"v4_rnnt.ckpt")
    assert identity["environment"]["packages"]["onnxruntime"] == "1.test"
    assert identity["environment"]["network_guard_active"] is True
    assert str(gigaam_config.allowed_roots[0].parent) not in json.dumps(identity)


def test_cuda_smoke_uses_resident_run_layout_and_removes_only_its_run(gigaam_config: Config):
    config = dataclasses.replace(
        gigaam_config, asr=dataclasses.replace(gigaam_config.asr, gigaam_device="cuda")
    )
    existing = open_run("unrelated", IDENTITY, config.data_root)
    with pytest.raises(OSError, match="interrupted"), smoke._asr_run(config) as run:
        assert run.path == config.data_root / "runs" / run.run_id
        assert len(run.run_id) == 32 and int(run.run_id, 16) > 0
        (run.path / "temporary").touch()
        raise OSError("interrupted")
    assert not run.path.exists()
    assert existing.path.is_dir()


def test_cuda_receipt_after_two_requests_on_one_channel(
    gigaam_config, fake_process, monkeypatch, vad_weights
):
    config = dataclasses.replace(
        gigaam_config, asr=dataclasses.replace(gigaam_config.asr, gigaam_device="cuda")
    )
    monkeypatch.setattr(asr.acoustics, "speech_activity", lambda *_: [{"start": 0.0, "end": 2.0}])
    client, peer = socket.socketpair()
    with client, peer:
        monkeypatch.setattr(gigaam, "local_channel", client.dup)
        peer.settimeout(2)
        for request_id in ("first", "second"):
            run = open_run(request_id, IDENTITY, config.data_root)
            reply = {
                "run": run.run_id,
                "implementation": gigaam.IMPLEMENTATION,
                "outputs": fake_outputs(2),
                "device": "cuda",
                "fp16_encoder": True,
                "method": "transcribe",
                "network_guard_active": True,
                "timing": {"model_load_ms": 0, "inference_ms": 100},
                "gigaam_vad": {"spans": [[0.1, 0.4], [0.6, 1.9]]}
                if request_id == "first"
                else {"error": "missing"},
            }
            peer.sendall(json.dumps(reply).encode() + b"\n")
            vad = gigaam.vad_identity(config)
            result = gigaam.transcribe(np.full(32000, 0.1, dtype=np.float32), run, config, vad)
            assert result.status == "completed", result.reason
            pause = gigaam.pause_measurement(vad, 2.0)
            if request_id == "first":
                assert pause["value"] == [{"start": 0.4, "end": 0.6}]
                vad_weights.unlink()
            else:
                assert pause["value"] is None and "vad.ckpt" in pause["reason"]
            request = json.loads(peer.recv(4096))
            assert request["run"] == run.run_id
            assert "vad.ckpt" not in request["identity"]["files"]
            assert request["identity"]["tree"] == result.raw["code"]["tree_sha256"]
            receipt = json.loads(result.receipt_path.read_bytes())
            assert receipt["device"] == "cuda" and receipt["fp16_encoder"] and receipt["resident"]
            assert result.raw["outputs"]["raw"]["text"] == "привет"
    assert not fake_process[1]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux CUDA worker")
def test_resident_checks_loaded_script_across_requests(gigaam_config, monkeypatch):
    cfg = dataclasses.replace(
        gigaam_config, asr=dataclasses.replace(gigaam_config.asr, gigaam_device="cuda")
    )
    root = cfg.data_root.parent
    script = root / "worker.py"
    script.write_bytes(gigaam.WORKER.read_bytes())
    monkeypatch.setattr(gigaam, "WORKER", script)
    toml = root / "test.toml"
    toml.write_text(
        f'data_root = "{cfg.data_root}"\n[asr]\nengine = "gigaam"\nmodel = "v4_rnnt"\n'
        f'gigaam_device = "cuda"\ngigaam_source = "{cfg.asr.gigaam_source}"\n'
        f'gigaam_model_dir = "{cfg.asr.gigaam_model_dir}"\n'
    )
    stub = """
import importlib.util, sys
from pathlib import Path
from types import SimpleNamespace
spec = importlib.util.spec_from_file_location('worker', sys.argv[1])
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
w._offline()
w._load = lambda *args: (SimpleNamespace(transcribe=lambda *a, **k: dict(raw={}, e2e={})), 1)
w._transcribe = lambda *a, **k: dict(implementation="gigaam.model.GigaAMDualASR")
w._serve(Path(sys.argv[2]))
"""
    monkeypatch.setattr(gigaam, "_environment", lambda *args: (gigaam_worker._identity(), None))
    client, peer = socket.socketpair()
    with client, peer:
        client.settimeout(4)
        monkeypatch.setattr(gigaam, "local_channel", client.dup)
        child = subprocess.Popen([sys.executable, "-IBc", stub, script, toml], stdin=peer)
        peer.close()
        try:
            assert client.recv(1) == b"R"
            for run_id in ("a" * 32, "b" * 32):
                identity, reason = gigaam.probe(cfg)
                assert reason is None
                assert gigaam._resident(cfg, run_id, identity)["run"] == run_id
            script.write_bytes(script.read_bytes() + b"\n# upgraded\n")
            changed, _ = gigaam.probe(cfg)
            with pytest.raises(gigaam.GigaAMError):
                gigaam._resident(cfg, "c" * 32, changed)
            assert child.wait(timeout=4) != 0
        finally:
            child.kill()
            child.wait()


def test_cuda_rejects_stale_response_without_cpu_retry(
    gigaam_config: Config, fake_process, monkeypatch
) -> None:
    config = dataclasses.replace(
        gigaam_config, asr=dataclasses.replace(gigaam_config.asr, gigaam_device="cuda")
    )
    client, peer = socket.socketpair()
    with client, peer:
        monkeypatch.setattr(gigaam, "local_channel", client.dup)
        reply = {
            "run": "f" * 32,
            "device": "cuda",
            "fp16_encoder": True,
            "implementation": gigaam.IMPLEMENTATION,
            "outputs": fake_outputs(2),
            "method": "transcribe",
            "network_guard_active": True,
            "timing": {"model_load_ms": 0, "inference_ms": 20},
        }
        peer.sendall(json.dumps(reply).encode() + b"\n")
        result = transcribe(config)
        assert result.status == "failed"
        assert "unexpected resident worker response" in result.reason
        assert all(call[3] == "identity" for call in fake_process[0])
        assert not list(config.data_root.rglob("*.npy"))


def test_no_gpu_channel_is_a_failure(gigaam_config: Config, fake_process, monkeypatch) -> None:
    config = dataclasses.replace(
        gigaam_config, asr=dataclasses.replace(gigaam_config.asr, gigaam_device="cuda")
    )
    monkeypatch.setattr(gigaam, "local_channel", lambda: None)
    result = transcribe(config)
    assert result.status == "failed"
    assert "resident GigaAM worker" in result.reason


def test_gigaam_identity_is_cached_until_a_file_changes(
    gigaam_config: Config, fake_process
) -> None:
    calls, _ = fake_process

    first = app._asr_identity(gigaam_config)
    second = app._asr_identity(gigaam_config)

    assert first == second
    assert sum(argv[3] == "identity" for argv in calls) == 1


def test_gigaam_identity_respects_cancellation_and_deadline(gigaam_config: Config) -> None:
    token = app.CancelToken()
    token.cancel()

    cancelled = app._asr_identity(gigaam_config, cancel=token)
    expired = app._asr_identity(gigaam_config, deadline=0.0)

    assert cancelled["model"]["revision"] is None
    assert expired["model"]["revision"] is None


def test_identity_skips_the_gigaam_probe_without_an_asr_layer(
    gigaam_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_probe(*args, **kwargs):
        raise AssertionError("identity must not probe GigaAM when ASR is not requested")

    monkeypatch.setattr(gigaam, "probe", unexpected_probe)
    request = app.AnalyzeRequest("x", request_id="r", layers=("measurements",))
    preflight = app._Preflight(probe=None, audio_sha256="0" * 64, description=None)  # type: ignore[arg-type]

    identity = app._identity(request, gigaam_config, preflight)

    assert identity["model"]["asr"] == {"engine": "gigaam", "model": "v4_rnnt"}
    assert "gigaam_vad" not in identity["model"]


def test_content_alone_skips_native_vad(
    gigaam_config, fake_process, vad_weights, in_process, monkeypatch
):
    wav = write_wav(gigaam_config.allowed_roots[0] / "test.wav", np.full(32000, 1000), 16000)
    monkeypatch.setattr(asr.acoustics, "speech_activity", lambda *_: [{"start": 0.0, "end": 2.0}])
    request = app.AnalyzeRequest(str(wav), layers=("content",))
    identity = app._identity(request, gigaam_config, app._Preflight(None, "0" * 64, None))
    assert "gigaam_vad" not in identity["model"]
    result = app.analyze(request, gigaam_config).result
    assert result["stages"]["asr"]["status"] == "completed" and result["measurements"] == []


def test_vad_checkpoint_closes_directory_descriptor(tmp_path):
    (tmp_path / "vad.ckpt").mkdir()
    before = len(os.listdir("/proc/self/fd"))
    identity, data = gigaam_worker.vad_checkpoint(tmp_path)
    assert data is None and identity["error"] == "invalid"
    assert len(os.listdir("/proc/self/fd")) == before


def test_gigaam_probe_reports_an_invalid_or_unreadable_checkout(
    gigaam_config: Config,
) -> None:
    pyproject = Path(gigaam_config.asr.gigaam_source) / "pyproject.toml"
    pyproject.unlink()

    identity, reason = gigaam.probe(gigaam_config)

    assert identity["code"]["revision"] is None
    assert "not readable" in reason


def test_gigaam_probe_resolves_a_linked_worktree_branch(
    gigaam_config: Config, fake_process, tmp_path: Path
) -> None:
    source = Path(gigaam_config.asr.gigaam_source)
    gitdir = tmp_path / "common" / "worktrees" / "task"
    gitdir.parent.mkdir(parents=True)
    (source / ".git").rename(gitdir)
    (source / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")
    (gitdir / "HEAD").write_text("ref: refs/heads/task\n", encoding="utf-8")
    (gitdir / "commondir").write_text("../..\n", encoding="utf-8")
    branch = tmp_path / "common" / "refs" / "heads" / "task"
    branch.parent.mkdir(parents=True)
    branch.write_text(REVISION + "\n", encoding="utf-8")

    identity, reason = gigaam.probe(gigaam_config)

    assert reason is None
    assert identity["code"]["revision"] == REVISION


def test_gigaam_writes_raw_and_e2e_with_words_and_no_whisper_confidences(
    gigaam_config: Config, fake_process, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(asr.acoustics, "speech_activity", lambda *_: [{"start": 0.0, "end": 2.0}])

    completed = transcribe(gigaam_config)

    assert completed.status == "completed", completed.reason
    raw = completed.raw
    assert raw["engine"] == "gigaam" and raw["model"]["name"] == "v4_rnnt"
    assert raw["model"]["implementation"] == gigaam.IMPLEMENTATION
    assert raw["text"] == "Привет." and raw["outputs"]["raw"]["text"] == "привет"
    assert raw["segments"] == raw["outputs"]["e2e"]["segments"]
    assert raw["segments"][0]["words"] == [{"start": 0.25, "end": 1.0, "word": "привет"}]
    assert raw["flags"] == [] and asr.trusted_segments(raw)[0] == raw["segments"]
    assert raw["hallucination_rule"] == {
        "silent_span_rms_dbfs": asr.SILENT_SPAN_RMS_DBFS,
        "min_vad_speech_s": asr.MIN_VAD_SPEECH_S,
        "vad": "silero_vad",
    }
    assert "binary 0/1" in raw["inference"]["longform_vad_limitation"]
    encoded = json.dumps(raw)
    for forbidden in ("probability", "avg_logprob", "no_speech_prob", "compression_ratio"):
        assert forbidden not in encoded
    assert sorted(path.name for path in completed.raw_path.parent.iterdir()) == [
        "model-receipt.json",
        "raw.json",
    ]
    assert stat.S_IMODE(completed.raw_path.stat().st_mode) == 0o400
    receipt = json.loads(completed.receipt_path.read_text(encoding="utf-8"))
    assert receipt["model"]["revision"] == raw["model"]["revision"]
    assert {item["name"] for item in receipt["files"]} == set(gigaam.MODEL_FILES)
    assert receipt["code"] == raw["code"] and receipt["environment"] == raw["environment"]
    assert receipt["audio_uploaded"] is False and receipt["paid_inference_called"] is False


def test_gigaam_word_prominence_reports_timing_limits_without_whisper_validation(
    gigaam_config: Config, fake_process, monkeypatch: pytest.MonkeyPatch, in_process
) -> None:
    samples, words = utterance()
    wav = gigaam_config.allowed_roots[0] / "speech.wav"
    write_wav(wav, np.round(samples * 32767), 16_000)
    duration = len(samples) / 16_000
    outputs = fake_outputs(duration)
    text = "".join(w["word"] for w in words)
    segment = {"start": 0.0, "end": duration, "text": text, "words": words}
    outputs["e2e"] = {"text": text, "segments": [segment]}
    monkeypatch.setattr(sys.modules[__name__], "fake_outputs", lambda _: outputs)

    request = app.AnalyzeRequest(str(wav), layers=("content", "measurements", "sound"))
    run = app.analyze(request, gigaam_config).run

    saved = json.loads((run.path / "result.json").read_bytes())
    findings.validate(saved, run=run)
    raw = json.loads((run.path / "asr/raw.json").read_bytes())
    assert raw["engine"] == "gigaam" and raw["segments"][0]["words"] == words
    [rates] = [m for m in saved["measurements"] if m["name"] == "speech_rates"]
    assert rates["value"][0]["word_count"] == len(words)
    assert rates["settings"]["word_time_source"] == "gigaam_e2e"
    assert "validation" not in rates
    assert "без поправки" in " ".join(rates["limitations"])
    [entry] = [m for m in saved["measurements"] if m["name"] == "word_prominence"]
    assert all(v["value"] is not None for v in entry["value"])
    assert [(v["start"], v["end"]) for v in entry["value"]] == [
        (w["start"], w["end"]) for w in words
    ]
    assert "validation" not in entry
    assert entry["settings"]["word_time_source"] == "gigaam_e2e"
    markdown = (run.path / "report.md").read_text(encoding="utf-8")
    measurements = markdown.split("## Измерения")[1].split("## ")[0]
    assert "без поправки" in measurements and "артикуляционный темп" in measurements
    for text in (" ".join(entry["limitations"]), measurements):
        assert "GigaAM E2E" in text and "приблизительн" in text
        assert "RuPro" in text and "161 мс" in text and "позже" in text
        assert "WebMAUS" in text and "автоматическ" in text and "#222" in text
        assert "0037" not in text and "0,763" not in text and "PASS" not in text
    assert saved["stages"]["audio_review"]["status"] == "unavailable"
    assert saved["capabilities"]["validated_ru"] is False


@pytest.mark.parametrize(
    ("spans", "expected"),
    [
        ([], []),
        ([[0.2, 1.8]], []),
        (
            [[0.1, 0.3], [0.3, 0.400001], [0.51, 0.6], [1.8, 1.94]],
            [{"start": 0.400001, "end": 0.51}, {"start": 0.6, "end": 1.8}],
        ),
    ],
)
def test_pause_spans_saved_from_native_vad_only(
    gigaam_config, fake_process, vad_reply, vad_weights, in_process, monkeypatch, spans, expected
):
    wav = write_wav(gigaam_config.allowed_roots[0] / "test.wav", np.full(32000, 1000), 16000)
    silero = [{"start": 0.0, "end": 2.0}]
    measured = [{"start": 0.1, "end": 0.6}, {"start": 1.4, "end": 1.9}]
    calls = []

    def speech_activity(*args):
        calls.append(len(args[0]))
        return measured if len(calls) == 2 else silero

    monkeypatch.setattr(asr.acoustics, "speech_activity", speech_activity)
    vad_reply["gigaam_vad"] = {"spans": spans}
    request = app.AnalyzeRequest(str(wav), "pauses", ("content", "measurements"))
    started = time.monotonic()
    analysis = app.analyze(request, gigaam_config)
    run = analysis.run
    vad_deadline = fake_process[1][0]["vad_deadline"]
    assert started < vad_deadline < started + gigaam_config.budgets.worker_deadline_seconds
    saved = json.loads((run.path / "result.json").read_bytes())
    findings.validate(saved, run=run)
    assert saved["status"] == "complete" and saved["findings"] == []
    raw = json.loads((run.path / "asr/raw.json").read_bytes())
    assert raw["speech_spans"] == silero and "gigaam_vad" not in raw
    assert raw["segments"][0]["words"] == fake_outputs(2)["e2e"]["segments"][0]["words"]
    [artifact] = [a for a in saved["artifacts"] if a["kind"] == "transcript_raw"]
    assert (
        hashlib.sha256((run.path / "asr/raw.json").read_bytes()).hexdigest() == artifact["sha256"]
    )
    [rates] = [m for m in saved["measurements"] if m["name"] == "speech_rates"]
    assert rates in analysis.result["measurements"]
    recording, first, second = rates["value"]
    assert recording["speech_wpm"] == 30 and recording["articulation_wpm"] == 60
    assert (first["start"], first["end"], first["word_count"]) == (0.1, 0.6, 1)
    assert (second["start"], second["end"], second["word_count"]) == (1.4, 1.9, 0)
    assert second["speech_wpm"] is None and second["speech_reason"] == "no_trusted_words"
    [fragments] = [m for m in saved["measurements"] if m["name"] == "fragment_acoustics"]
    assert [{"start": row["start"], "end": row["end"]} for row in fragments["value"]] == measured
    assert calls == [32000, 32000, 12000]  # ASR, acoustics, word_prominence
    [pause] = [m for m in saved["measurements"] if m["name"] == "pause_spans"]
    assert pause["value"] == expected and pause["reason"] is None and pause["unit"] == "s"
    assert pause["method"] == "gigaam_vad"
    assert pause["settings"] == {
        "device": "cpu",
        "sample_rate": 16000,
        "step_s": 0.04,
        "threshold": 0.5,
        "neg_threshold": 0.35,
        "min_speech_duration": 0.1,
        "min_silence_duration": 0.1,
        "sha256": hashlib.sha256(vad_weights.read_bytes()).hexdigest(),
    }
    markdown = (run.path / "report.md").read_text()
    assert "`pause_spans`" in markdown and "`gigaam_vad`" in markdown
    assert json.dumps(pause["settings"], sort_keys=True) in markdown
    for text in (" ".join(pause["limitations"]), markdown):
        assert "приблизительны" in text and "естественных паузах не проверена" in text
        assert "не доказывает дефект речи" in text
    assert app.analyze(request, gigaam_config).reused
    vad_weights.write_bytes(b"corrupted")
    with pytest.raises(RequestMismatch):
        app.analyze(request, gigaam_config)
    assert len(fake_process[1]) == 1
    assert fake_process[1][0]["gigaam_vad"]["settings"] == pause["settings"]


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("missing", "Нет файла"),
        ("invalid", "SHA-256"),
        ("failed", "Сбой"),
        ("deadline", "Недостаточно времени"),
        ("changed", "изменились"),
        ("absent", "ответа"),
        ("bad", "интервалы"),
    ],
)
def test_unavailable_pause_spans_keep_completed_stages(
    gigaam_config, fake_process, vad_reply, vad_weights, in_process, case, reason
):
    if case == "missing":
        vad_weights.unlink()
    elif case == "invalid":
        vad_weights.write_bytes(b"corrupted")
    elif case == "bad":
        vad_reply["gigaam_vad"] = {"spans": [[0, float("nan")]]}
    elif case != "absent":
        vad_reply["gigaam_vad"] = {"error": case}
    wav = write_wav(gigaam_config.allowed_roots[0] / "test.wav", np.full(32000, 1000), 16000)
    request = app.AnalyzeRequest(str(wav), layers=("content", "measurements"))
    run = app.analyze(request, gigaam_config).run
    saved = json.loads((run.path / "result.json").read_bytes())
    findings.validate(saved, run=run)
    assert saved["status"] == "complete"
    [pause] = [m for m in saved["measurements"] if m["name"] == "pause_spans"]
    assert pause["value"] is None and reason in pause["reason"]
    assert "/" not in pause["reason"]
    assert f"не получено: {pause['reason']}" in (run.path / "report.md").read_text()


@pytest.mark.parametrize(
    "spans",
    [
        [[0, 0.8], [0.79, 1]],
        [[0.9, 1], [0.3, 0.4]],
        [[0, 0]],
        [[-0.01, 1]],
        [[0, 1.001]],
        [[0, float("inf")]],
        [[False, 1]],
        [[0, "1"]],
        [[0]],
        None,
    ],
)
def test_invalid_native_intervals_are_unavailable(spans, gigaam_config, vad_weights):
    vad = gigaam.vad_identity(gigaam_config)
    gigaam._record_vad(vad, {"spans": spans}, 1.0)
    pause = gigaam.pause_measurement(vad, 1.0)
    assert pause["value"] is None and "интервалы" in pause["reason"]


def test_gigaam_longform_is_selected_above_thirty_seconds_and_keeps_source_times(
    gigaam_config: Config, fake_process, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(asr.acoustics, "speech_activity", lambda *_: [{"start": 0.0, "end": 31.0}])
    calls, requests = fake_process

    completed = transcribe(gigaam_config, 31.0)

    assert completed.status == "completed", completed.reason
    assert requests[0]["duration_s"] == 31.0
    assert requests[0]["speech_spans"] == [{"start": 0.0, "end": 31.0}]
    assert completed.raw["inference"]["method"] == "transcribe_longform"
    assert completed.raw["segments"][0]["start"] == 30.25
    assert completed.raw["segments"][0]["end"] == 31.0
    inference_call = next(argv for argv in calls if argv[3] == "transcribe")
    assert inference_call[1] == "-I"
    assert inference_call[2] == str(gigaam.WORKER)


def test_gigaam_raw_is_not_rewritten(
    gigaam_config: Config, fake_process, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(asr.acoustics, "speech_activity", lambda *_: [{"start": 0.0, "end": 2.0}])
    first = transcribe(gigaam_config)
    before = first.raw_path.read_bytes()

    with pytest.raises(asr.AsrError, match="transcript_exists"):
        transcribe(gigaam_config)

    assert first.raw_path.read_bytes() == before


@pytest.mark.parametrize("kind", ["silence", "noise", "tone"])
def test_gigaam_controls_have_no_trusted_transcript(
    kind: str, gigaam_config: Config, fake_process, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(asr.acoustics, "speech_activity", lambda *_: [])
    run = open_run(kind, IDENTITY, gigaam_config.data_root)
    frames = 2 * asr.SAMPLE_RATE
    if kind == "silence":
        audio = np.zeros(frames, dtype=np.float32)
    elif kind == "noise":
        audio = np.random.default_rng(7).uniform(-0.1, 0.1, frames).astype(np.float32)
    else:
        t = np.arange(frames) / asr.SAMPLE_RATE
        audio = (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    completed = gigaam.transcribe(audio, run, gigaam_config)

    assert completed.status == "completed"
    assert asr.trusted_segments(completed.raw)[0] == []
    assert completed.flags == (asr.SUSPECT_HALLUCINATION,)
    for output in completed.raw["outputs"].values():
        assert all(segment["suspect_hallucination"] for segment in output["segments"])
    assert "no_vad_speech" in completed.raw["segments"][0]["hallucination_signals"]


def test_gigaam_smoke_receipt_has_identity_counts_and_no_text_or_probabilities(
    gigaam_config: Config, fake_process, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(asr.acoustics, "speech_activity", lambda *_: [{"start": 0.0, "end": 2.0}])
    completed = transcribe(gigaam_config)

    path = gigaam.write_smoke_receipt(
        completed, gigaam_config, test="tests/test_gigaam.py::contract", input_label="synthetic"
    )

    text = path.read_text(encoding="utf-8")
    receipt = json.loads(text)
    assert receipt["smoke"]["engine"] == "gigaam"
    assert receipt["smoke"]["model_revision"] == completed.raw["model"]["revision"]
    assert receipt["smoke"]["code_revision"] == REVISION
    assert receipt["smoke"]["environment_python"] == "3.13.test"
    assert receipt["smoke"]["words"] == 1
    assert "mean_word_probability" not in receipt["smoke"]
    assert "Привет" not in text and str(gigaam_config.data_root) not in text
    assert (
        doctor.component_status("asr", gigaam_config, gigaam_config.data_root)["status"] == "ready"
    )


@pytest.mark.parametrize(
    "case",
    ["failed", "flagged", "no_words", "implementation", "model", "code", "environment", "missing"],
)
def test_gigaam_smoke_receipt_refusal_writes_nothing(
    case: str, gigaam_config: Config, fake_process, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(asr.acoustics, "speech_activity", lambda *_: [{"start": 0.0, "end": 2.0}])
    completed = transcribe(gigaam_config)
    raw = json.loads(json.dumps(completed.raw))
    if case == "failed":
        completed = dataclasses.replace(completed, status="failed", reason="failed")
    elif case == "flagged":
        raw["flags"] = [asr.SUSPECT_HALLUCINATION]
    elif case == "no_words":
        raw["segments"][0]["words"] = []
    elif case == "implementation":
        raw["model"]["implementation"] = "test.double"
    elif case == "model":
        model = Path(gigaam_config.asr.gigaam_model_dir) / "v4_rnnt.ckpt"
        model.write_bytes(b"different model")
    elif case == "code":
        raw["code"]["revision"] = "0" * 40
    elif case == "environment":
        raw["environment"]["python"] = "different"
    elif case == "missing":
        (Path(gigaam_config.asr.gigaam_model_dir) / "v4_rnnt.ckpt").unlink()
    completed = dataclasses.replace(completed, raw=raw)

    with pytest.raises(doctor.ReceiptRejected):
        gigaam.write_smoke_receipt(completed, gigaam_config, "negative", "synthetic")

    assert not (gigaam_config.data_root / "receipts" / "asr.json").exists()


def test_gigaam_cache_identity_changes_with_model_content(
    gigaam_config: Config, fake_process
) -> None:
    first = app._asr_identity(gigaam_config)
    model_path = Path(gigaam_config.asr.gigaam_model_dir) / "v4_rnnt.ckpt"
    model_path.write_bytes(b"changed")

    second = app._asr_identity(gigaam_config)

    assert first["engine"] == "gigaam"
    assert first["code"]["revision"] == REVISION
    assert first["model"]["revision"] != second["model"]["revision"]


def test_dependencies_pin_the_gigaam_code_model_and_runtime() -> None:
    document = (Path(__file__).parent.parent / "docs" / "dependencies.md").read_text(
        encoding="utf-8"
    )
    for value in (
        REVISION,
        gigaam_worker.VAD_SHA256,
        "3b44d3f09af3619e5a36efa86debc2807158e077457d41f683b9155ca7bd5f19",
        "dcbe2598d1b374065091832970593a06065d498a43fbb1787de73e180d0556bc",
        "f547bcb38e071694ef1ddb25d9d40c86b4ab88cd0b16ab9fd52f27dd52c48e39",
        "onnxruntime` | 1.23.2",
        "torch` | 2.15.0+cpu",
        "MIT",
    ):
        assert value in document


def test_gigaam_runtime_lock_hashes_the_interpreter_and_every_package() -> None:
    lock = json.loads(
        (Path(__file__).parent.parent / "docs" / "gigaam-runtime-lock.json").read_text(
            encoding="utf-8"
        )
    )

    assert lock["interpreter"]["python"] == "3.13.17"
    assert {item["name"] for item in lock["packages"]} == set(gigaam.RUNTIME_PACKAGES)
    for item in [lock["interpreter"], *lock["packages"]]:
        assert len(item["sha256"]) == 64 and int(item["sha256"], 16) >= 0
        assert item["bytes"] > 0


def test_gigaam_subprocess_failure_is_a_failed_stage_without_raw(
    gigaam_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(asr.acoustics, "speech_activity", lambda *_: [])

    def run(argv, **kwargs):
        if argv[3] == "identity":
            return result(
                {
                    "python": "3.13.test",
                    "packages": {name: "1.test" for name in gigaam.RUNTIME_PACKAGES},
                    "network_guard_active": True,
                }
            )
        return result(returncode=1, stdout=b"", stderr=b"model load failed")

    monkeypatch.setattr(gigaam.proc, "run", run)
    run_record = open_run("failure", IDENTITY, gigaam_config.data_root)
    audio = np.zeros(2 * asr.SAMPLE_RATE, dtype=np.float32)
    completed = gigaam.transcribe(audio, run_record, gigaam_config)

    assert completed.status == "failed" and "model load failed" in completed.reason
    assert completed.raw_path is None
    assert not (run_record.path / "asr" / "raw.json").exists()
    assert sorted((run_record.path / "asr").iterdir()) == []


@pytest.mark.parametrize("seconds", [2.0, 31.0])
@pytest.mark.parametrize("resident", [False, True])
def test_gigaam_worker_transcribes_short_and_longform_with_stubs(
    seconds: float, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resident, vad_weights
) -> None:
    source, models = tmp_path / "GigaAM", vad_weights.parent
    audio_path = tmp_path / "input.npy"
    request_path = tmp_path / "request.json"
    samples = np.full(round(seconds * asr.SAMPLE_RATE), 0.1, dtype=np.float32)
    np.save(audio_path, samples, allow_pickle=False)
    request = {
        "duration_s": seconds,
        "speech_spans": [{"start": 0.0, "end": seconds}],
        "gigaam_vad": gigaam_worker.vad_checkpoint(models)[0],
        "vad_deadline": time.monotonic() + 60,
    }
    request_path.write_text(json.dumps(request))
    calls = []
    word = SimpleNamespace(text="привет", start=0.25, end=1.0)
    short = SimpleNamespace(text="привет", words=[word])
    longform = SimpleNamespace(
        text="привет",
        segments=[SimpleNamespace(text="привет", start=0.25, end=1.0, words=[word])],
    )

    class FakeModel:
        def transcribe(self, path, **kwargs):
            calls.append(("transcribe", kwargs))
            return {"raw": short, "e2e": short}

        def transcribe_longform(self, path, **kwargs):
            calls.append(("transcribe_longform", kwargs))
            return {"raw": longform, "e2e": longform}

    FakeModel.__module__ = "gigaam.model"
    FakeModel.__qualname__ = "GigaAMDualASR"
    spans = [(0.08, 0.32), (seconds - 0.8, seconds - 0.4)]

    def load(stream, *, map_location, weights_only):
        calls.append(("load", stream.read(), map_location, weights_only))
        return {"cfg": "config", "state_dict": "state"}

    class Vad:
        step_sec = 0.04

        def __init__(self, cfg):
            self.cfg = cfg

        def load_state_dict(self, state, *, strict):
            calls.append(("state", self.cfg, state, strict))

        def eval(self):
            calls.append("eval")

        def speech_probs(self, audio):
            calls.append(("probs", np.array_equal(audio, samples)))
            return SimpleNamespace(numpy=lambda: np.array([0.75, 0.1]))

    def timestamps(probs, step, duration, **kwargs):
        calls.append(("timestamps", probs.tolist(), step, duration, kwargs))
        return spans

    vad_utils = SimpleNamespace(GigaAMVAD=Vad, speech_timestamps=timestamps)
    fake_gigaam = SimpleNamespace(
        load_model=lambda *args, **kwargs: FakeModel(), vad_utils=vad_utils
    )
    fake_torch = SimpleNamespace(
        set_num_threads=lambda _: None,
        set_num_interop_threads=lambda _: None,
        serialization=SimpleNamespace(safe_globals=nullcontext),
        from_numpy=lambda x: x,
        load=load,
    )
    monkeypatch.setitem(sys.modules, "omegaconf", SimpleNamespace(DictConfig=dict))
    monkeypatch.setitem(sys.modules, "omegaconf.nodes", SimpleNamespace(AnyNode=object))
    monkeypatch.setitem(
        sys.modules, "omegaconf.base", SimpleNamespace(ContainerMetadata=dict, Metadata=dict)
    )
    monkeypatch.setitem(sys.modules, "gigaam", fake_gigaam)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(
        sys.modules,
        "soundfile",
        SimpleNamespace(write=lambda path, *args, **kwargs: Path(path).write_bytes(b"wav")),
    )
    monkeypatch.setattr(sys, "path", list(sys.path))

    model = FakeModel() if resident else None
    document = gigaam_worker._transcribe(source, models, audio_path, request_path, model)

    method = "transcribe_longform" if seconds > 30 else "transcribe"
    assert document["method"] == method
    assert document["implementation"] == gigaam.IMPLEMENTATION
    assert document["outputs"]["raw"]["segments"][0]["words"] == [
        {"start": 0.25, "end": 1.0, "word": "привет"}
    ]
    assert calls[0][0] == method
    assert calls[1:] == [
        ("load", b"synthetic", "cpu", True),
        ("state", "config", "state", True),
        "eval",
        ("probs", True),
        ("timestamps", [0.75, 0.1], 0.04, seconds, gigaam_worker.VAD_THRESHOLDS),
    ]
    assert document["gigaam_vad"] == {"spans": spans}
    if seconds > 30:
        probabilities = calls[0][1]["vad"](samples)
        assert set(probabilities) == {1.0}
        assert calls[0][1].get("fr_batch_size") == (1 if resident else None)
    assert not audio_path.with_suffix(".wav").exists()

    request_path.write_text(json.dumps({**request, "vad_deadline": 0.0}))
    calls.clear()
    expired = gigaam_worker._transcribe(source, models, audio_path, request_path, model)
    assert expired["outputs"] == document["outputs"]
    assert expired["gigaam_vad"] == {"error": "deadline"}
    assert len(calls) == 1 and calls[0][0] == method
    request_path.write_text(json.dumps(request))

    def fail(*args, **kwargs):
        raise RuntimeError(str(vad_weights))

    fake_torch.load = fail
    failed = gigaam_worker._transcribe(source, models, audio_path, request_path, model)
    assert failed["outputs"] == document["outputs"]
    assert failed["gigaam_vad"] == {"error": "failed"}
    vad_weights.write_bytes(b"corrupted")
    changed = gigaam_worker._transcribe(source, models, audio_path, request_path, model)
    assert changed["outputs"] == document["outputs"]
    assert changed["gigaam_vad"] == {"error": "changed"}
    for error in ("invalid", "missing"):
        if error == "missing":
            vad_weights.unlink()
        request["gigaam_vad"] = gigaam_worker.vad_checkpoint(models)[0]
        request_path.write_text(json.dumps(request))
        unavailable = gigaam_worker._transcribe(source, models, audio_path, request_path, model)
        assert unavailable["outputs"] == document["outputs"]
        assert unavailable["gigaam_vad"] == {"error": error}


def test_gigaam_worker_error_removes_the_temporary_wav(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, models = tmp_path / "source", tmp_path / "models"
    source.mkdir()
    models.mkdir()
    audio_path = tmp_path / "input.npy"
    request_path = tmp_path / "request.json"
    np.save(audio_path, np.zeros(asr.SAMPLE_RATE, dtype=np.float32), allow_pickle=False)
    request_path.write_text(json.dumps({"duration_s": 1.0, "speech_spans": []}), encoding="utf-8")

    class BrokenModel:
        def transcribe(self, path, **kwargs):
            raise RuntimeError("inference failed")

    monkeypatch.setitem(
        sys.modules, "gigaam", SimpleNamespace(load_model=lambda *args, **kwargs: BrokenModel())
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(set_num_threads=lambda _: None, set_num_interop_threads=lambda _: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "soundfile",
        SimpleNamespace(write=lambda path, *args, **kwargs: Path(path).write_bytes(b"wav")),
    )
    monkeypatch.setattr(sys, "path", list(sys.path))

    with pytest.raises(RuntimeError, match="inference failed"):
        gigaam_worker._transcribe(source, models, audio_path, request_path)

    assert not audio_path.with_suffix(".wav").exists()


def test_engine_routing_uses_gigaam_success_and_error_paths(
    gigaam_config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = SimpleNamespace(
        mono16k=SimpleNamespace(samples=np.zeros(asr.SAMPLE_RATE, dtype=np.float32)),
        source=SimpleNamespace(duration_s=1.0),
    )
    run = open_run("routing", IDENTITY, gigaam_config.data_root)

    def unexpected_whisper(*args):
        raise AssertionError("the GigaAM configuration must not call faster-whisper")

    monkeypatch.setattr(asr, "transcribe", unexpected_whisper)
    monkeypatch.setattr(
        gigaam,
        "transcribe",
        lambda *args: asr.Transcription(
            "completed",
            None,
            1,
            raw_sha256="0" * 64,
            raw={"segments": [], "text": "", "flags": []},
        ),
    )

    completed = app._asr_stage(prepared, run, gigaam_config)

    assert completed["entry"]["status"] == "completed"
    assert completed["fragment"]["artifact"]["sha256"] == "0" * 64

    def fail(*args):
        raise ValueError("worker failed")

    monkeypatch.setattr(gigaam, "transcribe", fail)
    failed = app._asr_stage(prepared, run, gigaam_config)

    assert failed["entry"]["status"] == "failed"
    assert failed["errors"][0]["code"] == app.INTERNAL_ERROR
    assert "worker failed" in failed["entry"]["reason"]


@pytest.fixture
def candidate_run(gigaam_config, fake_process, monkeypatch, in_process):
    raw_segments = [
        candidate_segment("мы уже уже готовы", start=1),
        candidate_segment("берём синий вернее красный образец", start=31),
    ]
    e2e_segments = [
        candidate_segment("Мы уже готовы.", start=1, slots=[0, 2, 3]),
        candidate_segment("Берем синий, вернее красный образец.", start=31),
    ]
    outputs = {"raw": candidate_output(*raw_segments), "e2e": candidate_output(*e2e_segments)}
    wav = write_wav(gigaam_config.allowed_roots[0] / "test.wav", np.full(33 * 16000, 1000), 16000)
    monkeypatch.setattr(sys.modules[__name__], "fake_outputs", lambda _: outputs)
    monkeypatch.setattr(asr.acoustics, "speech_activity", lambda *_: [{"start": 0.0, "end": 33.0}])
    return app.AnalyzeRequest(str(wav), "candidates", ("content",)), outputs


def test_gigaam_saves_transcript_candidates_and_russian_playback_cues(
    gigaam_config, candidate_run, monkeypatch
):
    request, outputs = candidate_run
    monkeypatch.setattr(report.getpass, "getuser", lambda: "words")
    analysis = app.analyze(request, gigaam_config)
    run = analysis.run
    saved = json.loads((run.path / "result.json").read_bytes())
    assert saved == analysis.result
    findings.validate(saved, run=run)
    assert "gigaam_candidates" not in json.dumps(report.compact(saved))

    raw_path = run.path / "asr/raw.json"
    raw_bytes = raw_path.read_bytes()
    raw = json.loads(raw_bytes)
    assert stat.S_IMODE(raw_path.stat().st_mode) == 0o400
    assert raw["run_id"] == saved["run_id"] == run.run_id
    assert raw["inference"]["method"] == "transcribe_longform"
    assert raw["audio"]["timescale"] == "source"
    assert raw["segments"] == raw["outputs"]["e2e"]["segments"]
    assert "gigaam_candidates" not in raw
    for head, output in outputs.items():
        assert raw["outputs"][head]["text"] == output["text"]
        assert [s["words"] for s in raw["outputs"][head]["segments"]] == [
            s["words"] for s in output["segments"]
        ]
    assert saved["transcript"]["raw"] == {"artifact_ref": "transcript-raw"}
    [artifact] = [a for a in saved["artifacts"] if a["id"] == "transcript-raw"]
    assert artifact["path"] == "asr/raw.json"
    assert artifact["sha256"] == hashlib.sha256(raw_bytes).hexdigest()

    candidates = saved["transcript"]["gigaam_candidates"]
    record = json.loads((run.path / "work/stage-asr.json").read_bytes())
    assert app.CHECKPOINT not in record
    assert record["fragment"]["gigaam_candidates"] == candidates
    assert candidates == gigaam_candidates.detect(raw, 33)
    assert candidates["status"] == "completed" and candidates["reason"] is None
    repeated, corrected = candidates["items"]
    assert (repeated["kind"], repeated["start"], repeated["end"]) == ("repetition", 1.25, 1.75)
    assert repeated["raw_words"] == [f"$.outputs.raw.segments[0].words[{i}]" for i in (1, 2)]
    assert repeated["e2e_words"] == ["$.outputs.e2e.segments[0].words[1]"]
    assert (corrected["kind"], corrected["start"], corrected["end"]) == (
        "self_correction",
        31.25,
        32.0,
    )
    assert corrected["raw_words"] == [f"$.outputs.raw.segments[1].words[{i}]" for i in (1, 2, 3)]
    assert corrected["e2e_words"] == [f"$.outputs.e2e.segments[1].words[{i}]" for i in (1, 2, 3)]
    assert all(
        c["evidence_basis"] == "transcript" and c["certainty"] == "uncertain"
        for c in (repeated, corrected)
    )
    assert saved["findings"] == saved["unlocalized"] == saved["transcript"]["corrections"] == []
    assert saved["assessment_status"]["diction"]["status"] == "not_assessed"
    assert not (run.path / asr.TRANSCRIPT_DIR_NAME / asr.CORRECTED_FILE_NAME).exists()
    assert not (run.path / "clips").exists()
    markdown = (run.path / "report.md").read_text(encoding="utf-8")
    transcription = markdown.split("## Транскрипт")[1].split("\n## Наблюдения")[0]
    assert "### Кандидаты GigaAM для прослушивания" in transcription
    assert "1.25–1.75 с: возможный повтор" in transcription
    assert "31.25–32.00 с: возможная самокоррекция" in transcription
    assert "синий" not in transcription and report.AUDIO_MODEL_PHRASE not in markdown
    assert app.analyze(request, gigaam_config).reused
    assert raw_path.read_bytes() == raw_bytes


def test_gigaam_candidate_validation_checks_hashed_trusted_words_and_accepts_legacy_output(
    gigaam_config, candidate_run
):
    request, _ = candidate_run
    analysis = app.analyze(request, gigaam_config)
    result, run = analysis.result, analysis.run
    legacy = copy.deepcopy(result)
    del legacy["transcript"]["gigaam_candidates"]
    findings.validate(legacy, run=run)

    failed_asr = copy.deepcopy(result)
    failed_asr["status"] = "partial"
    failed_asr["stages"]["asr"].update(status="failed", reason="ASR failed")
    failed_asr["transcript"]["raw"] = None
    with pytest.raises(
        schema.ResultValidationError, match="requires completed asr and a transcript-raw"
    ):
        schema.validate(failed_asr)

    completed_asr = copy.deepcopy(result)
    completed_asr["transcript"]["gigaam_candidates"] = gigaam_candidates.unavailable(
        "asr_not_completed"
    )
    with pytest.raises(
        schema.ResultValidationError, match="asr_not_completed requires no completed asr"
    ):
        schema.validate(completed_asr)

    wrong_order = copy.deepcopy(result)
    wrong_order["transcript"]["gigaam_candidates"]["items"].reverse()
    with pytest.raises(
        schema.ResultValidationError, match="must follow source time and original index order"
    ):
        findings.validate(wrong_order, run=run)

    candidates = result["transcript"]["gigaam_candidates"]
    repeated = candidates["items"][0]
    with pytest.raises(schema.ResultValidationError, match=r"\.e2e_words\[0\]"):
        invalid = copy.deepcopy(result)
        invalid["transcript"]["gigaam_candidates"]["items"][0]["e2e_words"] = repeated["raw_words"][
            :1
        ]
        schema.validate(invalid)
    with pytest.raises(schema.ResultValidationError, match="interval does not match"):
        end = repeated["end"]
        repeated["end"] = end + 0.1
        findings.validate(result, run=run)
    repeated["end"] = end
    with pytest.raises(schema.ResultValidationError, match="consecutive trusted words"):
        pointer = repeated["e2e_words"][0]
        repeated["e2e_words"][0] = "$.outputs.e2e.segments[0].words[9]"
        findings.validate(result, run=run)
    repeated["e2e_words"][0] = pointer

    raw_path = run.path / "asr/raw.json"
    wrong_file = copy.deepcopy(result)
    (run.path / "asr/copied.json").write_bytes(raw_path.read_bytes())
    [artifact] = [a for a in wrong_file["artifacts"] if a["id"] == "transcript-raw"]
    artifact["path"] = "asr/copied.json"
    with pytest.raises(schema.ResultValidationError, match="must point to asr/raw.json"):
        findings.validate(wrong_file, run=run)

    raw = json.loads(raw_path.read_bytes())
    raw["outputs"]["raw"]["segments"][0]["suspect_hallucination"] = True
    changed = json.dumps(raw).encode("utf-8")
    raw_path.chmod(0o600)
    raw_path.write_bytes(changed)
    with pytest.raises(schema.ResultValidationError, match="sha256 does not match"):
        findings.validate(result, run=run)
    next(a for a in result["artifacts"] if a["id"] == "transcript-raw")["sha256"] = hashlib.sha256(
        changed
    ).hexdigest()
    with pytest.raises(schema.ResultValidationError, match="consecutive trusted words"):
        findings.validate(result, run=run)


@pytest.mark.parametrize(
    ("raw", "e2e", "speech", "suspect"),
    [
        pytest.param("мы уже готовы", "Мы УЖЕ готовы.", (1, 3), ([], []), id="case-punctuation"),
        pytest.param("мы видим два образца", "мы видим 2 образца", (1, 3), ([], []), id="number"),
        pytest.param(
            "берём синий образец", "берём красный образец", (1, 3), ([], []), id="substitution"
        ),
        pytest.param(None, None, (2, 3), ([0], []), id="raw-suspect"),
        pytest.param(None, None, (2, 3), ([], [0]), id="e2e-suspect"),
        pytest.param(None, None, (1, 2), ([], [1]), id="overlapping-suspect-neighbor"),
    ],
)
def test_gigaam_saves_no_candidates_for_normalization_substitution_or_suspect_heads(
    gigaam_config, candidate_run, monkeypatch, raw, e2e, speech, suspect
):
    request, outputs = candidate_run
    if raw is not None:
        outputs.update(
            raw=candidate_output(candidate_segment(raw, start=1)),
            e2e=candidate_output(candidate_segment(e2e, start=1)),
        )
    else:
        raw_segment = outputs["raw"]["segments"][0]
        e2e_segment = outputs["e2e"]["segments"][0]
        outputs.update(raw=candidate_output(raw_segment), e2e=candidate_output(e2e_segment))
        if suspect == ([0], []):
            e2e_segment["end"] = 3
        else:
            raw_segment["end"] = 3
        if suspect == ([], [1]):
            outputs["e2e"] = candidate_output(e2e_segment, candidate_segment("дальше", start=2))
    monkeypatch.setattr(
        asr.acoustics, "speech_activity", lambda *_: [{"start": speech[0], "end": speech[1]}]
    )
    run = app.analyze(request, gigaam_config).run
    raw_document = json.loads((run.path / "asr/raw.json").read_bytes())
    for head, expected in zip(("raw", "e2e"), suspect, strict=True):
        flagged = [
            i
            for i, segment in enumerate(raw_document["outputs"][head]["segments"])
            if segment[asr.SUSPECT_HALLUCINATION]
        ]
        assert flagged == expected
    saved = json.loads((run.path / "result.json").read_bytes())
    assert saved["transcript"]["gigaam_candidates"] == {
        "status": "completed",
        "reason": None,
        "items": [],
    }


@pytest.mark.parametrize(
    ("mode", "status", "reason"),
    [
        ("empty", "completed", None),
        ("failed_asr", "unavailable", "asr_not_completed"),
        ("legacy_single_head", "unavailable", "missing_dual_output"),
        ("invalid_order", "unavailable", "unusable_dual_output"),
        ("too_many_words", "unavailable", "work_limit"),
        ("expired_rule", "unavailable", "deadline"),
        ("hard_deadline", "unavailable", "deadline"),
        ("cancelled", "unavailable", "asr_not_completed"),
    ],
)
def test_gigaam_candidate_status_survives_asr_checkpoint_and_assembly(
    gigaam_config, candidate_run, monkeypatch, mode, status, reason
):
    request, outputs = candidate_run
    if mode == "empty":
        outputs.update(raw=candidate_output(), e2e=candidate_output())
    elif mode == "failed_asr":
        outputs.pop("raw")
    elif mode == "legacy_single_head":
        # A controlled older ASR snapshot; the current worker requires both heads.
        monkeypatch.setattr(gigaam, "_outputs", lambda value, _: {"e2e": value["e2e"]})
    elif mode == "invalid_order":
        outputs["raw"]["segments"].reverse()
    elif mode == "too_many_words":
        outputs["raw"]["segments"][0]["words"] *= gigaam_candidates.MAX_RECORDS // 4
    elif mode == "expired_rule":
        monkeypatch.setattr(
            gigaam_candidates, "time", SimpleNamespace(monotonic=lambda: float("inf"))
        )
    else:

        def stop(*args, **kwargs):
            raise app.WorkerStopped

        def execute(request, config, run, backend, identity, cancel, deadline):
            with pytest.raises(app.WorkerStopped):
                app._run_stages(request, config, run, backend, identity, deadline)
            code = app.DEADLINE_EXCEEDED if mode == "hard_deadline" else app.CANCELLED
            return app._Interruption(code, "worker stopped")

        monkeypatch.setattr(gigaam_candidates, "detect", stop)
        monkeypatch.setattr(app, "_execute", execute)
    analysis = app.analyze(request, gigaam_config)
    saved = json.loads((analysis.run.path / "result.json").read_bytes())
    assert saved["transcript"]["gigaam_candidates"] == {
        "status": status,
        "reason": reason,
        "items": [],
    }
    asr_completed = reason != "asr_not_completed"
    assert (saved["stages"]["asr"]["status"] == "completed") is asr_completed
    assert (saved["transcript"]["raw"] is not None) is asr_completed
    assert saved["status"] == (
        "partial" if reason in ("asr_not_completed", "deadline") else "complete"
    )
    if reason == "deadline":
        assert saved["assessment_status"]["content"]["status"] == "assessed"
        assert saved["transcript"]["raw"] == {"artifact_ref": "transcript-raw"}
        [artifact] = [a for a in saved["artifacts"] if a["id"] == "transcript-raw"]
        raw_bytes = (analysis.run.path / artifact["path"]).read_bytes()
        assert artifact["sha256"] == hashlib.sha256(raw_bytes).hexdigest()
        assert set(json.loads(raw_bytes)["outputs"]) == {"raw", "e2e"}
        findings.validate(saved, run=analysis.run)
        with pytest.raises(
            schema.ResultValidationError,
            match="status 'complete' excludes a GigaAM candidate deadline",
        ):
            schema.validate({**saved, "status": "complete"})
    elif mode == "cancelled":
        assert all(a["id"] != "transcript-raw" for a in saved["artifacts"])
    if mode in ("empty", "legacy_single_head"):
        stored = json.loads((analysis.run.path / "asr/raw.json").read_bytes())["outputs"]
        if mode == "empty":
            assert stored == {"raw": candidate_output(), "e2e": candidate_output()}
        else:
            assert set(stored) == {"e2e"}
    markdown = (analysis.run.path / "report.md").read_text(encoding="utf-8")
    if reason is None:
        assert "Совпадений по правилу нет." in markdown
    else:
        assert "Кандидаты недоступны" in markdown and f"`{reason}`" in markdown
    if mode in ("hard_deadline", "cancelled"):
        assert (analysis.run.path / "asr/raw.json").is_file()
        record = json.loads((analysis.run.path / "work/stage-asr.json").read_bytes())
        assert record[app.CHECKPOINT]
        interruption_code = app.DEADLINE_EXCEEDED if mode == "hard_deadline" else app.CANCELLED
        assert [(err["stage"], err["code"]) for err in saved["errors"]] == [
            ("asr", interruption_code)
        ]
    elif asr_completed:
        assert not saved["errors"]


def test_gigaam_candidates_are_absent_when_content_is_not_requested(gigaam_config, candidate_run):
    request, _ = candidate_run
    run = app.analyze(dataclasses.replace(request, layers=("sound",)), gigaam_config).run
    saved = json.loads((run.path / "result.json").read_bytes())
    assert saved["stages"]["asr"]["requested"] is False
    assert "gigaam_candidates" not in saved["transcript"]
    assert "Кандидаты GigaAM для прослушивания" not in (run.path / "report.md").read_text(
        encoding="utf-8"
    )
