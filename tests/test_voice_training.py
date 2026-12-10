"""Voice training: datasets, runs, trained voices and evaluations.

The heavy parts are replaced by small stand-ins: speech recognition returns the
expected text, the "trainer" is a script that prints the progress lines a real
one prints, and engines return a tone. What is tested is the feature's own
logic: cutting and checking clips, the life of a run, how a trained voice
reaches an engine, and how an evaluation is scored.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

SR = 16000


def _speech_like(seconds: float, pitch: float = 150.0, seed: int = 0) -> np.ndarray:
    """A tone chopped into syllables, so it has a noise floor and a pitch."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    phase = 2 * np.pi * np.cumsum(pitch + 15 * np.sin(2 * np.pi * 0.7 * t)) / SR
    tone = 0.3 * np.sin(phase) + 0.1 * np.sin(2 * phase)
    gate = ((t % 0.33) < 0.25).astype(np.float64)
    return (tone * gate + 1e-4 * rng.standard_normal(len(t))).astype(np.float32)


def _recording(n_lines: int, pitch: float, seed: int) -> tuple[np.ndarray, list[dict]]:
    """Lines of 5 s separated by 1.5 s of near silence, with their timings."""
    rng = np.random.default_rng(seed)
    parts, segments, at = [], [], 0.5
    parts.append(1e-4 * rng.standard_normal(int(0.5 * SR)).astype(np.float32))
    for i in range(n_lines):
        parts.append(_speech_like(5.0, pitch, seed + i))
        segments.append({"start": at, "end": at + 5.0, "text": _line(seed, i)})
        parts.append(1e-4 * rng.standard_normal(int(1.5 * SR)).astype(np.float32))
        at += 6.5
    return np.concatenate(parts), segments


def _line(seed: int, i: int) -> str:
    return f"recording {seed} line number {i} says the same forty letters"


class FakeStudio:
    """Hears every clip correctly, except the ones named in ``wrong``."""

    def __init__(self, wrong: set[str] = frozenset()):
        self.wrong, self.calls = wrong, 0

    async def transcribe(self, path, language, *, timestamps=False):
        self.calls += 1
        name = Path(path).name
        if name in self.wrong:
            return {"text": "nothing like what was written down at all", "segments": []}
        stem, _, index = Path(name).stem.rpartition("_")
        seed = {"a": 1, "b": 2, "c": 3, "d": 4}.get(stem, 0)
        return {"text": _line(seed, int(index)) if index.isdigit() else "", "segments": []}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setenv("OMNIVOICE_TRAINING_DIR", str(tmp_path / "training"))
    from services.voice_training import runtime, runs, voices

    runtime._tasks.clear()
    runtime._cancelled.clear()
    runtime._turn = None
    runs._log_cache.clear()
    voices._cache.update(mtime=None, data={})
    return tmp_path


def _make_dataset(lab: Path, *, lines: int = 8) -> str:
    import soundfile as sf

    from services.voice_training import datasets

    doc = datasets.create(name="Test speaker", language="en", speaker="Tester",
                          consent_basis="own_voice")
    for stem, seed in (("a", 1), ("b", 2), ("c", 3), ("d", 4)):
        y, segments = _recording(lines, 140.0 + 10 * seed, seed)
        wav = datasets.incoming_path(doc["id"], f"{stem}.wav")
        sf.write(wav, y, SR, subtype="PCM_16")
        datasets.register_file(doc["id"], f"{stem}.wav", wav)
        tr = datasets.incoming_path(doc["id"], f"{stem}.json")
        tr.write_text(json.dumps({"segments": [
            {"startSec": s["start"], "endSec": s["end"], "text": s["text"]} for s in segments]}))
        datasets.register_file(doc["id"], f"{stem}.json", tr)
    return doc["id"]


def _prepare(dataset_id: str, studio, options=None) -> dict:
    from services.voice_training import datasets, runtime

    async def go():
        datasets.start_prepare(dataset_id, options, studio)
        await runtime._tasks[datasets.job_key(dataset_id)]

    asyncio.run(go())
    return datasets.load(dataset_id)


# -- measurements ---------------------------------------------------------------

def test_pitch_and_pauses_are_measured():
    from services.voice_training import audio

    y = np.concatenate([_speech_like(3.0, 150.0), np.zeros(int(0.9 * SR), dtype=np.float32),
                        _speech_like(3.0, 150.0)])
    stats = audio.f0_stats(y, SR)
    assert 140 < stats["f0_hz"] < 160
    assert audio.pauses(y, SR) == [pytest.approx(0.9, abs=0.1)]
    assert len(audio.trim_silence(np.concatenate([np.zeros(SR, dtype=np.float32), y]), SR)) < len(y) + SR // 2


def test_text_match_ignores_punctuation_and_niqqud():
    from services.voice_training import scoring

    assert scoring.text_match("שָׁלוֹם, עולם!", "שלום עולם") == 1.0
    assert scoring.text_match("hello world", "goodbye moon") < 0.5


def test_transcripts_are_read_from_json_and_srt(tmp_path):
    from services.voice_training import datasets

    srt = tmp_path / "x.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:03,500\nfirst line\n\n2\n00:00:04,000 --> 00:00:06,000\n<i>second</i>\n")
    assert datasets.parse_transcript(srt) == [
        {"start": 1.0, "end": 3.5, "text": "first line"}, {"start": 4.0, "end": 6.0, "text": "second"}]
    bad = tmp_path / "y.json"
    bad.write_text('{"segments": [{"text": "no times"}]}')
    with pytest.raises(ValueError):
        datasets.parse_transcript(bad)


# -- datasets -------------------------------------------------------------------

def test_prepare_cuts_checks_and_holds_out(lab):
    from services.voice_training import datasets

    dataset_id = _make_dataset(lab)
    doc = _prepare(dataset_id, FakeStudio(wrong={"b_0002.wav"}))
    stats = doc["stats"]
    assert doc["state"]["status"] == "done"
    assert stats["clips"] == 32 - 1  # one line of the held-out recording became the reference
    assert stats["holdout_files"] == ["a"]
    assert stats["dropped"] == {"text_mismatch": 1}
    assert stats["holdout_clips"] == 7 and stats["train_clips"] + stats["val_clips"] == 23
    rows = datasets.clips(dataset_id)
    assert {r["file"] for r in rows if r["role"] == "holdout"} == {"a"}
    assert all(r["file"] != "a" for r in rows if r["role"] in ("train", "val"))
    assert next(r for r in rows if r["clip"] == "b_0002.wav")["role"] == "dropped"
    ref = datasets.reference(dataset_id)
    assert ref["file"] == "a" and os.path.isfile(ref["path"]) and ref["text"]
    # The reference stretch is never also a scoring clip.
    assert not any(r["file"] == "a" and r["start"] < ref["end"] and r["end"] > ref["start"] for r in rows)


def test_prepare_again_reuses_checked_clips(lab):
    dataset_id = _make_dataset(lab, lines=4)
    first = FakeStudio()
    _prepare(dataset_id, first)
    again = FakeStudio()
    _prepare(dataset_id, again)
    assert first.calls > 0 and again.calls == 0


def test_reference_window_can_be_chosen(lab):
    dataset_id = _make_dataset(lab, lines=6)
    doc = _prepare(dataset_id, FakeStudio(), {"reference": {"file": "c.wav", "start": 6.9, "end": 18.6},
                                              "verify_text": False})
    assert doc["reference"]["file"] == "c"
    assert doc["reference"]["text"] == f"{_line(3, 1)} {_line(3, 2)}"
    assert "c" in doc["stats"]["holdout_files"]
    assert not doc["stats"]["text_checked"]


def test_a_dataset_needs_a_consent_basis(lab):
    from services.voice_training import datasets

    with pytest.raises(ValueError):
        datasets.create(name="x", language="en", speaker="", consent_basis="")


# -- runs -----------------------------------------------------------------------

_FAKE_TRAINER = textwrap.dedent("""
    import json, os, signal, sys, time
    out, total, delay = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    state = os.path.join(out, "latest.json")
    start = json.load(open(state))["step"] if os.path.exists(state) else 0
    def save(step):
        d = os.path.join(out, f"step_{step:07d}")
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "weights.bin"), "w").write("w")
        json.dump({"step": step}, open(state, "w"))
    cur = {"step": start}
    def on_term(*_):
        save(cur["step"]); sys.exit(0)
    signal.signal(signal.SIGTERM, on_term)
    print("[setup] Loading", flush=True)
    for step in range(start, total):
        cur["step"] = step
        print(f"[train] step {step}: loss/diff: {1.0 - step / (2 * total):.4f}, lr: 0.0001", flush=True)
        if step % 5 == 0:
            print(f"[val] step {step}: loss/total: {0.9 - step / (4 * total):.4f}", flush=True)
            if step:
                save(step)
        time.sleep(delay)
    save(total)
""")


def _fake_trainer(lab: Path, *, total: int = 10, delay: float = 0.0):
    from services.voice_training import trainers
    from services.voice_training.trainers.base import Launch, Trainer
    from services.voice_training.trainers.voxcpm2 import VoxCPM2LoRA

    script = lab / "fake_trainer.py"
    script.write_text(_FAKE_TRAINER)

    class Fake(Trainer):
        id = "fake"
        engine_id = "voxcpm2"
        display_name = "Fake"
        params = VoxCPM2LoRA.params

        def ready(self):
            return True, "Ready."

        def plan(self, n_clips, params):
            return {"steps_per_epoch": 5, "total_steps": total, "estimated_seconds": 1, "checkpoints": 2}

        def launch(self, run_dir, train, val, params):
            (run_dir / "checkpoints").mkdir(exist_ok=True)
            return Launch(argv=[sys.executable, "-u", str(script), str(run_dir / "checkpoints"),
                                str(total), str(delay)], cwd=str(run_dir), total_steps=total)

        read_progress = VoxCPM2LoRA.read_progress

        def checkpoints(self, run_dir):
            found = []
            for child in sorted((run_dir / "checkpoints").glob("step_*")):
                found.append({"name": child.name, "step": int(child.name[5:]), "path": str(child)})
            return found

    trainers.register(Fake())
    return "fake"


async def _until(predicate, timeout: float = 20.0):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return
        await asyncio.sleep(0.1)
    raise AssertionError("timed out")


def test_a_run_trains_reports_progress_and_finishes(lab, monkeypatch):
    from services.voice_training import runs

    monkeypatch.setattr("services.model_lifecycle.unload_all", _async_noop, raising=False)
    dataset_id = _make_dataset(lab)
    _prepare(dataset_id, FakeStudio())
    trainer_id = _fake_trainer(lab)
    run = runs.create(dataset_id=dataset_id, trainer_id=trainer_id, name="", params={"epochs": 99})
    assert run["params"]["epochs"] == 10  # clamped to the trainer's range

    async def go():
        await runs.start(run["id"], free_memory=False)
        await _until(lambda: runs.load(run["id"])["state"]["status"] == "done")

    asyncio.run(go())
    doc = runs.load(run["id"], detail=True)
    assert doc["progress"]["step"] == 9 and doc["progress"]["total_steps"] == 10
    assert [c["step"] for c in doc["checkpoints"]] == [5, 10]
    assert doc["checkpoints"][0]["val_loss"] is not None and doc["checkpoints"][0]["epoch"] == 1.0
    assert len(doc["losses"]) == 10 and doc["val_losses"][0][0] == 0
    assert "[train] step 9" in doc["log_tail"]
    assert runs.active() is None


def test_a_stopped_run_keeps_its_checkpoint_and_continues(lab):
    from services.voice_training import runs

    dataset_id = _make_dataset(lab)
    _prepare(dataset_id, FakeStudio())
    trainer_id = _fake_trainer(lab, total=40, delay=0.1)
    run = runs.create(dataset_id=dataset_id, trainer_id=trainer_id, name="stop me", params=None)

    async def go():
        await runs.start(run["id"], free_memory=False)
        await _until(lambda: runs.load(run["id"])["progress"]["step"] >= 3)
        with pytest.raises(RuntimeError):  # one run at a time
            other = runs.create(dataset_id=dataset_id, trainer_id=trainer_id, name="second", params=None)
            await runs.start(other["id"], free_memory=False)
        runs.stop(run["id"])
        await _until(lambda: runs.load(run["id"])["state"]["status"] == "stopped")
        stopped_at = runs.load(run["id"])["checkpoints"][-1]["step"]
        assert 3 <= stopped_at < 40
        await runs.start(run["id"], free_memory=False)
        await _until(lambda: runs.load(run["id"])["state"]["status"] == "done", timeout=30)
        return stopped_at

    stopped_at = asyncio.run(go())
    log = (runs.base(run["id"]) / "train.log").read_text()
    assert f"[train] step {stopped_at}:" in log and log.count("[train] step 0:") == 1


def test_a_continued_run_shows_a_plain_stage_and_times_only_its_own_steps(lab):
    from services.voice_training import runs, store

    dataset_id = _make_dataset(lab)
    _prepare(dataset_id, FakeStudio())
    trainer_id = _fake_trainer(lab, total=100)
    run = runs.create(dataset_id=dataset_id, trainer_id=trainer_id, name="", params=None)
    doc = store.read_json(runs._doc_path(run["id"]))
    doc["state"].update(status="running", pid=os.getpid(), resumed_at=store.now() - 60)
    store.write_json(runs._doc_path(run["id"]), doc)
    first_process = "".join(f"[train] step {s}: loss/diff: 0.9, lr: 0.0001\n" for s in range(0, 26, 5))
    log = runs.base(run["id"]) / "train.log"
    # Written by an older studio before the first start, then by this one on continuing.
    log.write_text(f"\n[setup] Run started 1796584089.92\n[setup] Loading\n{first_process}"
                   "\n[run] Started 2026-12-10 18:09:07\n")

    state = runs.load(run["id"])["progress"]
    assert state["stage"] == "Starting" and state["eta_seconds"] is None

    with open(log, "a") as fh:
        fh.write("[setup] Loading\n[train] step 30: loss/diff: 0.9, lr: 0.0001\n")
    assert runs.load(run["id"])["progress"]["eta_seconds"] is None  # one step is no pace yet

    with open(log, "a") as fh:
        fh.write("[train] step 40: loss/diff: 0.9, lr: 0.0001\n")
    eta = runs.load(run["id"])["progress"]["eta_seconds"]
    assert 330 <= eta <= 390  # 10 steps in a minute, 60 to go: about 6 minutes


def test_a_run_needs_a_prepared_dataset(lab):
    from services.voice_training import datasets, runs

    doc = datasets.create(name="empty", language="en", speaker="", consent_basis="own_voice")
    with pytest.raises(ValueError):
        runs.create(dataset_id=doc["id"], trainer_id=_fake_trainer(lab), name="", params=None)


async def _async_noop(*_a, **_k):
    return {}


# -- the VoxCPM2 trainer ----------------------------------------------------------

def test_voxcpm2_trainer_writes_the_upstream_config(lab):
    from services.voice_training.trainers import get_trainer

    trainer = get_trainer("voxcpm2-lora")
    params = trainer.clean_params({"epochs": 2})
    rows = [{"audio": f"/clips/{f}_{i}.wav", "text": "t", "duration": 8.0, "file": f}
            for f in "bcd" for i in range(40)]
    run_dir = lab / "run"
    run_dir.mkdir()
    launch = trainer.launch(run_dir, rows, rows[:5], params)
    config = json.loads((run_dir / "config.yaml").read_text())
    assert launch.total_steps == config["num_iters"] == 60  # 120 clips / (2 x 2) x 2 epochs
    assert config["save_interval"] == config["valid_interval"] == 30
    assert config["lora"]["r"] == 32 and config["pretrained_path"] == "hf:openbmb/VoxCPM2"
    written = [json.loads(line) for line in (run_dir / "train.jsonl").read_text().splitlines()]
    with_ref = [r for r in written if "ref_audio" in r]
    assert 0.25 < len(with_ref) / len(written) < 0.55
    # A reference always comes from another recording of the speaker.
    assert all(Path(r["ref_audio"]).name[0] != Path(r["audio"]).name[0] for r in with_ref)
    assert trainer.read_progress("[train] step 15: loss/diff: 0.936864, loss/stop: 0.03") == {"step": 15, "loss": 0.936864}
    assert trainer.read_progress("[val] step 125: loss/total: 0.953, loss/diff: 0.9") == {"step": 125, "val_loss": 0.953}


def test_voxcpm2_checkpoints_skip_the_untrained_and_the_duplicate(lab):
    from services.voice_training.trainers import get_trainer

    run_dir = lab / "run"
    for step in (0, 125, 250, 374, 375):
        d = run_dir / "checkpoints" / f"step_{step:07d}"
        d.mkdir(parents=True)
        (d / "lora_weights.safetensors").write_text("x")
        (d / "lora_config.json").write_text("{}")
    (run_dir / "checkpoints" / "latest").mkdir()
    assert [c["step"] for c in get_trainer("voxcpm2-lora").checkpoints(run_dir)] == [125, 250, 375]


# -- trained voices ---------------------------------------------------------------

def test_a_trained_voice_reaches_the_engine_by_its_reference_clip(lab):
    from core.config import VOICES_DIR
    from services.tts_backend import TTSBackend
    from services.voice_training import voices

    ckpt = lab / "ckpt"
    ckpt.mkdir()
    voices._write({"abc12345": {
        "profile_id": "abc12345", "engine_id": "probe", "checkpoint_path": str(ckpt),
        "engine_args": {"adapter_path": str(ckpt)}, "conditioning": "reference",
    }})
    seen = {}

    class Probe(TTSBackend):
        id = "probe"
        supports_trained_voices = True
        sample_rate = 16000
        supported_languages = ["en"]

        @classmethod
        def is_available(cls):
            return True, "ok"

        def generate(self, text, **kw):
            seen.update(kw)
            return np.zeros(10, dtype=np.float32)

    probe = Probe()
    probe.generate("hi", ref_audio=os.path.join(VOICES_DIR, "abc12345.wav"), ref_text="transcript")
    assert seen["adapter_path"] == str(ckpt) and seen["ref_text"] is None
    seen.clear()
    probe.generate("hi", ref_audio=os.path.join(VOICES_DIR, "abc12345_locked.wav"), ref_text="t")
    assert seen["adapter_path"] == str(ckpt)
    seen.clear()
    probe.generate("hi", ref_audio=os.path.join(VOICES_DIR, "abc123456.wav"), ref_text="t")  # another profile
    assert "adapter_path" not in seen and seen["ref_text"] == "t"
    seen.clear()
    probe.generate("hi", ref_audio=os.path.join(VOICES_DIR, "abc12345.wav"), adapter_path=None)
    assert seen["adapter_path"] is None  # an explicit "no checkpoint" is respected
    assert voices.engine_for_profile("abc12345") == "probe"
    ckpt.rmdir()
    assert voices.engine_for_profile("abc12345") is None
    seen.clear()
    probe.generate("hi", ref_audio=os.path.join(VOICES_DIR, "abc12345.wav"), ref_text="t")
    assert "adapter_path" not in seen  # the checkpoint is gone: plain cloning


def test_voxcpm2_sidecar_switches_trained_voices_without_reloading(lab, monkeypatch):
    import importlib.util
    import io
    import types

    path = Path(__file__).resolve().parents[1] / "backend/engines/voxcpm2_subprocess/main.py"
    spec = importlib.util.spec_from_file_location("voxcpm2_sidecar_under_test", path)
    sidecar = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sidecar)
    events = []

    class FakeModel:
        def set_lora_enabled(self, on):
            events.append(("enabled", on))

        def load_lora(self, p):
            events.append(("swap", Path(p).name))

    class FakeVoxCPM:
        @staticmethod
        def from_pretrained(checkpoint, **kw):
            events.append(("load", Path(kw["lora_weights_path"]).name if kw.get("lora_weights_path") else None))
            return FakeModel()

    monkeypatch.setitem(sys.modules, "voxcpm", types.SimpleNamespace(VoxCPM=FakeVoxCPM))
    monkeypatch.setattr(sidecar, "_load_device", lambda: None)

    def ckpt(name, r):
        d = lab / name
        d.mkdir()
        (d / "lora_config.json").write_text(json.dumps({"lora_config": {"r": r}}))
        return str(d)

    a, b, c = ckpt("a", 32), ckpt("b", 32), ckpt("c", 8)
    out = io.BytesIO()
    for want in (None, a, a, b, None, b, c):
        sidecar._load_model(out, want)
    assert events == [
        ("load", None),                      # plain model
        ("load", "a"),                       # first trained voice: rebuilt with LoRA layers
        ("swap", "b"),                       # same layout: weights swapped
        ("enabled", False),                  # back to the plain voice
        ("enabled", True),                   # b is still loaded
        ("load", "c"),                       # another layout: rebuilt
    ]
    with pytest.raises(ValueError):
        sidecar._load_model(out, str(lab / "missing"))


# -- evaluations ------------------------------------------------------------------

def test_an_evaluation_scores_each_candidate_against_the_speaker(lab, monkeypatch):
    from services.voice_training import evaluation, runtime, scoring

    dataset_id = _make_dataset(lab)
    _prepare(dataset_id, FakeStudio())
    rendered = []

    async def fake_render(cand, text, *, language, reference, settings, **_):
        rendered.append((cand["id"], cand["conditioning"], bool(reference["path"])))
        if cand["engine_id"] == "omnivoice" and len(rendered) % 2:
            raise RuntimeError("engine fell over")
        pitch = 150.0 if cand["engine_id"] == "voxcpm2" else 220.0
        return _speech_like(4.0, pitch), SR, 2.0

    class Studio:
        async def transcribe(self, path, language, *, timestamps=False):
            return {"text": "recording 1 line number 0 says the same forty letters"}

    monkeypatch.setattr(evaluation, "_render", fake_render)
    monkeypatch.setattr(scoring.SpeakerScorer, "available", staticmethod(lambda: (False, "no scorer")))
    doc = evaluation.create(
        dataset_id=dataset_id, name="", line_count=3,
        candidates=[{"engine_id": "voxcpm2"}, {"engine_id": "voxcpm2", "conditioning": "transcript"},
                    {"engine_id": "omnivoice"}],
    )
    assert len(doc["lines"]) == 3 and all(line["real_clip"] for line in doc["lines"])
    assert [c["id"] for c in doc["candidates"]] == ["c01", "c02", "c03"]

    async def go():
        evaluation.start(doc["id"], Studio())
        await runtime._tasks[evaluation.job_key(doc["id"])]

    asyncio.run(go())
    done = evaluation.load(doc["id"])
    assert done["state"]["status"] == "done"
    assert len(done["takes"]) == 9
    assert done["real"]["clips"] >= 3 and 140 < done["real"]["f0_hz"] < 170
    assert done["real"]["voice"] is None and done["real"]["voice_note"] == "no scorer"
    first, second, third = done["summary"]
    assert first["takes"] == 3 and 140 < first["f0_hz"] < 160 and first["speed"] == 0.5
    assert 0.9 < first["match"] <= 1.0 and first["long_pauses"] == 0
    assert third["failed"] >= 1 and third["takes"] + third["failed"] == 3
    assert os.path.isfile(evaluation.take_path(doc["id"], "c01_01.wav"))

    # Starting again renders only what failed.
    rendered.clear()
    asyncio.run(go())
    assert {r[0] for r in rendered} == {"c03"}


def test_an_evaluation_rejects_unknown_candidates(lab):
    from services.voice_training import evaluation

    dataset_id = _make_dataset(lab, lines=4)
    _prepare(dataset_id, FakeStudio())
    with pytest.raises(ValueError):
        evaluation.create(dataset_id=dataset_id, name="", candidates=[{"engine_id": "no-such-engine"}])
    with pytest.raises(ValueError):
        evaluation.create(dataset_id=dataset_id, name="", candidates=[])
    with pytest.raises(ValueError):  # "no reference" only makes sense with a checkpoint
        evaluation.create(dataset_id=dataset_id, name="",
                          candidates=[{"engine_id": "voxcpm2", "conditioning": "none"}])


# -- the API ----------------------------------------------------------------------

@pytest.fixture
def client(tmp_path, monkeypatch):
    import importlib

    from backend_module_state import purge, restore, snapshot

    before = snapshot()
    monkeypatch.setenv("OMNIVOICE_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("OMNIVOICE_TRAINING_DIR", raising=False)
    purge()
    try:
        importlib.import_module("core.db").init_db()
        _main = importlib.import_module("main")
        from fastapi.testclient import TestClient

        yield TestClient(_main.app, client=("127.0.0.1", 50000))
    finally:
        monkeypatch.undo()
        restore(before)


def test_api_dataset_roundtrip(client):
    import io

    import soundfile as sf

    over = client.get("/training/overview").json()
    assert over["datasets"] == [] and over["trainers"][0]["id"] == "voxcpm2-lora"
    assert client.post("/training/datasets", json={"name": "x", "consent_basis": "nobody asked"}).status_code == 400
    made = client.post("/training/datasets", json={
        "name": "Speaker", "language": "he", "speaker": "S", "consent_basis": "speaker_permission"}).json()
    y, segments = _recording(3, 150.0, 1)
    buf = io.BytesIO()
    sf.write(buf, y, SR, format="WAV", subtype="PCM_16")
    r = client.post(f"/training/datasets/{made['id']}/files", files=[
        ("files", ("talk.json", json.dumps(segments).encode(), "application/json")),
        ("files", ("talk.wav", buf.getvalue(), "audio/wav")),
        ("files", ("notes.pdf", b"%PDF", "application/pdf")),
    ])
    body = r.json()
    assert r.status_code == 200 and [f["stem"] for f in body["dataset"]["files"]] == ["talk"]
    assert body["dataset"]["files"][0]["transcript"] == "upload" and body["dataset"]["files"][0]["segments"] == 3
    assert [x["name"] for x in body["rejected"]] == ["notes.pdf"]
    assert client.get(f"/training/datasets/{made['id']}").json()["state"]["status"] == "new"
    assert client.get("/training/datasets/nope").status_code == 404
    assert client.get("/training/datasets/..%2F..%2Fetc").status_code in (400, 404)
    assert client.post("/training/runs", json={"dataset_id": made["id"], "trainer_id": "voxcpm2-lora"}).status_code == 400
    assert client.delete(f"/training/datasets/{made['id']}").status_code == 200
    assert client.get("/training/overview").json()["datasets"] == []


def test_api_starts_an_evaluation_from_a_request(client, monkeypatch):
    """The page's Start comparison button: one POST creates the comparison and runs it."""
    from services.voice_training import evaluation, runtime, scoring

    dataset_id = _make_dataset(None)
    _prepare(dataset_id, FakeStudio())

    async def fake_render(cand, text, **_):
        return _speech_like(4.0, 150.0), SR, 2.0

    monkeypatch.setattr(evaluation, "_render", fake_render)
    monkeypatch.setattr(scoring.SpeakerScorer, "available", staticmethod(lambda: (False, "no scorer")))
    monkeypatch.setattr(runtime, "Studio", lambda app: FakeStudio())

    async def go():
        import httpx

        transport = httpx.ASGITransport(app=client.app, client=("127.0.0.1", 50000))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as c:
            made = await c.post("/training/evaluations", json={
                "dataset_id": dataset_id, "candidates": [{"engine_id": "voxcpm2"}], "line_count": 2})
            assert made.status_code == 200, made.text
            eval_id = made.json()["id"]
            for _ in range(400):
                if not runtime.is_active(evaluation.job_key(eval_id)):
                    break
                await asyncio.sleep(0.05)
            first = (await c.get(f"/training/evaluations/{eval_id}")).json()
            again = await c.post(f"/training/evaluations/{eval_id}/start")
            assert again.status_code == 200, again.text
            for _ in range(400):
                if not runtime.is_active(evaluation.job_key(eval_id)):
                    break
                await asyncio.sleep(0.05)
            return first

    done = asyncio.run(go())
    assert done["state"]["status"] == "done" and len(done["takes"]) == 2
    assert done["summary"][0]["takes"] == 2


def test_api_asks_for_a_licence_before_a_comparison_starts(client, monkeypatch):
    """An unaccepted model licence answers 403 with the models, as generation does, and leaves nothing behind."""
    from services import tts_backend
    from services.model_acceptance import ModelLicenceNotAccepted
    from services.voice_training import evaluation, runtime

    dataset_id = _make_dataset(None)
    _prepare(dataset_id, FakeStudio())
    gated = {"repo_id": "someone/gated-voice", "license": "cc-by-nc-4.0", "category": "noncommercial",
             "fingerprint": "v2:abc"}

    def refuse(cls):
        if cls.id == "voxcpm2":
            raise ModelLicenceNotAccepted([gated])

    monkeypatch.setattr(tts_backend, "ensure_engine_licence", refuse)
    monkeypatch.setattr(runtime, "Studio", lambda app: FakeStudio())
    body = {"dataset_id": dataset_id, "line_count": 2,
            "candidates": [{"engine_id": "omnivoice"}, {"engine_id": "voxcpm2"}]}
    answer = client.post("/training/evaluations", json=body)
    assert answer.status_code == 403
    assert answer.json()["detail"]["code"] == "model_licence_required"
    assert answer.json()["detail"]["models"] == [gated]
    assert evaluation.list_all() == []
    # A job that fails on a licence reads as a sentence, not as a Python object.
    assert runtime._plain(ModelLicenceNotAccepted([gated])).startswith("Licence not accepted for someone/gated-voice")


def test_api_is_admin_only_from_another_machine(client, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("OMNIVOICE_SERVER_MODE", "1")
    monkeypatch.delenv("OMNIVOICE_API_KEY", raising=False)
    remote = TestClient(client.app, client=("172.17.0.1", 50000))
    assert remote.post("/training/datasets", json={"name": "x", "consent_basis": "own_voice"}).status_code == 403
    assert remote.post("/training/trainers/voxcpm2-lora/setup").status_code == 403
    assert remote.post("/training/runs", json={"dataset_id": "a", "trainer_id": "b"}).status_code == 403


def test_mcp_offers_the_training_tools():
    pytest.importorskip("mcp")
    from mcp_server import create_mcp_server

    names = {t.name for t in asyncio.run(create_mcp_server().list_tools())}
    assert {"list_voice_training", "create_training_dataset", "add_training_recording",
            "prepare_training_dataset", "start_voice_training", "get_training_status",
            "stop_voice_training", "evaluate_voices", "attach_trained_voice"} <= names


def test_mcp_training_tools_call_the_api(client):
    pytest.importorskip("mcp")
    from mcp_server import create_mcp_server

    server = create_mcp_server(client.app)

    async def call(name, args):
        result = await server.call_tool(name, args)
        content = result[0] if isinstance(result, tuple) else result
        return json.loads(content[0].text)

    async def go():
        made = await call("create_training_dataset", {
            "name": "Agent set", "language": "he", "consent_basis": "speaker_permission"})
        refused = await call("create_training_dataset", {"name": "x", "language": "he", "consent_basis": "?"})
        listed = await call("list_voice_training", {})
        status = await call("get_training_status", {"dataset_id": made["id"]})
        both = await call("get_training_status", {"dataset_id": made["id"], "run_id": "r"})
        missing = await call("get_training_status", {"run_id": "run_nope"})
        return made, refused, listed, status, both, missing

    made, refused, listed, status, both, missing = asyncio.run(go())
    assert made["id"].startswith("ds_") and "error" in refused
    assert [d["id"] for d in listed["datasets"]] == [made["id"]]
    assert status["state"]["status"] == "empty"
    assert "error" in both and "error" in missing


# -- add-on engines -----------------------------------------------------------

_TONE_SIDECAR = '''
import sys
sys.path.insert(0, {kit_dir!r})
import kit


def load(progress):
    progress(50)
    return {{"loads": 1}}


def synthesize(model, msg):
    import numpy as np
    seconds = 0.01 * len(msg["text"])
    t = np.arange(int(22050 * seconds)) / 22050
    hz = 330.0 if msg.get("ref_audio") else 220.0
    return (0.4 * np.sin(2 * np.pi * hz * t)).astype("float32"), 22050


sys.exit(kit.serve("tone", 16000, load, synthesize))
'''


def _stand_in_python(path: Path) -> None:
    """A venv "python" that is really this interpreter, with its packages."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    path.chmod(0o755)


pytestmark_posix = pytest.mark.skipif(sys.platform == "win32", reason="uses a shell stand-in for the venv python")


@pytest.fixture
def tone_engine(lab, monkeypatch):
    """A real add-on engine whose "model" is a sine wave, run by this interpreter."""
    from engines.extra import registry
    from engines.extra.base import ExtraBackend, Recipe
    from services.voice_training.environment import READY_MARKER

    class ToneRecipe(Recipe):
        id = "tone"
        display_name = "Tone"
        summary = "A sine wave."
        license = "MIT"
        download_gb = 0.1

        def setup_steps(self):
            return [self.mark_ready()]

    recipe = ToneRecipe()
    script = lab / "tone_main.py"
    kit_dir = str(Path(registry.__file__).resolve().parent / "sidecar")
    script.write_text(_TONE_SIDECAR.format(kit_dir=kit_dir), encoding="utf-8")

    class ToneBackend(ExtraBackend):
        id = "tone"
        display_name = "Tone"
        _DEFAULT_SAMPLE_RATE = 16000

        @classmethod
        def sidecar_script(cls):
            return script

    ToneBackend.recipe = recipe
    module = type(sys)("tone_engine_module")
    module.ToneBackend = ToneBackend
    monkeypatch.setitem(sys.modules, "tone_engine_module", module)
    monkeypatch.setitem(registry.LAZY, "tone", ("tone_engine_module", "ToneBackend"))
    from services import tts_backend

    monkeypatch.setitem(tts_backend._LAZY_REGISTRY, "tone", ("tone_engine_module", "ToneBackend"))
    yield recipe, ToneBackend, READY_MARKER
    dict.pop(tts_backend._REGISTRY, "tone", None)


@pytestmark_posix
def test_addon_engine_is_unavailable_until_set_up_then_speaks(tone_engine):
    from services import tts_backend

    recipe, backend_cls, marker = tone_engine
    assert tts_backend.get_backend_class("tone") is backend_cls
    ok, why = backend_cls.is_available()
    assert not ok and "Not set up" in why

    # What "Set up" leaves behind: a venv and the ready marker.
    _stand_in_python(recipe.python())
    assert not backend_cls.is_available()[0]  # a venv alone is not enough
    (recipe.home() / marker).write_text(json.dumps({"recipe": recipe.recipe}), encoding="utf-8")
    assert backend_cls.is_available() == (True, "ready")

    engine = backend_cls()
    try:
        wav = engine.generate("hello there", language="en", seed=3)
        assert wav.shape[0] == 1 and abs(wav.shape[1] - int(16000 * 0.11)) <= 2
        assert 0.3 < float(wav.abs().max()) <= 0.41
        again = engine.generate("hello there", language="en", seed=3)  # the model stays loaded
        assert again.shape == wav.shape
    finally:
        engine.shutdown()


@pytestmark_posix
def test_addon_engine_setup_runs_through_the_api(client, monkeypatch):
    from engines.extra import registry
    from engines.extra.base import ExtraBackend, Recipe

    class NoteRecipe(Recipe):
        id = "note"
        display_name = "Note"
        summary = "Writes a note."
        license = "MIT"
        non_commercial = True

        def setup_steps(self):
            from services.voice_training.environment import SetupStep

            return [
                SetupStep("Write a note", argv=(sys.executable, "-c", "open('note.txt', 'w').write('hi')")),
                SetupStep("Make the environment", action=lambda home: _stand_in_python(home / ".venv/bin/python")),
                self.mark_ready(),
            ]

    class NoteBackend(ExtraBackend):
        id = "note"
        display_name = "Note"
        recipe = NoteRecipe()

    module = type(sys)("note_engine_module")
    module.NoteBackend = NoteBackend
    monkeypatch.setitem(sys.modules, "note_engine_module", module)
    monkeypatch.setitem(registry.LAZY, "note", ("note_engine_module", "NoteBackend"))

    listed = {e["id"]: e for e in client.get("/training/overview").json()["engines"]}
    assert listed["note"]["ready"] is False and listed["note"]["non_commercial"] is True
    assert client.post("/training/engines/nope/setup").status_code == 404

    async def go():
        import httpx

        from services.voice_training import runtime
        from services.voice_training.environment import setup_key

        transport = httpx.ASGITransport(app=client.app, client=("127.0.0.1", 50000))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as c:
            started = (await c.post("/training/engines/note/setup")).json()
            for _ in range(200):
                if not runtime.is_active(setup_key("note")):
                    break
                await asyncio.sleep(0.05)
            return started, (await c.get("/training/overview")).json()

    started, over = asyncio.run(go())
    assert started["setup"]["status"] in ("queued", "running", "done")
    done = {e["id"]: e for e in over["engines"]}["note"]
    assert done["ready"] is True and done["setup"]["status"] == "done"
    assert (Path(done["home"]) / "note.txt").read_text() == "hi"
    assert NoteBackend.is_available() == (True, "ready")


def test_addon_engines_are_registered_with_their_recipes():
    from engines.extra.base import all_recipes
    from services import tts_backend

    recipes = {recipe.id: recipe for recipe in all_recipes()}
    assert {"chatterbox", "f5-hebrew"} <= set(recipes)
    for engine_id, recipe in recipes.items():
        cls = tts_backend.get_backend_class(engine_id)
        assert cls.id == engine_id and cls.recipe is recipe
        assert cls.sidecar_script().is_file()
        ok, why = cls.is_available()
        assert not ok and "Set it up" in why
        steps = recipe.setup_steps()
        assert steps[0].argv[:2] == ("{uv}", "venv") and steps[-1].action is not None
        # Every package and model is pinned or named exactly; nothing floats.
        install = next(step for step in steps if "pip" in step.argv)
        assert any("==" in part or "@" in part for part in install.argv)
        assert recipe.env_var == f"OMNIVOICE_ENGINE_{engine_id.upper().replace('-', '_')}_DIR"
    f5 = tts_backend.get_backend_class("f5-hebrew")
    assert f5.requires_ref_text and f5.max_ref_seconds == 11.0 and f5().supported_languages == ["he"]
    assert recipes["f5-hebrew"].non_commercial and not recipes["chatterbox"].non_commercial


def test_engine_scripts_cannot_shadow_the_packages_they_import():
    """Python puts a script's folder first on its import path. An engine script next to
    ``chatterbox.py`` would import that file instead of the installed ``chatterbox`` package."""
    from engines.extra import registry
    from services import tts_backend

    scripts = Path(registry.__file__).resolve().parent / "sidecar"
    beside = {p.stem for p in scripts.glob("*.py")}
    for engine_id, (module, _cls) in registry.LAZY.items():
        backend = tts_backend.get_backend_class(engine_id)
        assert backend.sidecar_script().parent == scripts and backend.sidecar_script().is_file()
        assert module.rsplit(".", 1)[-1] not in beside
    assert beside == {"__init__", "kit", "hebrew", "fetch", "chatterbox_main", "f5_hebrew_main"}


def test_hebrew_helpers_split_and_join():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend" / "engines" / "extra" / "sidecar"))
    try:
        import hebrew
    finally:
        sys.path.pop(0)

    assert hebrew.is_hebrew("שלום world") and not hebrew.is_hebrew("hello")
    assert hebrew.PHONIKUD_MARKS.sub("", "שָׁ֫לוֹ|ם") == "שָׁלוֹם"
    pieces = hebrew.sentences("One. Two is here! " + "word " * 40 + "end, and more. Last?", 60)
    assert all(len(piece) <= 60 for piece in pieces) and pieces[0] == "One. Two is here!"
    assert " ".join(pieces).replace(",", "").split() == (
        "One. Two is here! " + "word " * 40 + "end and more. Last?").split()
    joined = hebrew.join([np.ones(100, dtype=np.float32), np.ones(50, dtype=np.float32)], 1000, gap_s=0.1)
    assert joined.shape == (250,) and float(joined[100:200].max()) == 0.0


def test_short_reference_is_cut_at_a_sentence_end(lab):
    from services.voice_training import audio, datasets

    dataset_id = _make_dataset(lab, lines=6)
    doc = _prepare(dataset_id, FakeStudio(), {"reference": {"file": "c.wav", "start": 6.9, "end": 18.6},
                                              "verify_text": False})
    ref = datasets.reference(dataset_id)
    assert len(ref["parts"]) == 2 and ref["parts"][-1]["end"] <= ref["seconds"] + 0.01
    assert datasets.reference(dataset_id, max_seconds=999) == ref

    limit = ref["parts"][0]["end"] + 0.5
    short = datasets.reference(dataset_id, max_seconds=limit)
    assert short["audio"] != "reference.wav" and Path(short["path"]).is_file()
    assert short["text"] == ref["parts"][0]["text"]
    assert ref["text"].startswith(short["text"]) and short["seconds"] <= limit
    y, sr = audio.read_mono(short["path"])
    assert abs(len(y) / sr - short["seconds"]) < 0.02
    # Shorter than the first sentence: the first sentence is still returned whole.
    tiny = datasets.reference(dataset_id, max_seconds=0.5)
    assert tiny["text"] == ref["parts"][0]["text"]
    assert doc["reference"]["parts"] == ref["parts"]
