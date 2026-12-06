"""Trained voices: which voice profile speaks with which checkpoint.

A trained voice is a voice profile plus a checkpoint from a training run. The
profile keeps its reference clip, so it still works on any engine; on the
engine the checkpoint was trained for, that engine also loads the checkpoint.

The link is found from the reference clip an engine is handed (profile audio is
stored as ``<profile id>...`` in the voices folder), so every way of speaking
with a profile gets the trained voice: the Clone page, stories, dubbing, the
OpenAI-compatible route and MCP.
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Optional

from services.voice_training import store

#: What the engine is given besides the checkpoint.
#:   reference   the profile's reference clip (the default)
#:   transcript  the clip and its transcript, as untrained cloning does
#:   none        nothing: the checkpoint alone carries the voice
CONDITIONING = ("reference", "transcript", "none")

_lock = threading.Lock()
_cache: dict = {"mtime": None, "data": {}}


def _path() -> Path:
    return store.root() / "voices.json"


def all_voices() -> dict[str, dict]:
    path = _path()
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        return {}
    with _lock:
        if _cache["mtime"] != mtime:
            _cache["data"] = store.read_json(path, {}) or {}
            _cache["mtime"] = mtime
        return dict(_cache["data"])


def _write(data: dict) -> None:
    store.write_json(_path(), data)
    with _lock:
        _cache["mtime"] = None


def for_profile(profile_id: Optional[str]) -> Optional[dict]:
    return all_voices().get(profile_id) if profile_id else None


def engine_for_profile(profile_id: Optional[str]) -> Optional[str]:
    """The engine a profile's trained voice needs, if it has one that still exists."""
    voice = for_profile(profile_id)
    if voice and os.path.isdir(voice.get("checkpoint_path", "")):
        return voice["engine_id"]
    return None


def attach(profile_id: str, run_id: str, checkpoint: str, conditioning: str = "reference") -> dict:
    from core.db import db_conn
    from services.voice_training import runs
    from services.voice_training.trainers import get_trainer

    if conditioning not in CONDITIONING:
        raise ValueError(f"conditioning must be one of {', '.join(CONDITIONING)}")
    with db_conn() as conn:
        row = conn.execute("SELECT id, name FROM voice_profiles WHERE id=?", (profile_id,)).fetchone()
    if row is None:
        raise KeyError("No such voice profile.")
    run = runs.load(run_id)
    path = runs.checkpoint_path(run_id, checkpoint)
    trainer = get_trainer(run["trainer_id"])
    voice = {
        "profile_id": profile_id,
        "engine_id": trainer.engine_id,
        "trainer_id": trainer.id,
        "run_id": run_id,
        "run_name": run["name"],
        "checkpoint": checkpoint,
        "checkpoint_path": str(path),
        "engine_args": trainer.adapter(path),
        "conditioning": conditioning,
        "attached_at": store.now(),
    }
    data = all_voices()
    data[profile_id] = voice
    _write(data)
    return voice


def detach(profile_id: str) -> bool:
    data = all_voices()
    if profile_id not in data:
        return False
    del data[profile_id]
    _write(data)
    return True


def forget_run(run_id: str) -> None:
    data = all_voices()
    kept = {k: v for k, v in data.items() if v.get("run_id") != run_id}
    if len(kept) != len(data):
        _write(kept)


def engine_kwargs(engine_id: str, ref_audio) -> dict:
    """Extra generate() arguments when *ref_audio* is a trained profile's clip.

    Called on every render of an engine that supports trained voices, so it
    stays cheap: one stat() when nothing is attached.
    """
    if not ref_audio or not isinstance(ref_audio, (str, os.PathLike)):
        return {}
    voices = all_voices()
    if not voices:
        return {}
    from core.config import VOICES_DIR

    path = Path(os.fspath(ref_audio))
    try:
        if path.parent.resolve() != Path(VOICES_DIR).resolve():
            return {}
    except OSError:
        return {}
    for profile_id, voice in voices.items():
        if voice.get("engine_id") != engine_id or not path.name.startswith(profile_id):
            continue
        rest = path.name[len(profile_id):]
        if rest[:1] not in (".", "_"):
            continue
        if not os.path.isdir(voice.get("checkpoint_path", "")):
            return {}
        out = dict(voice.get("engine_args") or {})
        mode = voice.get("conditioning", "reference")
        if mode in ("reference", "none"):
            out["ref_text"] = None
        if mode == "none":
            out["ref_audio"] = None
        return out
    return {}
