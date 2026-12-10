"""Training runs: one trainer, one prepared dataset, one folder of checkpoints.

A run is a separate process in the trainer's own Python, started in its own
session so it keeps going if the backend restarts. Everything the backend knows
about it comes from files in the run's folder: ``run.json`` (what was asked,
the process id), ``train.log`` (the trainer's output, which carries progress)
and ``checkpoints/``.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from services.voice_training import datasets, environment, runtime, store
from services.voice_training.trainers import all_trainers, get_trainer

LIVE = ("starting", "running", "stopping")
_KILL_AFTER_S = 90.0
_procs: dict[str, subprocess.Popen] = {}
_watchers: dict[str, asyncio.Task] = {}
_stop_asked: dict[str, float] = {}
_log_cache: dict[str, dict] = {}
# Written to train.log each time a run's process starts. Older logs carry the
# second form, followed by a raw timestamp.
_START_MARK = "[run] Started"
_START_MARKS = (_START_MARK, "[setup] Run started")


def base(run_id: str) -> Path:
    return store.section("runs") / store.safe_id(run_id)


def _doc_path(run_id: str) -> Path:
    return base(run_id) / "run.json"


def _alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    proc = next((p for p in _procs.values() if p.pid == pid), None)
    return proc.poll() is None if proc is not None else True


def load(run_id: str, *, detail: bool = False) -> dict:
    doc = store.read_json(_doc_path(run_id))
    if not doc:
        raise KeyError(run_id)
    state = doc.setdefault("state", {})
    trainer = _trainer(doc)
    if state.get("status") in LIVE and not _alive(state.get("pid")):
        proc = _procs.get(run_id)
        _finish(doc, proc.poll() if proc is not None else None)
    progress = _read_log(run_id, trainer)
    doc["progress"] = {k: progress[k] for k in ("step", "stage", "last_loss", "last_val_loss")}
    doc["progress"]["total_steps"] = (doc.get("plan") or {}).get("total_steps") or 0
    doc["progress"]["eta_seconds"] = _eta(doc, progress)
    doc["checkpoints"] = _checkpoints(doc, trainer, progress)
    if detail:
        doc["losses"] = _thin(progress["losses"], 300)
        doc["val_losses"] = progress["val_losses"]
        doc["log_tail"] = store.tail(base(run_id) / "train.log")
    return doc


def list_all() -> list[dict]:
    out = []
    for child in store.section("runs").iterdir():
        if (child / "run.json").is_file():
            try:
                out.append(load(child.name))
            except (KeyError, ValueError):
                continue
    out.sort(key=lambda d: d.get("created_at", 0), reverse=True)
    return out


def active() -> Optional[dict]:
    """The run that is using the machine right now, if any."""
    return next((r for r in list_all() if r["state"].get("status") in LIVE), None)


def _trainer(doc: dict):
    try:
        return get_trainer(doc.get("trainer_id", ""))
    except ValueError:
        return None


def create(*, dataset_id: str, trainer_id: str, name: str, params: Optional[dict]) -> dict:
    trainer = get_trainer(trainer_id)
    dataset = datasets.load(dataset_id)
    stats = dataset.get("stats")
    if not stats or dataset["state"].get("status") != "done":
        raise ValueError("Prepare the dataset first.")
    if stats["train_clips"] < 20:
        raise ValueError(
            f"Only {stats['train_clips']} usable clips. Training needs at least 20; "
            "add recordings or loosen the checks."
        )
    clean = trainer.clean_params(params)
    run_id = store.new_id("run")
    doc = {
        "id": run_id,
        "name": (name or "").strip()[:120] or f"{dataset['name']} · {trainer.display_name}",
        "dataset_id": dataset_id,
        "dataset_name": dataset["name"],
        "language": dataset.get("language"),
        "trainer_id": trainer.id,
        "engine_id": trainer.engine_id,
        "params": clean,
        "plan": trainer.plan(stats["train_clips"], clean),
        "train_clips": stats["train_clips"],
        "train_minutes": stats["train_minutes"],
        "created_at": store.now(),
        "state": {"status": "ready"},
    }
    base(run_id).mkdir(parents=True, exist_ok=True)
    store.write_json(_doc_path(run_id), doc)
    return doc


async def start(run_id: str, *, free_memory: bool = True) -> dict:
    """Start (or continue) a run. Refuses while other heavy work is going on."""
    doc = load(run_id)
    if doc["state"].get("status") in LIVE:
        raise RuntimeError("This run is already going.")
    if doc["state"].get("status") == "done":
        raise RuntimeError("This run has finished.")
    busy = active()
    if busy:
        raise RuntimeError(f"Another training run is going: {busy['name']}. One at a time.")
    if runtime.any_active("eval:") or runtime.any_active("dataset:"):
        raise RuntimeError("An evaluation or a dataset preparation is going. Wait for it, or stop it.")
    trainer = get_trainer(doc["trainer_id"])
    ok, why = trainer.ready()
    if not ok:
        raise RuntimeError(f"{trainer.display_name} is not set up: {why}")
    train = datasets.rows_for(doc["dataset_id"], "train")
    val = datasets.rows_for(doc["dataset_id"], "val")
    if not train:
        raise RuntimeError("The dataset has no training clips. Prepare it again.")
    folder = base(run_id)
    launch = await asyncio.to_thread(trainer.launch, folder, train, val, doc["params"])
    if free_memory:
        # Training wants the memory the studio's own models are holding.
        try:
            from services.model_lifecycle import unload_all

            await unload_all()
        except Exception:  # noqa: BLE001 - a failed unload only costs memory
            runtime.logger.warning("could not unload models before training", exc_info=True)
    env = {**os.environ, **launch.env, "PYTHONUNBUFFERED": "1"}
    log = open(folder / "train.log", "ab")  # noqa: SIM115 - handed to the child
    log.write(f"\n{_START_MARK} {time.strftime('%Y-%m-%d %H:%M:%S')}\n".encode())
    log.flush()
    try:
        proc = subprocess.Popen(  # noqa: S603 - argv is built by the trainer, not by a caller
            launch.argv, cwd=launch.cwd, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
    finally:
        log.close()
    _procs[run_id] = proc
    _stop_asked.pop(run_id, None)
    _log_cache.pop(run_id, None)
    doc = store.read_json(_doc_path(run_id))
    state = doc["state"]
    state.update(
        status="running", pid=proc.pid, error=None, finished_at=None,
        started_at=state.get("started_at") or store.now(), resumed_at=store.now(),
        seconds_before=state.get("seconds_spent", 0.0),
    )
    doc["plan"]["total_steps"] = launch.total_steps or doc["plan"].get("total_steps")
    store.write_json(_doc_path(run_id), doc)
    _watch(run_id)
    return load(run_id)


def _watch(run_id: str) -> None:
    async def loop() -> None:
        proc = _procs.get(run_id)
        while proc is not None and proc.poll() is None:
            await asyncio.sleep(2.0)
            asked = _stop_asked.get(run_id)
            if asked and store.now() - asked > _KILL_AFTER_S:
                _signal(proc.pid, signal.SIGKILL)
        if _procs.get(run_id) is not proc:
            return  # the run was started again meanwhile; that process has its own watcher
        doc = store.read_json(_doc_path(run_id))
        if doc and doc.get("state", {}).get("status") in LIVE:
            _finish(doc, proc.returncode if proc is not None else None)
        _procs.pop(run_id, None)
        _watchers.pop(run_id, None)
        runtime._notify()

    _watchers[run_id] = asyncio.get_running_loop().create_task(loop(), name=f"training-run:{run_id}")


def _finish(doc: dict, returncode: Optional[int]) -> None:
    """Record how a run's process ended, judging by what it left behind."""
    run_id, state = doc["id"], doc["state"]
    trainer = _trainer(doc)
    total = (doc.get("plan") or {}).get("total_steps") or 0
    saved = trainer.checkpoints(base(run_id)) if trainer else []
    reached_end = bool(saved and total and saved[-1]["step"] >= total - 1)
    spent = state.get("seconds_before", 0.0) + max(0.0, store.now() - (state.get("resumed_at") or store.now()))
    if reached_end and returncode in (0, None):
        status, error = "done", None
    elif run_id in _stop_asked or state.get("status") == "stopping":
        status, error = "stopped", None
    elif returncode is None:
        status, error = "interrupted", "The training process is no longer running."
    else:
        status = "failed"
        tail = store.tail(base(run_id) / "train.log", 1200).splitlines()
        error = (tail[-1] if tail else "") or f"The trainer exited with code {returncode}."
    state.update(status=status, error=error, pid=None, finished_at=store.now(), seconds_spent=round(spent, 1))
    _stop_asked.pop(run_id, None)
    store.write_json(_doc_path(run_id), {k: v for k, v in doc.items()
                                         if k not in ("progress", "checkpoints", "losses", "val_losses", "log_tail")})


def _signal(pid: int, sig: int) -> None:
    try:
        if sys.platform == "win32":
            os.kill(pid, sig)
        else:
            os.killpg(os.getpgid(pid), sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def stop(run_id: str) -> dict:
    """Ask a run to stop. The trainer saves a checkpoint first, so it can continue later."""
    doc = store.read_json(_doc_path(run_id))
    if not doc:
        raise KeyError(run_id)
    state = doc["state"]
    if state.get("status") not in LIVE or not _alive(state.get("pid")):
        return load(run_id)
    _stop_asked[run_id] = store.now()
    state["status"] = "stopping"
    store.write_json(_doc_path(run_id), doc)
    _signal(int(state["pid"]), signal.SIGTERM)
    if run_id not in _watchers:
        # Started by a previous backend process: no handle, so poll the pid.
        async def wait_gone() -> None:
            pid = int(state["pid"])
            while _alive(pid):
                await asyncio.sleep(2.0)
                if store.now() - _stop_asked.get(run_id, store.now()) > _KILL_AFTER_S:
                    _signal(pid, signal.SIGKILL)
            fresh = store.read_json(_doc_path(run_id))
            if fresh and fresh["state"].get("status") in LIVE:
                _finish(fresh, None)
            _watchers.pop(run_id, None)
            runtime._notify()

        try:
            _watchers[run_id] = asyncio.get_running_loop().create_task(wait_gone())
        except RuntimeError:
            pass
    return load(run_id)


def delete(run_id: str) -> None:
    doc = load(run_id)
    if doc["state"].get("status") in LIVE:
        raise RuntimeError("Stop the run before deleting it.")
    from services.voice_training import voices

    voices.forget_run(run_id)
    shutil.rmtree(base(run_id), ignore_errors=True)
    _log_cache.pop(run_id, None)


def checkpoint_path(run_id: str, name: str) -> Path:
    doc = load(run_id)
    for ckpt in doc["checkpoints"]:
        if ckpt["name"] == name:
            return Path(ckpt["path"])
    raise KeyError(name)


# -- reading the trainer's log -------------------------------------------------

def _read_log(run_id: str, trainer) -> dict:
    """Progress parsed from train.log, reading only what was added since last time."""
    path = base(run_id) / "train.log"
    cache = _log_cache.setdefault(run_id, {
        "offset": 0, "rest": "", "step": 0, "stage": "", "losses": [], "val_losses": [],
        "last_loss": None, "last_val_loss": None, "first_step": None,
    })
    try:
        size = path.stat().st_size
    except OSError:
        return cache
    if size < cache["offset"]:
        cache.update(offset=0, rest="", losses=[], val_losses=[], step=0, first_step=None)
    if size == cache["offset"] or trainer is None:
        return cache
    with open(path, "rb") as fh:
        fh.seek(cache["offset"])
        chunk = fh.read(8 << 20)
        cache["offset"] = fh.tell()
    text = cache["rest"] + chunk.decode("utf-8", "replace").replace("\r", "\n")
    lines = text.split("\n")
    cache["rest"] = lines.pop()[-2000:]
    for line in lines:
        if len(line) > 600:
            continue
        if line.startswith(_START_MARKS):
            cache.update(stage="Starting", first_step=None)
            continue
        found = trainer.read_progress(line)
        if not found:
            continue
        if "stage" in found:
            cache["stage"] = found["stage"]
        if "loss" in found:
            cache["losses"].append([found["step"], round(found["loss"], 5)])
            cache["last_loss"] = round(found["loss"], 5)
            cache["step"] = max(cache["step"], found["step"])
            cache["stage"] = "Training"
            if cache["first_step"] is None:
                cache["first_step"] = found["step"]
        if "val_loss" in found:
            cache["val_losses"].append([found["step"], round(found["val_loss"], 5)])
            cache["last_val_loss"] = round(found["val_loss"], 5)
    return cache


def _eta(doc: dict, progress: dict) -> Optional[int]:
    state = doc["state"]
    total = (doc.get("plan") or {}).get("total_steps") or 0
    step = progress["step"]
    first = progress.get("first_step")  # first step this process logged
    if state.get("status") != "running" or not total or first is None or not state.get("resumed_at"):
        return None
    done_here = step - first
    if done_here < 5:
        return None
    # Rough: time since this process began, including model loading.
    elapsed = store.now() - state["resumed_at"]
    return int(max(0, total - step) * elapsed / max(1, done_here))


def _checkpoints(doc: dict, trainer, progress: dict) -> list[dict]:
    if trainer is None:
        return []
    per_epoch = (doc.get("plan") or {}).get("steps_per_epoch") or 0
    val = dict(progress["val_losses"])
    out = []
    for ckpt in trainer.checkpoints(base(doc["id"])):
        near = min(val, key=lambda s: abs(s - ckpt["step"])) if val else None
        out.append({
            **ckpt,
            "epoch": round(ckpt["step"] / per_epoch, 2) if per_epoch else None,
            "val_loss": val[near] if near is not None and abs(near - ckpt["step"]) <= 2 else None,
        })
    return out


def _thin(points: list, limit: int) -> list:
    if len(points) <= limit:
        return points
    stride = len(points) / limit
    return [points[int(i * stride)] for i in range(limit)] + [points[-1]]


# -- setting up a trainer's environment ------------------------------------------

def setup_key(trainer_id: str) -> str:
    return environment.setup_key(trainer_id)


def trainer_info(trainer) -> dict:
    info = {**trainer.describe(), **environment.setup_info(trainer)}
    try:
        from services.tts_backend import get_backend_class

        ok, why = get_backend_class(trainer.engine_id).is_available()
        info["engine_ready"], info["engine_detail"] = bool(ok), str(why)
    except Exception as exc:  # noqa: BLE001 - an unknown engine is just "not ready"
        info["engine_ready"], info["engine_detail"] = False, str(exc)
    return info


def trainers_info() -> list[dict]:
    return [trainer_info(t) for t in all_trainers()]


def start_setup(trainer_id: str) -> dict:
    trainer = get_trainer(trainer_id)
    environment.start_setup(trainer)
    return trainer_info(trainer)
