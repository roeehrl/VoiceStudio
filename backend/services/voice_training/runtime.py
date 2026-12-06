"""Background work inside the backend: dataset preparation, evaluation, setup.

Each piece of work belongs to one thing on disk (a dataset, an evaluation, a
trainer's folder) and writes its state into that thing's own JSON, so the UI
reads progress by reading the thing. Only one piece of heavy work runs at a
time; the rest wait their turn in the order they were started.
"""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Awaitable, Callable, Optional

from services.voice_training import store

logger = logging.getLogger("omnivoice.training")

ACTIVE = ("queued", "running")
_tasks: dict[str, asyncio.Task] = {}
_cancelled: set[str] = set()
_turn: Optional[asyncio.Lock] = None


class Cancelled(Exception):
    """Raised inside a job when someone asked it to stop."""


def _lock() -> asyncio.Lock:
    global _turn
    if _turn is None:
        _turn = asyncio.Lock()
    return _turn


class Job:
    """Handle a job function uses to report progress and notice a cancel."""

    def __init__(self, key: str, state_path: Path, state_key: str = "state"):
        self.key, self._path, self._field = key, state_path, state_key

    def update(self, **fields) -> None:
        doc = store.read_json(self._path, {}) or {}
        state = dict(doc.get(self._field) or {})
        state.update(fields, updated_at=store.now())
        doc[self._field] = state
        store.write_json(self._path, doc)

    def progress(self, stage: str, done: float, total: float, message: str = "") -> None:
        self.check()
        self.update(stage=stage, progress=round(done / total, 4) if total else 0.0, message=message)

    def check(self) -> None:
        if self.key in _cancelled:
            raise Cancelled()


def is_active(key: str) -> bool:
    task = _tasks.get(key)
    return task is not None and not task.done()


def any_active(prefix: str = "") -> Optional[str]:
    for key, task in _tasks.items():
        if key.startswith(prefix) and not task.done():
            return key
    return None


def start(key: str, state_path: Path, work: Callable[[Job], Awaitable[None]],
          *, state_key: str = "state") -> None:
    """Queue *work*; its state goes to ``state_path[state_key]``."""
    if is_active(key):
        raise RuntimeError("already running")
    job = Job(key, state_path, state_key)
    _cancelled.discard(key)
    job.update(status="queued", stage="waiting", progress=0.0, message="", error=None,
               started_at=None, finished_at=None)

    async def _run() -> None:
        try:
            async with _lock():
                job.check()
                job.update(status="running", started_at=store.now())
                await work(job)
            job.update(status="done", progress=1.0, finished_at=store.now())
        except (Cancelled, asyncio.CancelledError):
            job.update(status="cancelled", finished_at=store.now())
        except Exception as exc:  # noqa: BLE001 - the error belongs in the job's state
            logger.exception("training job %s failed", key)
            job.update(status="failed", error=_plain(exc), finished_at=store.now())
        finally:
            _cancelled.discard(key)
            _tasks.pop(key, None)
            _notify()

    _tasks[key] = asyncio.get_running_loop().create_task(_run(), name=f"training:{key}")


def cancel(key: str) -> bool:
    if not is_active(key):
        return False
    _cancelled.add(key)
    return True


def settle(state: Optional[dict], key: str) -> dict:
    """A stored state, corrected if its job died with a previous backend process."""
    state = dict(state or {})
    if state.get("status") in ACTIVE and not is_active(key):
        state.update(status="interrupted", message="Stopped when the server restarted. Start it again to continue.")
    return state


def _plain(exc: BaseException) -> str:
    detail = getattr(exc, "detail", None)
    if callable(detail):  # ModelLicenceNotAccepted.detail() is a method
        detail = None
    if isinstance(detail, dict):
        detail = detail.get("message") or detail.get("detail") or str(detail)
    text = str(detail or exc).strip() or type(exc).__name__
    return text[:800]


def _notify() -> None:
    try:
        from core.event_bus import emit  # type: ignore[import-not-found]

        emit("training")
    except Exception:  # noqa: BLE001 - a missing event bus only costs a refresh
        pass


# -- the studio's own speech recognition and engines, called in-process ---------

class Studio:
    """Calls the running app's own API without leaving the process."""

    def __init__(self, app):
        self._app = app

    def _client(self, timeout: float):
        import httpx

        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self._app, client=("127.0.0.1", 0)),
            base_url="http://127.0.0.1", timeout=timeout,
        )

    async def transcribe(self, path: str | os.PathLike, language: Optional[str],
                         *, timestamps: bool = False) -> dict:
        """Text (and timed segments) for one audio file, from the selected ASR engine."""
        data = {"mode": "accurate" if timestamps else "reference"}
        if language:
            data["language"] = language
        with open(path, "rb") as fh:
            payload = fh.read()
        async with self._client(1800) as client:
            resp = await client.post(
                "/transcribe", data=data,
                files={"audio": (os.path.basename(str(path)), payload, "audio/wav")},
            )
        if resp.status_code >= 400:
            raise RuntimeError(_http_error(resp, "Speech recognition failed"))
        return resp.json()


def _http_error(resp, fallback: str) -> str:
    try:
        detail = resp.json().get("detail")
    except Exception:  # noqa: BLE001
        detail = None
    if isinstance(detail, dict):
        detail = detail.get("message") or detail.get("detail")
    return f"{fallback}: {detail or resp.text[:200] or resp.status_code}"
