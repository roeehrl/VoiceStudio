"""Where voice-training data lives, and small JSON helpers for it.

Everything is plain files under ``<data dir>/training`` so a run can be read,
copied or removed without the app:

    datasets/<id>/   dataset.json, source/, transcripts/, clips/, clips.jsonl
    runs/<id>/       run.json, train.log, checkpoints/
    evals/<id>/      eval.json, takes/
    envs/<trainer>/  a trainer's own checkout and venv
    voices.json      which voice profile speaks with which checkpoint
"""
from __future__ import annotations

import json
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Iterable

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_write_lock = threading.Lock()


def root() -> Path:
    override = os.environ.get("OMNIVOICE_TRAINING_DIR", "").strip()
    if override:
        return Path(override)
    from core.config import DATA_DIR

    return Path(DATA_DIR) / "training"


def section(name: str) -> Path:
    path = root() / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def new_id(prefix: str) -> str:
    return f"{prefix}_{time.strftime('%Y%m%d')}_{secrets.token_hex(3)}"


def safe_id(value: str) -> str:
    """Return *value* if it is a plain id; ids become directory names."""
    if not isinstance(value, str) or not _ID_RE.match(value):
        raise ValueError("invalid id")
    return value


def safe_name(value: str, *, default: str = "file") -> str:
    """A file name with no directories and no surprises."""
    name = os.path.basename(str(value or "").replace("\\", "/")).strip()
    name = re.sub(r"[^\w.\- ()֐-׿]+", "_", name, flags=re.UNICODE).strip(" .")
    return name[:120] or default


def now() -> float:
    return round(time.time(), 3)


def read_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    with _write_lock:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1)
        os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        continue
    except OSError:
        pass
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    with _write_lock:
        with open(tmp, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(tmp, path)


def tail(path: Path, max_bytes: int = 6000) -> str:
    """The end of a log file, with carriage-return progress bars collapsed."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes * 6))
            raw = fh.read().decode("utf-8", "replace")
    except OSError:
        return ""
    lines = []
    for line in raw.splitlines():
        line = line.split("\r")[-1].rstrip()
        if line:
            lines.append(line[:300])
    return "\n".join(lines)[-max_bytes:]
