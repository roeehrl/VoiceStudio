"""What a trainer is. One subclass per engine that can be fine-tuned.

A trainer never runs inside the backend. It lives in its own folder (a source
checkout with a ``.venv`` inside, like the engine sidecars), and the backend
only writes its config, starts it, reads its log and stops it. That keeps an
engine's training dependencies out of the app and lets a run outlive a backend
restart.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from services.voice_training.environment import READY_MARKER, Environment, SetupStep


@dataclass(frozen=True)
class Param:
    """One setting a person may change before a run."""

    key: str
    label: str
    kind: str  # "int" | "float" | "bool"
    default: Any
    min: Optional[float] = None
    max: Optional[float] = None
    help: str = ""
    advanced: bool = False

    def clean(self, value: Any) -> Any:
        if value is None:
            return self.default
        if self.kind == "bool":
            return bool(value)
        number = float(value)
        if number != number:  # NaN
            return self.default
        if self.min is not None:
            number = max(self.min, number)
        if self.max is not None:
            number = min(self.max, number)
        return int(round(number)) if self.kind == "int" else number


@dataclass
class Launch:
    """How to start a run: a command, where to run it, and extra environment."""

    argv: list[str]
    cwd: str
    env: dict[str, str] = field(default_factory=dict)
    total_steps: int = 0


class Trainer(Environment):
    id: str = ""
    #: The studio engine that speaks with this trainer's checkpoints.
    engine_id: str = ""
    display_name: str = ""
    #: "lora" (small add-on weights) or "full" (a whole new copy of the model).
    method: str = "lora"
    summary: str = ""
    license: str = ""
    homepage: str = ""
    #: Languages the base model declares; None means any.
    languages: Optional[tuple[str, ...]] = None
    #: Plain-language cost of a run, shown before it starts.
    memory_note: str = ""
    min_minutes: float = 5.0
    recommended_minutes: float = 30.0
    params: tuple[Param, ...] = ()

    # -- a run -------------------------------------------------------------

    def clean_params(self, raw: Optional[dict]) -> dict:
        raw = raw or {}
        return {p.key: p.clean(raw.get(p.key)) for p in self.params}

    def plan(self, n_clips: int, params: dict) -> dict:
        """Steps and rough duration for a dataset of *n_clips*, before anything runs."""
        raise NotImplementedError

    def launch(self, run_dir: Path, train: list[dict], val: list[dict], params: dict) -> Launch:
        """Write whatever the trainer needs into *run_dir* and say how to start it."""
        raise NotImplementedError

    def read_progress(self, line: str) -> Optional[dict]:
        """Turn one log line into {"step", "loss"} / {"step", "val_loss"} / {"stage"}."""
        return None

    def checkpoints(self, run_dir: Path) -> list[dict]:
        """Finished checkpoints, oldest first: [{"name", "step", "path"}]."""
        return []

    def adapter(self, checkpoint_path: Path) -> dict:
        """Extra arguments the engine's generate() needs to speak with a checkpoint."""
        return {"adapter_path": str(checkpoint_path)}

    # -- description for the API ---------------------------------------------

    def describe(self) -> dict:
        ok, detail = self.ready()
        return {
            "id": self.id,
            "engine_id": self.engine_id,
            "display_name": self.display_name,
            "method": self.method,
            "summary": self.summary,
            "license": self.license,
            "homepage": self.homepage,
            "languages": list(self.languages) if self.languages else None,
            "memory_note": self.memory_note,
            "min_minutes": self.min_minutes,
            "recommended_minutes": self.recommended_minutes,
            "params": [asdict(p) for p in self.params],
            "ready": ok,
            "ready_detail": detail,
            "managed": self.managed(),
            "home": str(self.home()),
        }


__all__ = ["READY_MARKER", "Environment", "Launch", "Param", "SetupStep", "Trainer"]
