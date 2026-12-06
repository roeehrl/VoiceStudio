"""A folder with its own Python, set up on request.

Trainers and add-on engines both live this way: a source checkout or an empty
folder with a ``.venv`` inside, kept apart from the app's own environment so
their dependencies can never disturb it. The folder is ours (under the training
data root) unless an environment variable names one the owner manages.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from services.voice_training import runtime, store

READY_MARKER = ".voicestudio_trainer_ready"


@dataclass(frozen=True)
class SetupStep:
    label: str
    argv: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    #: A step that isn't a command: called with the environment's home folder.
    action: Any = None


class Environment:
    id: str = ""
    display_name: str = ""
    #: Bumped when the setup recipe changes, so an older folder is set up again.
    recipe: str = "1"
    #: The environment variable naming a folder the owner manages is
    #: ``<env_prefix>_<ID>_DIR``.
    env_prefix: str = "OMNIVOICE_TRAINER"

    @property
    def env_var(self) -> str:
        return f"{self.env_prefix}_{self.id.upper().replace('-', '_')}_DIR"

    def home(self) -> Path:
        """An existing folder named by the env var, else ours."""
        override = os.environ.get(self.env_var, "").strip()
        return Path(override) if override else store.section("envs") / self.id

    def managed(self) -> bool:
        return not os.environ.get(self.env_var, "").strip()

    def python(self) -> Path:
        venv = self.home() / ".venv"
        return venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")

    def ready(self) -> tuple[bool, str]:
        if not self.python().is_file():
            return False, "Not set up yet."
        if self.managed():
            marker = store.read_json(self.home() / READY_MARKER, {})
            if marker.get("recipe") != self.recipe:
                return False, "Set up for an older version; set it up again."
        missing = self.missing_files()
        if missing:
            return False, f"Missing {missing} in {self.home()}."
        return True, "Ready."

    def missing_files(self) -> str:
        return ""

    def setup_steps(self) -> list[SetupStep]:
        raise NotImplementedError

    def mark_ready(self, **extra) -> SetupStep:
        """The last setup step: record which recipe this folder was built with."""
        return SetupStep("Mark as ready", action=lambda home: store.write_json(
            home / READY_MARKER, {"recipe": self.recipe, **extra}))

    def after_setup(self) -> None:
        """Called once setup succeeded."""


def setup_key(env_id: str) -> str:
    return f"setup:{env_id}"


def _state_path(env: Environment) -> Path:
    return store.section("envs") / f"{env.id}.setup.json"


def _log_path(env: Environment) -> Path:
    return store.section("envs") / f"{env.id}.setup.log"


def setup_info(env: Environment) -> dict:
    """Readiness and the state of the last setup, for listings."""
    ok, detail = env.ready()
    state = runtime.settle((store.read_json(_state_path(env), {}) or {}).get("state"), setup_key(env.id))
    return {
        "ready": ok,
        "ready_detail": detail,
        "managed": env.managed(),
        "home": str(env.home()),
        "setup": state,
        "setup_log": store.tail(_log_path(env), 1500) if state.get("status") in ("running", "failed") else "",
    }


def find_uv() -> Optional[str]:
    try:
        from services.sidecar_install import _locate_uv

        found = _locate_uv()
        if found:
            return found
    except Exception:  # noqa: BLE001
        pass
    for candidate in (Path.home() / ".local/bin/uv", Path("/opt/homebrew/bin/uv"), Path("/usr/local/bin/uv")):
        if candidate.is_file():
            return str(candidate)
    return shutil.which("uv")


def start_setup(env: Environment) -> None:
    """Run the environment's setup steps as a background job."""
    if not env.managed():
        raise RuntimeError(
            f"{env.display_name} uses the folder set in {env.env_var}; set it up there by hand."
        )
    steps = env.setup_steps()
    log_path = _log_path(env)

    async def work(job: runtime.Job) -> None:
        home = env.home()
        home.mkdir(parents=True, exist_ok=True)
        (home / READY_MARKER).unlink(missing_ok=True)
        log_path.write_text("", encoding="utf-8")
        uv = find_uv()
        for i, step in enumerate(steps):
            job.progress(step.label, i, len(steps), "")
            with open(log_path, "ab") as log:
                log.write(f"\n== {step.label}\n".encode())
            if step.action is not None:
                await asyncio.to_thread(step.action, home)
                continue
            if "{uv}" in step.argv and not uv:
                raise RuntimeError(
                    "uv is needed for the setup. Install it from https://docs.astral.sh/uv/ and try again.")
            argv = [uv if part == "{uv}" else part for part in step.argv]
            with open(log_path, "ab") as log:
                proc = await asyncio.create_subprocess_exec(
                    *argv, cwd=str(home), env={**os.environ, **dict(step.env)},
                    stdin=asyncio.subprocess.DEVNULL, stdout=log, stderr=asyncio.subprocess.STDOUT,
                )
                try:
                    while True:
                        try:
                            code = await asyncio.wait_for(proc.wait(), timeout=2.0)
                            break
                        except asyncio.TimeoutError:
                            job.check()
                except BaseException:
                    if proc.returncode is None:
                        proc.kill()
                    raise
            if code != 0:
                last = store.tail(log_path, 400).splitlines()
                raise RuntimeError(f"{step.label} failed: {last[-1] if last else f'exit code {code}'}")
        await asyncio.to_thread(env.after_setup)

    runtime.start(setup_key(env.id), _state_path(env), work)
