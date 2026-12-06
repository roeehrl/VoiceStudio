"""What an add-on engine is: an install recipe plus a sidecar backend.

Add-on engines are cloning models the app does not ship with. Each is set up on
request into a folder of its own (``<data>/training/envs/<id>``, or the folder
named by ``OMNIVOICE_ENGINE_<ID>_DIR``) and from then on is an ordinary engine:
it appears in the engine list, speaks saved voices, and can be a candidate in a
voice comparison.

To add one: write ``<name>.py`` with a :class:`Recipe` subclass and a
:class:`ExtraBackend` subclass, ``sidecar/<name>_main.py`` with ``load`` and
``synthesize`` (see ``sidecar/kit.py``), and list the pair in ``registry.py``.
"""
from __future__ import annotations

from pathlib import Path
from typing import ClassVar, Optional

from services.subprocess_backend import SubprocessBackend
from services.voice_training.environment import Environment, setup_info


class Recipe(Environment):
    """Where the engine lives and how to install it."""

    env_prefix = "OMNIVOICE_ENGINE"
    summary: str = ""
    #: Licence of the code and of the weights, in plain words.
    license: str = ""
    #: True when the weights may not be used commercially.
    non_commercial: bool = False
    homepage: str = ""
    #: Disk space the setup needs, roughly, in GB.
    download_gb: float = 0.0

    def describe(self) -> dict:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "summary": self.summary,
            "license": self.license,
            "non_commercial": self.non_commercial,
            "homepage": self.homepage,
            "download_gb": self.download_gb,
            **setup_info(self),
        }


class ExtraBackend(SubprocessBackend):
    """An add-on engine in a killable sidecar running from its own venv."""

    recipe: ClassVar[Recipe]
    #: The sidecar script beside the engine's module.
    sidecar: ClassVar[str] = ""
    languages: ClassVar[tuple[str, ...]] = ("multi",)

    supports_voice_design = False  # reference cloning only
    supports_float_transport = True
    supports_generation_seed = True
    gpu_compat = ("cuda", "mps", "cpu")
    # A cold start may download several GB; the sidecar heartbeats meanwhile.
    recv_timeout_s = 900.0

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        ok, detail = cls.recipe.ready()
        return (True, "ready") if ok else (False, f"{detail} Set it up from Train voice → Compare.")

    @classmethod
    def venv_python(cls) -> Path:
        ok, detail = cls.recipe.ready()
        if not ok:
            raise RuntimeError(f"{cls.display_name} is not set up. {detail}")
        return cls.recipe.python()

    @classmethod
    def sidecar_script(cls) -> Path:
        return Path(__file__).resolve().parent / "sidecar" / cls.sidecar

    @classmethod
    def sidecar_python_hint(cls) -> Optional[Path]:
        return cls.recipe.python() if cls.recipe.ready()[0] else None

    @property
    def sample_rate(self) -> int:
        return self._DEFAULT_SAMPLE_RATE

    @property
    def supported_languages(self) -> list[str]:
        return list(self.languages)


def all_recipes() -> list[Recipe]:
    import importlib

    from engines.extra.registry import LAZY

    return [getattr(importlib.import_module(module), cls).recipe for module, cls in LAZY.values()]


def get_recipe(engine_id: str) -> Recipe:
    for recipe in all_recipes():
        if recipe.id == engine_id:
            return recipe
    raise KeyError(f"Unknown add-on engine: {engine_id}")
