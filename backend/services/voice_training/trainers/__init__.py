"""The trainers this build knows. Add an engine by adding its class here."""
from __future__ import annotations

from services.voice_training.trainers.base import Trainer
from services.voice_training.trainers.voxcpm2 import VoxCPM2LoRA

_TRAINERS: dict[str, Trainer] = {t.id: t for t in (VoxCPM2LoRA(),)}


def all_trainers() -> list[Trainer]:
    return list(_TRAINERS.values())


def get_trainer(trainer_id: str) -> Trainer:
    try:
        return _TRAINERS[trainer_id]
    except KeyError:
        raise ValueError(f"Unknown trainer: {trainer_id!r}") from None


def register(trainer: Trainer) -> None:
    _TRAINERS[trainer.id] = trainer
