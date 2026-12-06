"""Scores that say how close a synthetic take is to the real speaker.

Three independent measurements, none of them a listening test:

* words      how much of the script an ASR model hears back (0-1)
* voice      speaker-embedding cosine against the speaker's held-out recordings;
             the same speaker scores well below 1.0 against themself, so every
             report carries that ceiling next to the takes
* delivery   median pitch, pitch movement, length and long pauses
"""
from __future__ import annotations

import difflib
import re
import threading
import unicodedata

import numpy as np

from services.voice_training import audio, store

SPEAKER_MODEL = "speechbrain/spkrec-ecapa-voxceleb"
_WINDOW_S = 12.0
_MIN_WINDOW_S = 2.0


def normalize_text(text: str) -> str:
    """Letters and digits only: case, punctuation, niqqud and spacing don't count."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"[^\w]+", "", text.lower(), flags=re.UNICODE)


def text_match(expected: str, heard: str) -> float:
    a, b = normalize_text(expected), normalize_text(heard)
    if not a or not b:
        return 0.0
    return round(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio(), 3)


def chars_per_second(text: str, seconds: float) -> float:
    return round(len(normalize_text(text)) / seconds, 1) if seconds > 0 else 0.0


def delivery(y: np.ndarray, sr: int) -> dict:
    found = audio.pauses(y, sr)
    return {
        "seconds": round(len(y) / sr, 2),
        **audio.f0_stats(y, sr),
        "long_pauses": len(found),
        "longest_pause_s": audio.longest_pause(y, sr),
    }


class SpeakerScorer:
    """ECAPA speaker embeddings (speechbrain), loaded on first use, on CPU."""

    _lock = threading.Lock()
    _model = None

    @staticmethod
    def available() -> tuple[bool, str]:
        import importlib.util

        if importlib.util.find_spec("speechbrain") is None:
            return False, (
                "Voice similarity needs the speechbrain package. Install it into the "
                "backend's environment (pip install speechbrain) and restart."
            )
        return True, "ready"

    @classmethod
    def _load(cls):
        with cls._lock:
            if cls._model is None:
                try:
                    from speechbrain.inference.speaker import EncoderClassifier
                except ImportError:  # speechbrain < 1.0
                    from speechbrain.pretrained import EncoderClassifier
                cls._model = EncoderClassifier.from_hparams(
                    source=SPEAKER_MODEL,
                    savedir=str(store.section("models") / "spkrec-ecapa-voxceleb"),
                    run_opts={"device": "cpu"},
                )
            return cls._model

    @classmethod
    def embed(cls, y: np.ndarray, sr: int) -> np.ndarray | None:
        """One unit vector for a recording: the mean over 12 s windows."""
        import torch

        y = audio.resample(y, sr, 16000) if sr != 16000 else y
        win = int(_WINDOW_S * 16000)
        pieces = [y[i: i + win] for i in range(0, len(y), win)]
        pieces = [p for p in pieces if len(p) >= _MIN_WINDOW_S * 16000]
        if not pieces:
            return None
        model = cls._load()
        vectors = []
        with torch.no_grad():
            for piece in pieces:
                emb = model.encode_batch(torch.from_numpy(np.ascontiguousarray(piece)).unsqueeze(0))
                vec = emb.squeeze().cpu().numpy().astype(np.float64)
                vectors.append(vec / (np.linalg.norm(vec) + 1e-12))
        mean = np.mean(vectors, axis=0)
        return mean / (np.linalg.norm(mean) + 1e-12)

    @classmethod
    def unload(cls) -> None:
        with cls._lock:
            cls._model = None


def centroid(vectors: list[np.ndarray]) -> np.ndarray | None:
    vectors = [v for v in vectors if v is not None]
    if not vectors:
        return None
    mean = np.mean(vectors, axis=0)
    return mean / (np.linalg.norm(mean) + 1e-12)


def cosine(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    return round(float(np.dot(a, b)), 3)


def self_similarity(vectors: list[np.ndarray]) -> dict | None:
    """How the real speaker scores against themself: each clip against the rest."""
    vectors = [v for v in vectors if v is not None]
    if len(vectors) < 3:
        return None
    scores = []
    for i, vec in enumerate(vectors):
        scores.append(float(np.dot(vec, centroid(vectors[:i] + vectors[i + 1:]))))
    return {
        "mean": round(float(np.mean(scores)), 3),
        "min": round(float(np.min(scores)), 3),
        "max": round(float(np.max(scores)), 3),
        "clips": len(scores),
    }
