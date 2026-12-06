"""Hebrew text for engines that read vowel marks (niqqud). Sidecar side.

Hebrew is written without vowels, and models trained on vocalized text
mispronounce bare text. Phonikud adds the marks; it is a 300 MB ONNX model that
the engine's setup downloads next to the engine.
"""
from __future__ import annotations

import re
from pathlib import Path

HEBREW = re.compile(r"[א-ת]")
#: Phonikud's own additions to standard niqqud: stress (U+05AB), vocal shva
#: (U+05BD) and the prefix separator "|". Only models trained with them want them.
PHONIKUD_MARKS = re.compile("[ֽ֫|]")
MODEL_FILE = "phonikud-1.0.int8.onnx"
# Pinned, so every install vocalizes the same way.
PHONIKUD_SOURCE = "Phonikud/phonikud-onnx@b806189fe1fc0085b1012b7560ffb5e8ecfd72a2"

_model = None


def is_hebrew(text: str) -> bool:
    return bool(HEBREW.search(text or ""))


def vocalize(text: str, model_dir: Path, *, keep_marks: bool) -> str:
    """Add niqqud. ``keep_marks`` keeps Phonikud's stress and shva marks."""
    global _model
    if _model is None:
        from phonikud_onnx import Phonikud  # noqa: PLC0415

        _model = Phonikud(str(Path(model_dir) / MODEL_FILE))
    out = _model.add_diacritics(text)
    return out.replace("|", "") if keep_marks else PHONIKUD_MARKS.sub("", out)


def sentences(text: str, limit: int) -> list[str]:
    """Split at sentence ends, then at commas, so no piece is longer than *limit*."""
    pieces: list[str] = []
    for sentence in re.split(r"(?<=[.!?…:;])\s+|\n+", text.strip()):
        sentence = sentence.strip()
        while len(sentence) > limit:
            cut = max(sentence.rfind(", ", 0, limit), sentence.rfind(" ", 0, limit))
            cut = cut if cut > limit // 3 else limit
            pieces.append(sentence[:cut].strip(" ,"))
            sentence = sentence[cut:].strip(" ,")
        if sentence:
            pieces.append(sentence)
    merged: list[str] = []
    for piece in pieces:
        if merged and len(merged[-1]) + 1 + len(piece) <= limit:
            merged[-1] += " " + piece
        else:
            merged.append(piece)
    return merged


def join(waves: list, sample_rate: int, gap_s: float = 0.12):
    """Concatenate takes with a short breath between them."""
    import numpy as np  # noqa: PLC0415

    gap = np.zeros(int(sample_rate * gap_s), dtype=np.float32)
    out: list = []
    for i, wav in enumerate(waves):
        if i:
            out.append(gap)
        out.append(np.asarray(wav, dtype=np.float32).reshape(-1))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
