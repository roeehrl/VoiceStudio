"""Chatterbox Multilingual sidecar. Runs in the engine's own venv (see chatterbox.py)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Without this the MPS allocator grows to tens of GB on one long line
# (resemble-ai/chatterbox#577). Must be set before torch is imported.
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.3")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# This folder is first on the import path because the script is run by file name.
import hebrew  # noqa: E402
import kit  # noqa: E402

SAMPLE_RATE = 24_000
#: The engine's folder: the venv this runs from lives in it.
HOME = Path(sys.prefix).parent
#: generate() stops at 1000 speech tokens (about 40 s); stay well inside it.
MAX_CHARS = 220


def load(progress):
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # noqa: PLC0415

    model = ChatterboxMultilingualTTS.from_pretrained(device=kit.pick_device(), t3_model="v3")
    progress(100)
    return model


def synthesize(model, msg):
    text = str(msg.get("text") or "").strip()
    language = str(msg.get("language") or "").lower()[:2]
    if language not in model.get_supported_languages():
        language = "he" if hebrew.is_hebrew(text) else "en"
    if language == "he":
        text = hebrew.vocalize(text, HOME / "phonikud", keep_marks=False)
    reference = msg.get("ref_audio") or None
    waves = []
    for piece in hebrew.sentences(text, MAX_CHARS):
        wav = model.generate(piece, language_id=language, audio_prompt_path=reference)
        waves.append(wav.squeeze(0).detach().cpu().numpy())
    return hebrew.join(waves, model.sr), model.sr


if __name__ == "__main__":
    sys.exit(kit.serve("chatterbox", SAMPLE_RATE, load, synthesize))
