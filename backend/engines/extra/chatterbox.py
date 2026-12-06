"""Chatterbox Multilingual (Resemble AI): 23 languages, cloning from a short clip.

Hebrew gets its vowel marks from Phonikud first. Chatterbox's own Hebrew
diacritizer call fails silently upstream (resemble-ai/chatterbox#467), and bare
Hebrew text comes out badly mispronounced.
"""
from __future__ import annotations

from pathlib import Path

from engines.extra.sidecar import hebrew
from engines.extra.base import ExtraBackend, Recipe
from services.voice_training.environment import SetupStep

#: The commit that added the V3 multilingual checkpoint; the PyPI release predates it.
SOURCE = "chatterbox-tts @ git+https://github.com/resemble-ai/chatterbox.git@ab55923c27757c90cfcc407baa57dc25a7d25217"
MODEL_FILES = ("ve.pt", "t3_mtl23ls_v3.safetensors", "s3gen.pt",
               "grapheme_mtl_merged_expanded_v1.json", "conds.pt", "Cangjie5_TC.json")
_FETCH = str(Path(__file__).resolve().parent / "sidecar" / "fetch.py")


class ChatterboxRecipe(Recipe):
    id = "chatterbox"
    display_name = "Chatterbox Multilingual V3"
    summary = ("Resemble AI's cloning model for 23 languages, 24 kHz. Hebrew text is vocalized "
               "with Phonikud first. Output carries Resemble's inaudible watermark.")
    license = "MIT (code and weights)"
    homepage = "https://github.com/resemble-ai/chatterbox"
    download_gb = 5.5
    recipe = "1"

    def missing_files(self) -> str:
        from engines.extra.sidecar.hebrew import MODEL_FILE

        return "" if (self.home() / "phonikud" / MODEL_FILE).is_file() else f"phonikud/{MODEL_FILE}"

    def setup_steps(self) -> list[SetupStep]:
        home, py = self.home(), str(self.python())
        return [
            SetupStep("Create the Python environment",
                      argv=("{uv}", "venv", "--python", "3.11", str(home / ".venv"))),
            # setuptools 82 removed pkg_resources, which the watermarker imports.
            SetupStep("Install Chatterbox",
                      argv=("{uv}", "pip", "install", "--python", py, SOURCE,
                            "phonikud-onnx==1.0.6", "setuptools<81")),
            SetupStep("Download the Hebrew vowel model",
                      argv=(py, _FETCH, hebrew.PHONIKUD_SOURCE, str(home / "phonikud"),
                            hebrew.MODEL_FILE)),
            SetupStep("Download the voice model",
                      argv=(py, _FETCH, "ResembleAI/chatterbox", "-", *MODEL_FILES)),
            SetupStep("Check the installation",
                      argv=(py, "-c", "from chatterbox.mtl_tts import ChatterboxMultilingualTTS; "
                                      "import phonikud_onnx")),
            self.mark_ready(source=SOURCE),
        ]


class ChatterboxBackend(ExtraBackend):
    id = "chatterbox"
    display_name = "Chatterbox Multilingual V3 (23 langs, Hebrew with Phonikud)"
    recipe = ChatterboxRecipe()
    sidecar = "chatterbox_main.py"
    languages = ("ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko",
                 "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh")
    _DEFAULT_SAMPLE_RATE = 24_000
    # The model has its own sampling controls; the app's steps and guidance do not map to them.
    supports_num_step = False
    supports_guidance_scale = False
    # It conditions on the first ten seconds of the clip and needs no transcript.
    max_ref_seconds = 10.0
    ref_strategy = "head"
