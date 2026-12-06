"""F5-TTS Hebrew v2: the Hebrew fine-tune of F5-TTS v1 Base (Yzamari/f5tts-hebrew-v2).

Hebrew only. It was trained on text vocalized by Phonikud, stress marks
included, so the sidecar vocalizes both the text and the reference transcript
the same way. It needs the words of the reference clip: a saved voice without a
transcript cannot be cloned by this engine.
"""
from __future__ import annotations

from pathlib import Path

from engines.extra.sidecar import hebrew
from engines.extra.base import ExtraBackend, Recipe
from services.voice_training.environment import SetupStep

WEIGHTS = "Yzamari/f5tts-hebrew-v2"
WEIGHTS_REVISION = "d6f8a458923b9811d55571d628d41a4828168f77"
_FETCH = str(Path(__file__).resolve().parent / "sidecar" / "fetch.py")


class F5HebrewRecipe(Recipe):
    id = "f5-hebrew"
    display_name = "F5-TTS Hebrew v2"
    summary = ("Hebrew fine-tune of F5-TTS (158 hours), 24 kHz. Reads vocalized Hebrew, so the "
               "text is vocalized with Phonikud first. Needs the reference clip's transcript.")
    license = "Code MIT; weights derive from F5-TTS v1 Base (CC-BY-NC 4.0)"
    non_commercial = True
    homepage = "https://huggingface.co/Yzamari/f5tts-hebrew-v2"
    download_gb = 4.0
    recipe = "1"

    def missing_files(self) -> str:
        from engines.extra.sidecar.hebrew import MODEL_FILE

        for name in ("model/model.safetensors", "model/vocab.txt", f"phonikud/{MODEL_FILE}"):
            if not (self.home() / name).is_file():
                return name
        return ""

    def setup_steps(self) -> list[SetupStep]:
        home, py = self.home(), str(self.python())
        return [
            SetupStep("Create the Python environment",
                      argv=("{uv}", "venv", "--python", "3.11", str(home / ".venv"))),
            SetupStep("Install F5-TTS",
                      argv=("{uv}", "pip", "install", "--python", py, "f5-tts==1.1.22",
                            "phonikud-onnx==1.0.6")),
            SetupStep("Download the Hebrew vowel model",
                      argv=(py, _FETCH, hebrew.PHONIKUD_SOURCE, str(home / "phonikud"),
                            hebrew.MODEL_FILE)),
            SetupStep("Download the voice model",
                      argv=(py, _FETCH, f"{WEIGHTS}@{WEIGHTS_REVISION}", str(home / "model"),
                            "model.safetensors", "vocab.txt")),
            SetupStep("Download the vocoder",
                      argv=(py, _FETCH, "charactr/vocos-mel-24khz", "-", "config.yaml", "pytorch_model.bin")),
            SetupStep("Check the installation",
                      argv=(py, "-c", "from f5_tts.model import CFM, DiT; "
                                      "from f5_tts.infer.utils_infer import infer_process, load_vocoder; "
                                      "import phonikud_onnx")),
            self.mark_ready(model=WEIGHTS, revision=WEIGHTS_REVISION),
        ]


class F5HebrewBackend(ExtraBackend):
    id = "f5-hebrew"
    display_name = "F5-TTS Hebrew v2 (Hebrew only, needs a transcript)"
    recipe = F5HebrewRecipe()
    sidecar = "f5_hebrew_main.py"
    languages = ("he",)
    _DEFAULT_SAMPLE_RATE = 24_000
    # Runs at its own recommended 32 steps and guidance 2.0.
    supports_num_step = False
    supports_guidance_scale = False
    #: The model continues from the reference clip's words, so it needs them.
    requires_ref_text = True
    # Reference and new speech share one 30-second window: a short clip leaves room.
    max_ref_seconds = 11.0
    ref_strategy = "head"
