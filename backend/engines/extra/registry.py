"""Add-on engines: engine id -> (module, backend class).

Kept free of imports so ``services.tts_backend`` can read it while it is still
being imported. Each module holds the engine's install recipe and its backend
class; the model code itself lives in ``<name>_main.py`` beside it and runs in
the engine's own venv.
"""
LAZY: dict[str, tuple[str, str]] = {
    "chatterbox": ("engines.extra.chatterbox", "ChatterboxBackend"),
    "f5-hebrew": ("engines.extra.f5_hebrew", "F5HebrewBackend"),
}
