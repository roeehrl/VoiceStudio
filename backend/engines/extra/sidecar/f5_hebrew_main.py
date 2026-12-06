"""F5-TTS Hebrew v2 sidecar. Runs in the engine's own venv (see f5_hebrew.py)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# This folder is first on the import path because the script is run by file name.
import hebrew  # noqa: E402
import kit  # noqa: E402

SAMPLE_RATE = 24_000
#: The engine's folder: the venv this runs from lives in it.
HOME = Path(sys.prefix).parent
#: One short piece per call: long batches trip a Metal assertion on Apple GPUs.
MAX_CHARS = 100


def load(progress):
    from f5_tts.infer.utils_infer import load_vocoder  # noqa: PLC0415
    from f5_tts.model import CFM, DiT  # noqa: PLC0415
    from f5_tts.model.utils import get_tokenizer  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415

    device = kit.pick_device()
    vocab_map, vocab_size = get_tokenizer(str(HOME / "model" / "vocab.txt"), "custom")
    # The F5TTS wrapper class cannot load this fine-tune (its card says so);
    # build the v1 Base network directly, with this model's own vocabulary.
    model = CFM(
        transformer=DiT(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4,
                        text_num_embeds=vocab_size, mel_dim=100),
        mel_spec_kwargs=dict(n_fft=1024, hop_length=256, win_length=1024, n_mel_channels=100,
                             target_sample_rate=SAMPLE_RATE, mel_spec_type="vocos"),
        odeint_kwargs=dict(method="euler"),
        vocab_char_map=vocab_map,
    )
    progress(40)
    state = load_file(str(HOME / "model" / "model.safetensors"))
    state = {key.removeprefix("ema_model."): value for key, value in state.items()
             if key not in ("initted", "step")}
    model.load_state_dict(state)
    model = model.to(device).eval()
    progress(80)
    return {"model": model, "vocoder": load_vocoder("vocos", device=device), "device": device}


def synthesize(loaded, msg):
    from f5_tts.infer.utils_infer import infer_process  # noqa: PLC0415

    text = str(msg.get("text") or "").strip()
    reference = msg.get("ref_audio") or None
    ref_text = str(msg.get("ref_text") or "").strip()
    if not reference:
        raise ValueError("F5-TTS Hebrew needs a reference clip.")
    if not ref_text:
        raise ValueError("F5-TTS Hebrew needs the words spoken in the reference clip. "
                         "Add the transcript to the saved voice.")
    home = HOME / "phonikud"
    ref_marked = hebrew.vocalize(ref_text, home, keep_marks=True) + " "
    try:
        speed = min(2.0, max(0.5, float(msg.get("speed") or 1.0)))
    except (TypeError, ValueError):
        speed = 1.0
    waves = []
    for piece in hebrew.sentences(text, MAX_CHARS):
        wav, rate, _ = infer_process(
            reference, ref_marked, hebrew.vocalize(piece, home, keep_marks=True),
            loaded["model"], loaded["vocoder"], mel_spec_type="vocos", nfe_step=32,
            cfg_strength=2.0, speed=speed, device=loaded["device"],
            show_info=lambda *args, **kwargs: None, progress=None,
        )
        if wav is not None:
            waves.append(wav)
    return hebrew.join(waves, SAMPLE_RATE), SAMPLE_RATE


if __name__ == "__main__":
    sys.exit(kit.serve("f5-hebrew", SAMPLE_RATE, load, synthesize))
