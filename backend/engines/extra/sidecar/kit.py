"""The sidecar loop shared by add-on engines. Runs inside the engine's own venv.

An engine's ``*_main.py`` supplies two functions and calls :func:`serve`:

    load(progress) -> model            # once, on the first request
    synthesize(model, msg) -> (wav, sample_rate)

``msg`` is the parent's request: ``text``, ``language``, ``ref_audio`` (a WAV
path or None), ``ref_text``, ``seed``, ``speed``, ``num_step``,
``guidance_scale`` and whatever else the app passed. ``wav`` is mono float
audio in [-1, 1], numpy or torch.

Only the standard library and numpy are needed here, and numpy only at the
moment audio is returned, so the loop itself starts under any interpreter.
"""
from __future__ import annotations

import base64
import contextlib
import json
import os
import struct
import sys
import threading
import traceback

MAX_FRAME_BYTES = 64 * 1024 * 1024  # mirrors services/subprocess_backend.py
HEARTBEAT_S = 5.0


def send(stream, obj: dict) -> None:
    body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    stream.write(struct.pack("!I", len(body)))
    stream.write(body)
    stream.flush()


def recv(stream):
    header = stream.read(4)
    if len(header) < 4:
        return None  # EOF
    (n,) = struct.unpack("!I", header)
    if n > MAX_FRAME_BYTES:
        raise IOError(f"frame too large: {n}")
    body = bytearray()
    while len(body) < n:
        chunk = stream.read(n - len(body))
        if not chunk:
            raise IOError("short read")
        body.extend(chunk)
    return json.loads(bytes(body).decode("utf-8"))


@contextlib.contextmanager
def heartbeating(stdout, stage: str, lock: threading.Lock):
    """Progress frames while a long call runs, so the parent knows we are alive."""
    done = threading.Event()

    def beat() -> None:
        while not done.wait(HEARTBEAT_S):
            with lock:
                with contextlib.suppress(Exception):
                    send(stdout, {"op": "progress", "stage": stage, "percent": 0})

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join(timeout=1.0)


def pick_device() -> str:
    """The device the app chose (OMNIVOICE_DEVICE), else the best one present."""
    wanted = os.environ.get("OMNIVOICE_DEVICE", "").strip().lower()
    if wanted in ("cpu", "mps", "cuda"):
        return wanted
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001 - no torch, or a broken one: the CPU always works
        pass
    return "cpu"


def seed_everything(seed) -> None:
    if seed is None:
        return
    import random  # noqa: PLC0415

    random.seed(int(seed))
    with contextlib.suppress(Exception):
        import numpy as np  # noqa: PLC0415

        np.random.seed(int(seed) % (2**32))
    with contextlib.suppress(Exception):
        import torch  # noqa: PLC0415

        torch.manual_seed(int(seed))


def _mono(wav):
    import numpy as np  # noqa: PLC0415

    if hasattr(wav, "detach"):
        wav = wav.detach().float().cpu().numpy()
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.reshape(-1) if 1 in arr.shape else arr.mean(axis=0 if arr.shape[0] < arr.shape[-1] else -1)
    return np.clip(np.nan_to_num(arr), -1.0, 1.0)


def _resample(arr, source: int, target: int):
    """Linear resampling. Engines declare one rate; this only covers a surprise."""
    import numpy as np  # noqa: PLC0415

    if source == target or arr.size == 0:
        return arr
    n = max(1, int(round(arr.shape[0] * target / source)))
    return np.interp(np.linspace(0, arr.shape[0] - 1, n), np.arange(arr.shape[0]), arr).astype(np.float32)


def serve(engine_id: str, sample_rate: int, load, synthesize) -> int:
    stdin = sys.stdin.buffer
    # Frames go down a private copy of fd 1; fd 1 itself is pointed at stderr so
    # library prints (tqdm, native logs) can never corrupt the frame stream.
    frame_fd = os.dup(1)
    os.dup2(2, 1)
    stdout = os.fdopen(frame_fd, "wb")
    lock = threading.Lock()
    model = None

    def reply(obj: dict) -> None:
        with lock:
            send(stdout, obj)

    reply({"op": "ready", "engine": engine_id, "sample_rate": sample_rate})
    while True:
        try:
            msg = recv(stdin)
        except Exception as exc:  # noqa: BLE001
            reply({"op": "error", "stage": "recv", "message": f"{type(exc).__name__}: {exc}"})
            return 1
        if msg is None:
            return 0
        op = msg.get("op") if isinstance(msg, dict) else None
        try:
            if op == "ping":
                reply({"op": "pong"})
            elif op == "shutdown":
                return 0
            elif op == "synthesize":
                if model is None:
                    reply({"op": "progress", "stage": "loading_model", "percent": 0})
                    with heartbeating(stdout, "loading_model", lock):
                        model = load(lambda pct: reply(
                            {"op": "progress", "stage": "loading_model", "percent": int(pct)}))
                seed_everything(msg.get("seed"))
                with heartbeating(stdout, "generating", lock):
                    wav, rate = synthesize(model, msg)
                arr = _resample(_mono(wav), int(rate), sample_rate)
                fmt = msg.get("audio_format", "s16le")
                pcm = arr.astype("<f4").tobytes() if fmt == "f32le" else (arr * 32767.0).astype("<i2").tobytes()
                reply({
                    "op": "audio",
                    "audio_pcm_b64": base64.b64encode(pcm).decode("ascii"),
                    "audio_format": "f32le" if fmt == "f32le" else "s16le",
                    "sample_rate": sample_rate,
                    "n_samples": int(arr.shape[0]),
                })
            else:
                reply({"op": "error", "stage": "dispatch", "message": f"unknown op: {op!r}"})
        except Exception as exc:  # noqa: BLE001 - report and stay up; the parent decides
            reply({
                "op": "error",
                "stage": "synthesize" if op == "synthesize" else "handler",
                "message": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })
