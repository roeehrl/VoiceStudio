"""Audio measurements for voice training. numpy and soundfile only.

Kept free of model code so cutting and measuring clips costs no memory and the
numbers are the same on every machine.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

FRAME_S = 0.02


def read_mono(path: str | os.PathLike) -> tuple[np.ndarray, int]:
    """Decode any audio file to mono float32. Uses ffmpeg for what soundfile can't read."""
    import soundfile as sf

    try:
        y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:  # noqa: BLE001 - soundfile raises several types for "can't decode"
        y, sr = _read_with_ffmpeg(path)
    else:
        y = y.mean(axis=1)
    return np.ascontiguousarray(y, dtype=np.float32), int(sr)


def _read_with_ffmpeg(path: str | os.PathLike) -> tuple[np.ndarray, int]:
    import soundfile as sf

    from services.ffmpeg_utils import find_ffmpeg

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise ValueError(f"Can't read {os.path.basename(str(path))}: ffmpeg is not installed.")
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "decoded.wav")
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-i", str(path), "-vn", "-ac", "1", "-c:a", "pcm_s16le", out],
            capture_output=True, check=False, timeout=1800,
        )
        if proc.returncode != 0 or not os.path.isfile(out):
            detail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or ["unknown error"]
            raise ValueError(f"Can't read {os.path.basename(str(path))}: {detail[0]}")
        y, sr = sf.read(out, dtype="float32", always_2d=True)
    return y.mean(axis=1), int(sr)


def write_wav(path: str | os.PathLike, y: np.ndarray, sr: int) -> None:
    import soundfile as sf

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(y, -1.0, 1.0), sr, subtype="PCM_16")


def resample(y: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target or len(y) == 0:
        return y
    import torch
    import torchaudio.functional as taf

    out = taf.resample(torch.from_numpy(np.ascontiguousarray(y)).unsqueeze(0), sr, target)
    return out.squeeze(0).numpy()


def frame_db(y: np.ndarray, sr: int, frame_s: float = FRAME_S) -> np.ndarray:
    """RMS level of consecutive frames, in dBFS."""
    n = max(1, int(sr * frame_s))
    k = len(y) // n
    if k == 0:
        return np.zeros(0, dtype=np.float32)
    rms = np.sqrt((y[: k * n].reshape(k, n).astype(np.float64) ** 2).mean(axis=1) + 1e-12)
    return (20 * np.log10(rms)).astype(np.float32)


def quietest(db: np.ndarray, t: float, lo: float, hi: float, total: float,
             frame_s: float = FRAME_S) -> float:
    """Time of the quietest frame in [t+lo, t+hi]: where to cut without clipping a word."""
    a = max(0, int((t + lo) / frame_s))
    b = min(len(db), int((t + hi) / frame_s) + 1)
    if b <= a:
        return float(min(max(t, 0.0), total))
    return float((a + int(np.argmin(db[a:b])) + 0.5) * frame_s)


def clip_levels(y: np.ndarray, sr: int) -> dict:
    """Noise floor, dynamic range, level and peak of one clip."""
    db = frame_db(y, sr)
    if len(db) == 0:
        return {"floor_db": 0.0, "range_db": 0.0, "level_db": -120.0, "peak": 0.0}
    floor, top = np.percentile(db, 5), np.percentile(db, 95)
    return {
        "floor_db": round(float(floor), 1),
        "range_db": round(float(top - floor), 1),
        "level_db": round(float(20 * np.log10(np.sqrt(float((y.astype(np.float64) ** 2).mean())) + 1e-9)), 1),
        "peak": round(float(np.abs(y).max()), 3),
    }


def pauses(y: np.ndarray, sr: int, *, min_s: float = 0.6, below_db: float = 30.0) -> list[float]:
    """Lengths of silences inside the take (not at its edges) of at least *min_s*.

    Silence is a frame more than *below_db* under the take's loud level.
    """
    db = frame_db(y, sr)
    if len(db) < 3:
        return []
    quiet = db < (np.percentile(db, 95) - below_db)
    out: list[float] = []
    run = 0
    started = False
    for is_quiet in quiet:
        if is_quiet:
            run += 1
            continue
        if started and run * FRAME_S >= min_s:
            out.append(round(run * FRAME_S, 2))
        started, run = True, 0
    return out


def longest_pause(y: np.ndarray, sr: int) -> float:
    found = pauses(y, sr, min_s=0.1)
    return max(found) if found else 0.0


def trim_silence(y: np.ndarray, sr: int, *, keep_s: float = 0.15, below_db: float = 35.0) -> np.ndarray:
    """Drop leading and trailing silence, keeping a short margin."""
    db = frame_db(y, sr)
    if len(db) == 0:
        return y
    loud = np.nonzero(db > (np.percentile(db, 95) - below_db))[0]
    if len(loud) == 0:
        return y
    n = int(sr * FRAME_S)
    a = max(0, int(loud[0] * n - keep_s * sr))
    b = min(len(y), int((loud[-1] + 1) * n + keep_s * sr))
    return y[a:b]


def f0_track(y: np.ndarray, sr: int, *, fmin: float = 65.0, fmax: float = 420.0) -> np.ndarray:
    """Pitch of the voiced frames (Hz), by the YIN method on 16 kHz audio."""
    y = resample(y, sr, 16000) if sr != 16000 else y
    sr = 16000
    win, hop = int(0.032 * sr), int(0.010 * sr)
    tmax, tmin = int(sr / fmin), int(sr / fmax)
    span = win + tmax
    if len(y) <= span:
        return np.zeros(0)
    starts = np.arange(0, len(y) - span, hop)
    nfft = 1 << (span + win - 1).bit_length()
    lags = np.arange(1, tmax + 1)
    offsets = np.arange(span)
    found: list[float] = []
    energies: list[float] = []
    for at in range(0, len(starts), 1500):
        idx = starts[at: at + 1500]
        frames = y[idx[:, None] + offsets[None, :]].astype(np.float64)
        head = frames[:, :win]
        corr = np.fft.irfft(np.fft.rfft(frames, nfft) * np.conj(np.fft.rfft(head, nfft)), nfft)[:, : tmax + 1]
        cs = np.concatenate([np.zeros((len(idx), 1)), np.cumsum(frames * frames, axis=1)], axis=1)
        energy = cs[:, win: win + tmax + 1] - cs[:, : tmax + 1]
        diff = energy[:, :1] + energy - 2 * corr
        cmnd = diff[:, 1:] * lags / np.maximum(np.cumsum(diff[:, 1:], axis=1), 1e-12)
        seg = cmnd[:, tmin - 1:]
        below = seg < 0.15
        first = below.argmax(axis=1)
        for row in range(len(idx)):
            energies.append(float(energy[row, 0]))
            if not below[row].any():
                found.append(0.0)
                continue
            j = int(first[row])
            line = seg[row]
            while j + 1 < len(line) and line[j + 1] < line[j]:
                j += 1
            found.append(sr / float(j + tmin))
    f0 = np.asarray(found)
    en = np.asarray(energies)
    if len(en) == 0:
        return np.zeros(0)
    gate = np.percentile(en, 95) * 10 ** (-35 / 10)
    return f0[(f0 > 0) & (en > gate)]


def f0_stats(y: np.ndarray, sr: int) -> dict:
    """Median pitch and how far it moves (10th to 90th percentile, in semitones)."""
    f0 = f0_track(y, sr)
    if len(f0) < 20:
        return {"f0_hz": None, "f0_range_st": None}
    lo, hi = np.percentile(f0, 10), np.percentile(f0, 90)
    return {
        "f0_hz": round(float(np.median(f0)), 1),
        "f0_range_st": round(float(12 * np.log2(hi / lo)), 1),
    }
