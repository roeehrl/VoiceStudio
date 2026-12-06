"""Training datasets: one speaker's recordings, cut into clean, checked clips.

Preparing a dataset does four things, in this order:

1. transcribe  recordings that came without a timed transcript go through the
               studio's selected ASR engine
2. cut         neighbouring transcript segments are joined into clips of a few
               seconds, cut at the quietest nearby moment
3. check       every clip is measured (noise floor, dynamic range, speaking
               rate) and, unless turned off, transcribed again on its own; a clip
               whose audio and text disagree is left out
4. split       a held-out part is set aside and never trained on: one stretch of
               it becomes the reference clip, the rest is what trained voices
               are scored against
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import shutil
from pathlib import Path
from typing import Optional

import numpy as np

from services.voice_training import audio, runtime, scoring, store

AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".mp4", ".webm", ".mov", ".aiff", ".aif"}
TRANSCRIPT_SUFFIXES = {".json", ".srt", ".vtt"}
CONSENT_BASES = ("own_voice", "speaker_permission")

DEFAULT_OPTIONS = {
    "min_clip_s": 3.0,
    "max_clip_s": 14.0,
    "max_gap_s": 0.8,
    "verify_text": True,
    "min_text_match": 0.9,
    "max_floor_db": -42.0,
    "min_range_db": 30.0,
    "holdout_files": [],
    "reference": None,  # {"file", "start", "end"} to choose the reference stretch by hand
    "val_clips": 12,
    "seed": 7,
}
_REFERENCE_MAX_S = 28.0
_REFERENCE_MIN_S = 3.0


def base(dataset_id: str) -> Path:
    return store.section("datasets") / store.safe_id(dataset_id)


def _doc_path(dataset_id: str) -> Path:
    return base(dataset_id) / "dataset.json"


def job_key(dataset_id: str) -> str:
    return f"dataset:{dataset_id}"


def load(dataset_id: str) -> dict:
    doc = store.read_json(_doc_path(dataset_id))
    if not doc:
        raise KeyError(dataset_id)
    doc["state"] = runtime.settle(doc.get("state"), job_key(dataset_id))
    return doc


def list_all() -> list[dict]:
    out = []
    for child in sorted(store.section("datasets").iterdir()):
        if (child / "dataset.json").is_file():
            try:
                out.append(load(child.name))
            except (KeyError, ValueError):
                continue
    out.sort(key=lambda d: d.get("created_at", 0), reverse=True)
    return out


def create(*, name: str, language: str, speaker: str, consent_basis: str,
           profile_id: Optional[str] = None) -> dict:
    name = (name or "").strip()
    if not name:
        raise ValueError("A dataset needs a name.")
    if consent_basis not in CONSENT_BASES:
        raise ValueError("Say whose voice this is: your own, or one you have the speaker's permission to train.")
    dataset_id = store.new_id("ds")
    doc = {
        "id": dataset_id,
        "name": name[:120],
        "language": (language or "").strip().lower()[:16] or None,
        "speaker": (speaker or "").strip()[:120],
        "profile_id": profile_id or None,
        "consent": {"basis": consent_basis, "attested_at": store.now()},
        "created_at": store.now(),
        "files": [],
        "options": dict(DEFAULT_OPTIONS),
        "state": {"status": "empty"},
        "stats": None,
        "reference": None,
    }
    for sub in ("source", "transcripts", "clips"):
        (base(dataset_id) / sub).mkdir(parents=True, exist_ok=True)
    store.write_json(_doc_path(dataset_id), doc)
    return doc


def delete(dataset_id: str) -> None:
    if runtime.is_active(job_key(dataset_id)):
        raise RuntimeError("This dataset is being prepared. Stop that first.")
    shutil.rmtree(base(dataset_id), ignore_errors=True)


def _save(doc: dict) -> None:
    store.write_json(_doc_path(doc["id"]), doc)


# -- files ------------------------------------------------------------------

def classify(filename: str) -> str:
    suffix = Path(filename or "").suffix.lower()
    if suffix in AUDIO_SUFFIXES:
        return "audio"
    if suffix in TRANSCRIPT_SUFFIXES:
        return "transcript"
    raise ValueError(
        f"{filename}: not a supported file. Add audio (wav, flac, mp3, m4a, ogg) and, "
        "optionally, a timed transcript with the same name (.json, .srt or .vtt)."
    )


def incoming_path(dataset_id: str, filename: str) -> Path:
    """Where an upload is written before it is registered."""
    folder = base(dataset_id) / "incoming"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{store.new_id('up')}{Path(filename or '').suffix.lower()}"


def register_file(dataset_id: str, filename: str, uploaded: Path) -> dict:
    """Take an uploaded file into the dataset. Returns the dataset's file entry."""
    doc = load(dataset_id)
    kind = classify(filename)
    stem = Path(store.safe_name(filename)).stem
    folder = base(dataset_id)
    try:
        if kind == "transcript":
            segments = parse_transcript(uploaded)
            store.write_json(folder / "transcripts" / f"{stem}.json",
                             {"source": "upload", "segments": segments})
            entry = _entry(doc, stem)
            if entry:
                entry.update(transcript="upload", segments=len(segments))
        else:
            y, sr = audio.read_mono(uploaded)
            if len(y) < sr:
                raise ValueError(f"{filename}: shorter than a second.")
            target = folder / "source" / f"{stem}.wav"
            if uploaded.suffix.lower() == ".wav":
                shutil.move(str(uploaded), target)
            else:
                audio.write_wav(target, y, sr)
            entry = _entry(doc, stem)
            if entry is None:
                entry = {"stem": stem}
                doc["files"].append(entry)
            existing = store.read_json(folder / "transcripts" / f"{stem}.json", {})
            entry.update(
                name=store.safe_name(filename), audio=f"source/{stem}.wav",
                seconds=round(len(y) / sr, 2), sample_rate=sr,
                transcript=existing.get("source"), segments=len(existing.get("segments") or []),
            )
    finally:
        uploaded.unlink(missing_ok=True)
    doc["files"].sort(key=lambda f: f["stem"])
    if doc["state"].get("status") in ("empty", "done"):
        doc["state"] = {"status": "changed" if doc.get("stats") else "new"}
    _save(doc)
    return entry or {"stem": stem, "pending_transcript": True}


def remove_file(dataset_id: str, stem: str) -> None:
    doc = load(dataset_id)
    stem = store.safe_name(stem)
    doc["files"] = [f for f in doc["files"] if f["stem"] != stem]
    folder = base(dataset_id)
    (folder / "source" / f"{stem}.wav").unlink(missing_ok=True)
    (folder / "transcripts" / f"{stem}.json").unlink(missing_ok=True)
    doc["state"] = {"status": "changed" if doc.get("stats") else ("new" if doc["files"] else "empty")}
    _save(doc)


def _entry(doc: dict, stem: str) -> Optional[dict]:
    return next((f for f in doc["files"] if f["stem"] == stem), None)


_TIME_RE = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})\s*-->\s*(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")


def parse_transcript(path: Path) -> list[dict]:
    """Timed segments from a .json, .srt or .vtt file: [{"start", "end", "text"}]."""
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    segments: list[dict] = []
    if path.suffix.lower() == ".json":
        try:
            data = json.loads(raw)
        except ValueError:
            raise ValueError("The transcript is not valid JSON.") from None
        items = data.get("segments") if isinstance(data, dict) else data
        if not isinstance(items, list):
            raise ValueError('The transcript JSON needs a list of segments (or {"segments": [...]}).')
        for item in items:
            if not isinstance(item, dict):
                continue
            start = _first(item, "start", "startSec", "start_time", "from")
            end = _first(item, "end", "endSec", "end_time", "to")
            text = str(item.get("text") or "").strip()
            if start is None or end is None or not text:
                continue
            segments.append({"start": float(start), "end": float(end), "text": text})
    else:
        for block in re.split(r"\n\s*\n", raw.replace("\r\n", "\n")):
            m = _TIME_RE.search(block)
            if not m:
                continue
            g = [int(x) if x else 0 for x in m.groups()]
            start = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 10 ** len(m.group(4))
            end = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 10 ** len(m.group(8))
            text = " ".join(line.strip() for line in block[m.end():].splitlines() if line.strip())
            text = re.sub(r"<[^>]+>", "", text).strip()
            if text:
                segments.append({"start": start, "end": end, "text": text})
    segments = [s for s in segments if s["end"] > s["start"] >= 0]
    segments.sort(key=lambda s: s["start"])
    if not segments:
        raise ValueError("The transcript has no timed lines. Each line needs a start, an end and text.")
    return segments


def _first(item: dict, *keys):
    for key in keys:
        value = item.get(key)
        if isinstance(value, (int, float)):
            return value
    return None


# -- preparation ------------------------------------------------------------

def clean_options(raw: Optional[dict], previous: Optional[dict] = None) -> dict:
    out = dict(DEFAULT_OPTIONS)
    out.update({k: v for k, v in (previous or {}).items() if k in DEFAULT_OPTIONS})
    raw = raw or {}
    for key in ("min_clip_s", "max_clip_s", "max_gap_s", "min_text_match", "max_floor_db", "min_range_db"):
        if isinstance(raw.get(key), (int, float)):
            out[key] = float(raw[key])
    for key in ("val_clips", "seed"):
        if isinstance(raw.get(key), (int, float)):
            out[key] = int(raw[key])
    if "verify_text" in raw:
        out["verify_text"] = bool(raw["verify_text"])
    if isinstance(raw.get("holdout_files"), list):
        out["holdout_files"] = [store.safe_name(str(s)) for s in raw["holdout_files"]][:50]
    if "reference" in raw:
        ref = raw["reference"]
        if isinstance(ref, dict) and ref.get("file") and isinstance(ref.get("start"), (int, float)) \
                and isinstance(ref.get("end"), (int, float)) and ref["end"] > ref["start"]:
            out["reference"] = {"file": store.safe_name(str(ref["file"])),
                                "start": float(ref["start"]), "end": float(ref["end"])}
        else:
            out["reference"] = None
    out["min_clip_s"] = min(max(out["min_clip_s"], 1.0), 10.0)
    out["max_clip_s"] = min(max(out["max_clip_s"], out["min_clip_s"] + 1.0), 30.0)
    out["val_clips"] = min(max(out["val_clips"], 0), 200)
    return out


def start_prepare(dataset_id: str, options: Optional[dict], studio: runtime.Studio) -> dict:
    doc = load(dataset_id)
    if not doc["files"]:
        raise ValueError("Add recordings first.")
    doc["options"] = clean_options(options, doc.get("options"))
    _save(doc)

    async def work(job: runtime.Job) -> None:
        await _prepare(dataset_id, job, studio)

    runtime.start(job_key(dataset_id), _doc_path(dataset_id), work)
    return load(dataset_id)


def _group(segments: list[dict], max_gap: float, max_len: float) -> list[list[dict]]:
    groups: list[list[dict]] = []
    cur: list[dict] = []
    for seg in segments:
        if cur and (seg["start"] - cur[-1]["end"] > max_gap or seg["end"] - cur[0]["start"] > max_len):
            groups.append(cur)
            cur = []
        cur.append(seg)
    if cur:
        groups.append(cur)
    return groups


def _cut_file(folder: Path, entry: dict, segments: list[dict], opts: dict,
              skip: Optional[tuple[float, float]]) -> list[dict]:
    """Cut one recording into clips and measure each. Runs in a worker thread."""
    y, sr = audio.read_mono(folder / entry["audio"])
    total = len(y) / sr
    db = audio.frame_db(y, sr)
    rows = []
    for index, group in enumerate(_group(segments, opts["max_gap_s"], opts["max_clip_s"])):
        a = audio.quietest(db, group[0]["start"], -0.25, 0.08, total)
        b = audio.quietest(db, group[-1]["end"], -0.08, 0.30, total)
        dur = b - a
        if dur < opts["min_clip_s"] or dur > opts["max_clip_s"] + 1.0:
            continue
        if skip and a < skip[1] + 0.2 and b > skip[0] - 0.2:
            continue  # overlaps the reference stretch
        clip = y[int(a * sr): int(b * sr)]
        text = " ".join(s["text"].strip() for s in group)
        name = f"{entry['stem']}_{index:04d}.wav"
        audio.write_wav(folder / "clips" / name, clip, sr)
        rows.append({
            "clip": name, "file": entry["stem"], "start": round(a, 2), "end": round(b, 2),
            "duration": round(dur, 2), "text": text, **audio.clip_levels(clip, sr),
            "cps": scoring.chars_per_second(text, dur),
        })
    return rows


def _pick_reference(folder: Path, entry: dict, segments: list[dict],
                    window: Optional[dict]) -> Optional[dict]:
    """Write reference.wav from the held-out recording; returns its description."""
    y, sr = audio.read_mono(folder / entry["audio"])
    total = len(y) / sr
    db = audio.frame_db(y, sr)
    if window:
        start, end = max(0.0, window["start"]), min(total, window["end"])
        chosen = [s for s in segments if start <= (s["start"] + s["end"]) / 2 <= end]
    else:
        best: list[dict] = []
        for i in range(len(segments)):
            run = [segments[i]]
            for seg in segments[i + 1:]:
                if seg["start"] - run[-1]["end"] > 1.0 or seg["end"] - run[0]["start"] > _REFERENCE_MAX_S:
                    break
                run.append(seg)
            if run[-1]["end"] - run[0]["start"] > (best[-1]["end"] - best[0]["start"] if best else 0):
                best = run
        chosen = best
        if not chosen or chosen[-1]["end"] - chosen[0]["start"] < _REFERENCE_MIN_S:
            return None
        start = audio.quietest(db, chosen[0]["start"], -0.25, 0.08, total)
        end = audio.quietest(db, chosen[-1]["end"], -0.08, 0.30, total)
    if end - start < 2.0:
        return None
    audio.write_wav(folder / "reference.wav", y[int(start * sr): int(end * sr)], sr)
    return {
        "audio": "reference.wav", "file": entry["stem"], "start": round(start, 2), "end": round(end, 2),
        "seconds": round(end - start, 2), "text": " ".join(s["text"].strip() for s in chosen),
        # Where each sentence ends inside reference.wav, so an engine that takes
        # only a short reference gets a cut at a sentence end with matching text.
        "parts": [{"end": round(min(end, s["end"]) - start, 2), "text": s["text"].strip()} for s in chosen],
    }


async def _prepare(dataset_id: str, job: runtime.Job, studio: runtime.Studio) -> None:
    doc = load(dataset_id)
    folder, opts, language = base(dataset_id), doc["options"], doc.get("language")
    files = doc["files"]

    # 1. transcripts
    transcripts: dict[str, list[dict]] = {}
    for i, entry in enumerate(files):
        job.progress("transcribe", i, len(files), entry["name"])
        path = folder / "transcripts" / f"{entry['stem']}.json"
        stored = store.read_json(path, {})
        if not stored.get("segments"):
            result = await studio.transcribe(folder / entry["audio"], language, timestamps=True)
            segments = [
                {"start": float(s["start"]), "end": float(s["end"]), "text": str(s.get("text") or "").strip()}
                for s in result.get("segments") or []
                if isinstance(s.get("start"), (int, float)) and isinstance(s.get("end"), (int, float))
                and str(s.get("text") or "").strip() and s["end"] > s["start"]
            ]
            stored = {"source": "asr", "engine": result.get("engine"), "segments": segments}
            store.write_json(path, stored)
        entry.update(transcript=stored.get("source"), segments=len(stored["segments"]))
        transcripts[entry["stem"]] = stored["segments"]
    _merge_files(dataset_id, files)

    # 2. held-out recordings and the reference stretch
    stems = [f["stem"] for f in files]
    wanted = {Path(name).stem for name in opts["holdout_files"]}
    holdout = [s for s in stems if s in wanted]
    if not holdout and len(stems) >= 3:
        holdout = [stems[0]]
    window = opts.get("reference")
    reference = None
    ref_stem = Path(window["file"]).stem if window else (holdout[0] if holdout else None)
    if ref_stem in stems:
        if ref_stem not in holdout:
            holdout.append(ref_stem)
        reference = await asyncio.to_thread(
            _pick_reference, folder, _entry(doc, ref_stem), transcripts[ref_stem], window)

    # 3. cut and measure
    shutil.rmtree(folder / "clips", ignore_errors=True)
    (folder / "clips").mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for i, entry in enumerate(files):
        job.progress("cut", i, len(files), entry["name"])
        skip = (reference["start"], reference["end"]) if reference and reference["file"] == entry["stem"] else None
        rows += await asyncio.to_thread(_cut_file, folder, entry, transcripts[entry["stem"]], opts, skip)
    if not rows:
        raise ValueError(
            "No clips could be cut. The transcripts need timed lines that join into "
            f"stretches of {opts['min_clip_s']:.0f} to {opts['max_clip_s']:.0f} seconds."
        )

    # 4. hear each clip back
    previous = {(r["clip"], r["start"], r["end"], r["text"]): r
                for r in store.read_jsonl(folder / "clips.jsonl") if r.get("match") is not None}
    if opts["verify_text"]:
        for i, row in enumerate(rows):
            old = previous.get((row["clip"], row["start"], row["end"], row["text"]))
            if old:
                row["heard"], row["match"] = old.get("heard", ""), old["match"]
                continue
            job.progress("check", i, len(rows), f"{i + 1} / {len(rows)}")
            result = await studio.transcribe(folder / "clips" / row["clip"], language)
            row["heard"] = str(result.get("text") or "").strip()
            row["match"] = scoring.text_match(row["text"], row["heard"])
            if i % 25 == 0:
                store.write_jsonl(folder / "clips.jsonl", rows)

    # 5. keep or drop, then split
    job.progress("split", 0, 1)
    rates = [r["cps"] for r in rows if r["cps"] > 0]
    typical = float(np.median(rates)) if rates else 0.0
    for row in rows:
        why = []
        if row.get("match") is not None and row["match"] < opts["min_text_match"]:
            why.append("text_mismatch")
        if row["floor_db"] > opts["max_floor_db"]:
            why.append("noise_floor")
        if row["range_db"] < opts["min_range_db"]:
            why.append("dynamic_range")
        if typical and not (typical * 0.55 <= row["cps"] <= typical * 1.6):
            why.append("speaking_rate")
        if row["peak"] >= 0.999:
            why.append("clipping")
        row["dropped"] = why
    kept = [r for r in rows if not r["dropped"]]
    rng = random.Random(opts["seed"])
    if holdout:
        held = [r for r in kept if r["file"] in holdout]
    else:
        pool = sorted(kept, key=lambda r: r["clip"])
        rng.shuffle(pool)
        held = pool[: min(12, max(3, len(pool) // 10))] if len(pool) >= 12 else []
        if held and reference is None:
            longest = max(held, key=lambda r: r["duration"])
            shutil.copyfile(folder / "clips" / longest["clip"], folder / "reference.wav")
            reference = {"audio": "reference.wav", "file": longest["file"], "start": longest["start"],
                         "end": longest["end"], "seconds": longest["duration"], "text": longest["text"]}
            held = [r for r in held if r is not longest]
            longest["role"] = "reference"
    held_names = {r["clip"] for r in held}
    rest = sorted((r for r in kept if r["clip"] not in held_names and r.get("role") != "reference"),
                  key=lambda r: r["clip"])
    rng.shuffle(rest)
    n_val = min(opts["val_clips"], len(rest) // 10)
    val_names = {r["clip"] for r in rest[:n_val]}
    for row in rows:
        if row.get("role") == "reference":
            continue
        if row["dropped"]:
            row["role"] = "dropped"
        elif row["clip"] in held_names:
            row["role"] = "holdout"
        elif row["clip"] in val_names:
            row["role"] = "val"
        else:
            row["role"] = "train"
    store.write_jsonl(folder / "clips.jsonl", rows)

    def minutes(role: str) -> float:
        return round(sum(r["duration"] for r in rows if r["role"] == role) / 60, 1)

    reasons: dict[str, int] = {}
    for row in rows:
        for why in row["dropped"]:
            reasons[why] = reasons.get(why, 0) + 1
    doc = load(dataset_id)
    doc["reference"] = reference
    doc["stats"] = {
        "files": len(files),
        "clips": len(rows),
        "minutes": round(sum(r["duration"] for r in rows) / 60, 1),
        "train_clips": sum(r["role"] == "train" for r in rows), "train_minutes": minutes("train"),
        "val_clips": sum(r["role"] == "val" for r in rows),
        "holdout_clips": sum(r["role"] == "holdout" for r in rows), "holdout_minutes": minutes("holdout"),
        "dropped_clips": sum(r["role"] == "dropped" for r in rows),
        "dropped": reasons,
        "holdout_files": holdout,
        "text_checked": bool(opts["verify_text"]),
        "typical_cps": round(typical, 1),
        "prepared_at": store.now(),
    }
    _save(doc)


def _merge_files(dataset_id: str, files: list[dict]) -> None:
    doc = store.read_json(_doc_path(dataset_id), {})
    doc["files"] = files
    store.write_json(_doc_path(dataset_id), doc)


# -- reading a prepared dataset -----------------------------------------------

def clips(dataset_id: str) -> list[dict]:
    return store.read_jsonl(base(dataset_id) / "clips.jsonl")


def rows_for(dataset_id: str, role: str) -> list[dict]:
    """Clips of one role, with absolute paths, as trainers and scorers want them."""
    folder = base(dataset_id) / "clips"
    return [
        {"audio": str(folder / r["clip"]), "text": r["text"], "duration": r["duration"], "file": r["file"]}
        for r in clips(dataset_id) if r.get("role") == role
    ]


def reference(dataset_id: str, max_seconds: Optional[float] = None) -> Optional[dict]:
    """The dataset's reference clip and its text.

    With *max_seconds*, a shorter version for engines that accept only a short
    reference: whole sentences from the start, cut where the last one ends, so
    the audio and the text still say the same thing.
    """
    doc = load(dataset_id)
    ref = doc.get("reference")
    if not ref:
        return None
    folder = base(dataset_id)
    path = folder / ref["audio"]
    if not path.is_file():
        return None
    full = {**ref, "path": str(path)}
    parts = ref.get("parts") or []
    if not max_seconds or ref["seconds"] <= max_seconds or len(parts) < 2:
        return full
    kept = [part for part in parts if part["end"] <= max_seconds] or parts[:1]
    if len(kept) == len(parts):
        return full
    short = folder / f"reference_{int(round(max_seconds * 10))}.wav"
    if not short.is_file() or short.stat().st_mtime < path.stat().st_mtime:
        y, sr = audio.read_mono(path)
        cut = audio.quietest(audio.frame_db(y, sr), kept[-1]["end"], -0.05, 0.25, len(y) / sr)
        audio.write_wav(short, y[: int(cut * sr)], sr)
    y, sr = audio.read_mono(short)
    return {**full, "audio": short.name, "path": str(short), "seconds": round(len(y) / sr, 2),
            "text": " ".join(part["text"] for part in kept), "parts": kept}


def clip_path(dataset_id: str, name: str) -> Path:
    name = store.safe_name(name)
    folder = base(dataset_id)
    path = folder / "reference.wav" if name == "reference.wav" else folder / "clips" / name
    if not path.is_file():
        raise KeyError(name)
    return path
