"""Evaluations: the same lines spoken by several candidates, scored against the speaker.

A candidate is an engine as it is (cloning from the reference clip alone) or an
engine with a trained checkpoint. Every candidate reads the same lines with the
same seed and the same reference clip, taken from the dataset's held-out part.
By default the lines are sentences the speaker really said in that held-out
part, so each take can be heard next to the real recording of the same words.

The scores are measurements, not a verdict: an evaluation is for narrowing down
what to listen to.
"""
from __future__ import annotations

import asyncio
import shutil
import time
from pathlib import Path
from typing import Optional

import numpy as np

from services.voice_training import audio, datasets, runtime, scoring, store, voices

MAX_LINES = 12
MAX_LINE_CHARS = 600
MAX_CANDIDATES = 16
_REAL_CLIPS = 16


def base(eval_id: str) -> Path:
    return store.section("evals") / store.safe_id(eval_id)


def _doc_path(eval_id: str) -> Path:
    return base(eval_id) / "eval.json"


def job_key(eval_id: str) -> str:
    return f"eval:{eval_id}"


def load(eval_id: str) -> dict:
    doc = store.read_json(_doc_path(eval_id))
    if not doc:
        raise KeyError(eval_id)
    doc["state"] = runtime.settle(doc.get("state"), job_key(eval_id))
    return doc


def list_all() -> list[dict]:
    out = []
    for child in store.section("evals").iterdir():
        if (child / "eval.json").is_file():
            try:
                doc = load(child.name)
            except (KeyError, ValueError):
                continue
            out.append({k: v for k, v in doc.items() if k != "takes"})
    out.sort(key=lambda d: d.get("created_at", 0), reverse=True)
    return out


def delete(eval_id: str) -> None:
    if runtime.is_active(job_key(eval_id)):
        raise RuntimeError("Stop the evaluation before deleting it.")
    shutil.rmtree(base(eval_id), ignore_errors=True)


def take_path(eval_id: str, name: str) -> Path:
    path = base(eval_id) / "takes" / store.safe_name(name)
    if not path.is_file():
        raise KeyError(name)
    return path


def _default_lines(dataset_id: str, count: int) -> list[dict]:
    """Held-out sentences, longest first within reason, spread over the recording."""
    held = [r for r in datasets.clips(dataset_id) if r.get("role") == "holdout" and r["duration"] >= 5.0]
    held.sort(key=lambda r: (r["file"], r["start"]))
    if len(held) > count:
        stride = len(held) / count
        held = [held[int(i * stride)] for i in range(count)]
    return [{"text": r["text"], "real_clip": r["clip"], "real_seconds": r["duration"]} for r in held]


def _clean_candidates(raw: list, dataset: dict) -> list[dict]:
    from services.tts_backend import get_backend_class
    from services.voice_training import runs

    out: list[dict] = []
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        cand: dict = {}
        if item.get("run_id"):
            run = runs.load(str(item["run_id"]))
            path = runs.checkpoint_path(run["id"], str(item.get("checkpoint") or ""))
            from services.voice_training.trainers import get_trainer

            trainer = get_trainer(run["trainer_id"])
            cand.update(
                kind="trained", engine_id=trainer.engine_id, run_id=run["id"], run_name=run["name"],
                checkpoint=str(item["checkpoint"]), engine_args=trainer.adapter(path),
            )
            label = f"{run['name']} · {item['checkpoint']}"
        else:
            engine_id = str(item.get("engine_id") or "")
            cls = get_backend_class(engine_id)  # ValueError for an unknown engine
            cand.update(kind="engine", engine_id=engine_id, engine_args={})
            label = getattr(cls, "display_name", engine_id)
        mode = item.get("conditioning") or "reference"
        if mode not in voices.CONDITIONING or (mode == "none" and cand["kind"] != "trained"):
            raise ValueError(f"Unknown conditioning for {label}: {mode}")
        cand["conditioning"] = mode
        if mode != "reference":
            label += {"transcript": " · with transcript", "none": " · no reference"}[mode]
        cand["label"] = str(item.get("label") or label)[:120]
        cand["id"] = f"c{len(out) + 1:02d}"
        out.append(cand)
    if not out:
        raise ValueError("Choose at least one candidate to evaluate.")
    if len(out) > MAX_CANDIDATES:
        raise ValueError(f"At most {MAX_CANDIDATES} candidates in one evaluation.")
    return out


def create(*, dataset_id: str, name: str, candidates: list, lines: Optional[list] = None,
           line_count: int = 6, num_step: int = 16, guidance_scale: float = 2.0, seed: int = 42) -> dict:
    dataset = datasets.load(dataset_id)
    if not dataset.get("stats") or dataset["state"].get("status") != "done":
        raise ValueError("Prepare the dataset first.")
    if datasets.reference(dataset_id) is None:
        raise ValueError("The dataset has no reference clip. Prepare it again with a held-out recording.")
    texts: list[dict] = []
    for line in lines or []:
        text = " ".join(str(line.get("text") if isinstance(line, dict) else line or "").split())
        if text:
            texts.append({"text": text[:MAX_LINE_CHARS], "real_clip": None})
    if not texts:
        texts = _default_lines(dataset_id, min(max(int(line_count), 1), MAX_LINES))
    if not texts:
        raise ValueError("The dataset has no held-out sentences to read. Type the lines to evaluate with.")
    eval_id = store.new_id("ev")
    doc = {
        "id": eval_id,
        "name": (name or "").strip()[:120] or f"{dataset['name']} · {time.strftime('%Y-%m-%d %H:%M')}",
        "dataset_id": dataset_id,
        "dataset_name": dataset["name"],
        "language": dataset.get("language"),
        "lines": texts[:MAX_LINES],
        "candidates": _clean_candidates(candidates, dataset),
        "settings": {"num_step": int(min(max(num_step, 1), 64)), "guidance_scale": float(guidance_scale),
                     "seed": int(seed)},
        "created_at": store.now(),
        "state": {"status": "ready"},
        "real": None,
        "takes": [],
        "summary": [],
    }
    (base(eval_id) / "takes").mkdir(parents=True, exist_ok=True)
    store.write_json(_doc_path(eval_id), doc)
    return doc


def _check_licences(doc: dict) -> None:
    """Refuse to start while a candidate's model licence is not accepted.

    Raised here, before any take, so the app shows its licence dialog once
    instead of every take failing with the same message.
    """
    from services.model_acceptance import ModelLicenceNotAccepted
    from services.tts_backend import ensure_engine_licence, get_backend_class

    missing: dict[str, dict] = {}
    for cand in doc.get("candidates") or []:
        try:
            ensure_engine_licence(get_backend_class(cand["engine_id"]))
        except ModelLicenceNotAccepted as exc:
            if not exc.models:
                raise
            missing.update({m["repo_id"]: m for m in exc.models})
        except (KeyError, ValueError):
            continue  # an engine that has gone missing fails its own takes, with its own message
    if missing:
        raise ModelLicenceNotAccepted(list(missing.values()))


def start(eval_id: str, studio: runtime.Studio) -> dict:
    from services.voice_training import runs

    if runs.active():
        raise RuntimeError("A training run is using the machine. Wait for it, or stop it.")
    doc = load(eval_id)
    _check_licences(doc)

    async def work(job: runtime.Job) -> None:
        await _evaluate(eval_id, job, studio)

    runtime.start(job_key(eval_id), _doc_path(eval_id), work)
    return load(eval_id)


async def _render(cand: dict, text: str, *, language, reference: dict, settings: dict,
                  dataset_id: str = ""):
    """One take straight from the engine: no mastering, no history entry."""
    from api.routers.openai_compat import _resolve_engine
    from services.engine_memory import evict_other_tts_engines
    from services.model_manager import generate_timeout_s, run_on_gpu_pool_guarded
    from services.tts_backend import engine_in_use, seed_engine_call

    backend = _resolve_engine(cand["engine_id"])
    await evict_other_tts_engines(cand["engine_id"])
    mode = cand["conditioning"]
    # An engine that only takes a short reference gets one cut at a sentence end.
    limit = getattr(backend, "max_ref_seconds", None)
    if limit and reference["seconds"] > limit:
        reference = await asyncio.to_thread(datasets.reference, dataset_id, float(limit)) or reference
    # Some engines cannot clone without the words of the reference clip.
    needs_text = mode == "transcript" or getattr(backend, "requires_ref_text", False)
    kwargs = {
        "language": language,
        "ref_audio": None if mode == "none" else reference["path"],
        "ref_text": reference["text"] if needs_text and mode != "none" else None,
        "instruct": None,
        "num_step": settings["num_step"],
        "guidance_scale": settings["guidance_scale"],
        "speed": 1.0,
    }
    if getattr(backend, "supports_trained_voices", False):
        # Always say which checkpoint (or none), so a profile's own trained voice
        # can never slip into a candidate that is meant to be the plain engine.
        kwargs["adapter_path"] = None
    kwargs.update(cand.get("engine_args") or {})

    def generate():
        with engine_in_use(backend, yield_to_native=True):
            wav = backend.generate(text, **{**kwargs, **seed_engine_call(settings["seed"], backend)})
            return wav, backend.sample_rate

    started = time.time()
    wav, sr = await run_on_gpu_pool_guarded(
        generate, what="Voice evaluation", timeout=generate_timeout_s(text, engine=backend))
    identity = getattr(backend, "built_identity", None)
    try:
        # Engines that host several models say which one actually spoke.
        cand["model"] = str(identity() or "") or None if callable(identity) else None
    except Exception:  # noqa: BLE001 - a label detail, never worth failing a take
        cand["model"] = None
    if hasattr(wav, "detach"):
        wav = wav.detach().cpu().float().numpy()
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.reshape(-1) if 1 in wav.shape else wav.mean(axis=0)
    return audio.trim_silence(wav, int(sr)), int(sr), round(time.time() - started, 2)


def _measure_real(dataset_id: str, use_voice: bool) -> tuple[dict, Optional[np.ndarray]]:
    """What the real speaker measures like, from the held-out clips. Worker thread."""
    held = sorted(datasets.rows_for(dataset_id, "holdout"), key=lambda r: -r["duration"])[:_REAL_CLIPS]
    borrowed = False
    if len(held) < 3:
        # Too little held out to describe the speaker: borrow training clips and say so.
        extra = sorted(datasets.rows_for(dataset_id, "train"), key=lambda r: -r["duration"])
        held += extra[: _REAL_CLIPS - len(held)]
        borrowed = True
    vectors, f0s, ranges, rates = [], [], [], []
    for row in held:
        y, sr = audio.read_mono(row["audio"])
        stats = audio.f0_stats(y, sr)
        if stats["f0_hz"]:
            f0s.append(stats["f0_hz"])
            ranges.append(stats["f0_range_st"])
        rates.append(scoring.chars_per_second(row["text"], len(y) / sr))
        if use_voice:
            vectors.append(scoring.SpeakerScorer.embed(y, sr))
    real = {
        "clips": len(held),
        "seconds": round(sum(r["duration"] for r in held), 1),
        "includes_training_clips": borrowed,
        "f0_hz": round(float(np.median(f0s)), 1) if f0s else None,
        "f0_range_st": round(float(np.median(ranges)), 1) if ranges else None,
        "cps": round(float(np.median(rates)), 1) if rates else None,
        "voice": scoring.self_similarity(vectors) if use_voice else None,
    }
    return real, scoring.centroid(vectors) if use_voice else None


def _measure_take(path: Path, text: str, use_voice: bool) -> tuple[dict, Optional[np.ndarray]]:
    y, sr = audio.read_mono(path)
    out = scoring.delivery(y, sr)
    out["cps"] = scoring.chars_per_second(text, out["seconds"])
    return out, scoring.SpeakerScorer.embed(y, sr) if use_voice else None


async def _evaluate(eval_id: str, job: runtime.Job, studio: runtime.Studio) -> None:
    doc = load(eval_id)
    folder = base(eval_id)
    reference = datasets.reference(doc["dataset_id"])
    if reference is None:
        raise ValueError("The dataset's reference clip is missing. Prepare the dataset again.")
    use_voice, voice_note = scoring.SpeakerScorer.available()
    lines, cands, settings = doc["lines"], doc["candidates"], doc["settings"]
    done = {(t["candidate"], t["line"]): t for t in doc.get("takes") or [] if not t.get("error")}
    takes: list[dict] = list(done.values())
    total = len(lines) * len(cands) + 1

    def save(**extra) -> None:
        fresh = store.read_json(_doc_path(eval_id)) or doc
        fresh.update(takes=takes, candidates=cands, **extra)
        store.write_json(_doc_path(eval_id), fresh)

    job.progress("measure_speaker", 0, total, "")
    real, real_vec = await asyncio.to_thread(_measure_real, doc["dataset_id"], use_voice)
    real["voice_note"] = None if use_voice else voice_note
    save(real=real, reference={k: reference[k] for k in ("file", "start", "end", "seconds", "text")})

    vectors: dict[str, list] = {c["id"]: [] for c in cands}
    n = 0
    for cand in cands:
        for index, line in enumerate(lines):
            n += 1
            job.progress("render", n, total, f"{cand['label']} · {index + 1}/{len(lines)}")
            name = f"{cand['id']}_{index + 1:02d}.wav"
            take = done.get((cand["id"], index))
            if take is None:
                take = {"candidate": cand["id"], "line": index, "file": name}
                try:
                    wav, sr, spent = await _render(
                        cand, line["text"], language=doc.get("language"), reference=reference, settings=settings,
                        dataset_id=doc["dataset_id"])
                    await asyncio.to_thread(audio.write_wav, folder / "takes" / name, wav, sr)
                    take.update(sample_rate=sr, render_seconds=spent)
                    heard = await studio.transcribe(folder / "takes" / name, doc.get("language"))
                    take["heard"] = str(heard.get("text") or "").strip()
                    take["match"] = scoring.text_match(line["text"], take["heard"])
                except runtime.Cancelled:
                    raise
                except Exception as exc:  # noqa: BLE001 - one failed take must not end the evaluation
                    runtime.logger.warning("evaluation take failed: %s", exc, exc_info=True)
                    take["error"] = runtime._plain(exc)
                takes.append(take)
            if not take.get("error"):
                stats, vec = await asyncio.to_thread(
                    _measure_take, folder / "takes" / name, line["text"], use_voice)
                take.update(stats)
                take["voice"] = scoring.cosine(vec, real_vec)
                if vec is not None:
                    vectors[cand["id"]].append(vec)
            save()

    summary = []
    for cand in cands:
        mine = [t for t in takes if t["candidate"] == cand["id"] and not t.get("error")]
        failed = [t for t in takes if t["candidate"] == cand["id"] and t.get("error")]

        def mean(key: str, digits: int = 3):
            values = [t[key] for t in mine if t.get(key) is not None]
            return round(float(np.mean(values)), digits) if values else None

        audio_s = sum(t["seconds"] for t in mine)
        summary.append({
            "candidate": cand["id"],
            "takes": len(mine),
            "failed": len(failed),
            "error": failed[0]["error"] if failed and not mine else None,
            # All of a candidate's takes as one voice, against the real speaker.
            "voice": scoring.cosine(scoring.centroid(vectors[cand["id"]]), real_vec),
            "voice_per_take": mean("voice"),
            "match": mean("match"),
            "f0_hz": mean("f0_hz", 1),
            "f0_range_st": mean("f0_range_st", 1),
            "cps": mean("cps", 1),
            "long_pauses": sum(t.get("long_pauses", 0) for t in mine),
            "longest_pause_s": max((t.get("longest_pause_s", 0.0) for t in mine), default=0.0),
            "speed": round(sum(t["render_seconds"] for t in mine) / audio_s, 2) if audio_s else None,
        })
    save(summary=summary)
    scoring.SpeakerScorer.unload()
