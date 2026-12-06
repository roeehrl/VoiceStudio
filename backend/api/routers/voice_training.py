"""Voice training API: datasets, training runs, evaluations and trained voices.

Admin-gated like the rest of the management surface, and reachable from a
remote browser (it is not desktop-only): training is as useful on a headless
server as on a desktop. Nothing here starts heavy work by itself; preparing a
dataset, a training run and an evaluation each begin with their own POST.
"""
from __future__ import annotations

import asyncio
import os
from typing import Optional

from fastapi import APIRouter, Body, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from api.dependencies import require_admin
from services.voice_training import datasets, environment, evaluation, runs, runtime, scoring, voices
from services.voice_training.trainers import get_trainer

router = APIRouter(
    prefix="/training",
    tags=["voice-training"],
    dependencies=[Depends(require_admin)],
)

#: One uploaded recording. Long sessions as WAV are large; this is a ceiling, not a target.
MAX_UPLOAD_BYTES = 2 * 1024 ** 3
_CHUNK = 1024 * 1024


def _guard(fn, *args, **kwargs):
    """Run a service call, turning its plain exceptions into HTTP errors."""
    from services.model_acceptance import ModelLicenceNotAccepted

    try:
        return fn(*args, **kwargs)
    except ModelLicenceNotAccepted:
        raise  # the app's own handler answers 403 with the models, and the client opens the dialog
    except KeyError:
        raise HTTPException(status_code=404, detail="Not found") from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None


async def _guard_async(coro):
    try:
        return await coro
    except KeyError:
        raise HTTPException(status_code=404, detail="Not found") from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None


def _dataset_summary(doc: dict) -> dict:
    return {k: doc.get(k) for k in (
        "id", "name", "language", "speaker", "profile_id", "consent", "created_at",
        "state", "stats", "reference",
    )} | {"files": len(doc.get("files") or []),
          "seconds": round(sum(f.get("seconds") or 0 for f in doc.get("files") or []), 1)}


def _run_summary(doc: dict) -> dict:
    return {k: doc.get(k) for k in (
        "id", "name", "dataset_id", "dataset_name", "language", "trainer_id", "engine_id", "params",
        "plan", "train_clips", "train_minutes", "created_at", "state", "progress", "checkpoints",
    )}


# -- overview -----------------------------------------------------------------

@router.get("/overview")
def overview():
    """Everything the Train voice page shows at a glance."""
    voice_ok, voice_note = scoring.SpeakerScorer.available()
    return {
        "trainers": runs.trainers_info(),
        "engines": _addon_engines(),
        "datasets": [_dataset_summary(d) for d in datasets.list_all()],
        "runs": [_run_summary(r) for r in runs.list_all()],
        "evaluations": evaluation.list_all(),
        "voices": list(voices.all_voices().values()),
        "voice_scoring": {"available": voice_ok, "note": None if voice_ok else voice_note},
        "consent_bases": list(datasets.CONSENT_BASES),
        "conditioning": list(voices.CONDITIONING),
    }


def _addon_engines() -> list[dict]:
    """Cloning engines that are set up on request (engines/extra)."""
    from engines.extra.base import all_recipes

    return [recipe.describe() for recipe in all_recipes()]


@router.post("/engines/{engine_id}/setup")
async def setup_engine(engine_id: str):
    """Download and install an add-on engine into its own environment (several GB)."""
    from engines.extra.base import get_recipe

    recipe = _guard(get_recipe, engine_id)
    _guard(environment.start_setup, recipe)
    return recipe.describe()


@router.post("/engines/{engine_id}/setup/cancel")
def cancel_engine_setup(engine_id: str):
    from engines.extra.base import get_recipe

    _guard(get_recipe, engine_id)
    return {"cancelled": runtime.cancel(environment.setup_key(engine_id))}


@router.post("/trainers/{trainer_id}/setup")
async def setup_trainer(trainer_id: str):
    """Download and install a trainer's own environment (several GB)."""
    _guard(get_trainer, trainer_id)
    return _guard(runs.start_setup, trainer_id)


@router.post("/trainers/{trainer_id}/setup/cancel")
def cancel_setup(trainer_id: str):
    return {"cancelled": runtime.cancel(runs.setup_key(trainer_id))}


# -- datasets -----------------------------------------------------------------

class _DatasetBody(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    language: Optional[str] = Field(None, max_length=16)
    speaker: str = Field("", max_length=120)
    consent_basis: str
    profile_id: Optional[str] = Field(None, max_length=64)


@router.post("/datasets")
def create_dataset(body: _DatasetBody):
    """Create an empty dataset. ``consent_basis`` records whose voice it is."""
    return _guard(
        datasets.create, name=body.name, language=body.language or "", speaker=body.speaker,
        consent_basis=body.consent_basis, profile_id=body.profile_id,
    )


@router.get("/datasets/{dataset_id}")
def get_dataset(dataset_id: str):
    return _guard(datasets.load, dataset_id)


@router.delete("/datasets/{dataset_id}")
def delete_dataset(dataset_id: str):
    _guard(datasets.load, dataset_id)
    _guard(datasets.delete, dataset_id)
    return {"deleted": dataset_id}


@router.post("/datasets/{dataset_id}/files")
async def add_dataset_files(dataset_id: str, files: list[UploadFile] = File(...)):
    """Add recordings, and optionally a timed transcript with the same file name."""
    _guard(datasets.load, dataset_id)
    added, rejected = [], []
    # Audio first, so a transcript in the same request finds its recording.
    ordered = sorted(files, key=lambda f: 0 if _kind(f.filename) == "audio" else 1)
    for upload in ordered:
        name = upload.filename or "file"
        try:
            datasets.classify(name)
            target = datasets.incoming_path(dataset_id, name)
            size = 0
            with open(target, "wb") as out:
                while chunk := await upload.read(_CHUNK):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise ValueError(f"{name}: larger than {MAX_UPLOAD_BYTES // 1024 ** 3} GB.")
                    out.write(chunk)
            added.append(await asyncio.to_thread(datasets.register_file, dataset_id, name, target))
        except ValueError as exc:
            rejected.append({"name": name, "reason": str(exc)})
            try:
                target.unlink(missing_ok=True)  # type: ignore[possibly-undefined]
            except (NameError, OSError):
                pass
    return {"added": added, "rejected": rejected, "dataset": _guard(datasets.load, dataset_id)}


def _kind(filename: Optional[str]) -> str:
    try:
        return datasets.classify(filename or "")
    except ValueError:
        return "other"


@router.delete("/datasets/{dataset_id}/files/{stem}")
def remove_dataset_file(dataset_id: str, stem: str):
    _guard(datasets.remove_file, dataset_id, stem)
    return _guard(datasets.load, dataset_id)


@router.post("/datasets/{dataset_id}/prepare")
async def prepare_dataset(dataset_id: str, request: Request, options: Optional[dict] = Body(None)):
    """Transcribe, cut, check and split the dataset. Runs in the background."""
    return _guard(datasets.start_prepare, dataset_id, options, runtime.Studio(request.app))


@router.post("/datasets/{dataset_id}/cancel")
def cancel_prepare(dataset_id: str):
    return {"cancelled": runtime.cancel(datasets.job_key(dataset_id))}


@router.get("/datasets/{dataset_id}/clips")
def list_clips(dataset_id: str, role: Optional[str] = None, offset: int = 0, limit: int = 100):
    _guard(datasets.load, dataset_id)
    rows = datasets.clips(dataset_id)
    if role:
        rows = [r for r in rows if r.get("role") == role]
    offset, limit = max(0, offset), min(max(1, limit), 500)
    return {"total": len(rows), "clips": rows[offset: offset + limit]}


@router.get("/datasets/{dataset_id}/audio/{name}")
def dataset_audio(dataset_id: str, name: str):
    """One clip, or ``reference.wav``."""
    return FileResponse(_guard(datasets.clip_path, dataset_id, name), media_type="audio/wav")


# -- runs ----------------------------------------------------------------------

class _RunBody(BaseModel):
    dataset_id: str
    trainer_id: str
    name: str = Field("", max_length=120)
    params: Optional[dict] = None
    start: bool = True


@router.post("/runs")
async def create_run(body: _RunBody):
    """Create a training run and, unless ``start`` is false, begin it."""
    doc = _guard(runs.create, dataset_id=body.dataset_id, trainer_id=body.trainer_id,
                 name=body.name, params=body.params)
    if body.start:
        try:
            return await _guard_async(runs.start(doc["id"]))
        except HTTPException:
            runs.delete(doc["id"])
            raise
    return doc


@router.get("/runs/{run_id}")
def get_run(run_id: str):
    return _guard(runs.load, run_id, detail=True)


@router.post("/runs/{run_id}/start")
async def start_run(run_id: str):
    """Start a run, or continue one that was stopped, from its last checkpoint."""
    return await _guard_async(runs.start(run_id))


@router.post("/runs/{run_id}/stop")
def stop_run(run_id: str):
    return _guard(runs.stop, run_id)


@router.delete("/runs/{run_id}")
def delete_run(run_id: str):
    _guard(runs.delete, run_id)
    return {"deleted": run_id}


# -- evaluations -----------------------------------------------------------------

class _EvalBody(BaseModel):
    dataset_id: str
    name: str = Field("", max_length=120)
    candidates: list[dict]
    lines: Optional[list] = None
    line_count: int = Field(6, ge=1, le=evaluation.MAX_LINES)
    num_step: int = Field(16, ge=1, le=64)
    guidance_scale: float = Field(2.0, ge=0.0, le=10.0)
    seed: int = 42
    start: bool = True


@router.post("/evaluations")
async def create_evaluation(body: _EvalBody, request: Request):
    """Create an evaluation and, unless ``start`` is false, begin it."""
    # async on purpose, here and in start_evaluation: starting the job needs the server's event loop.
    doc = _guard(
        evaluation.create, dataset_id=body.dataset_id, name=body.name, candidates=body.candidates,
        lines=body.lines, line_count=body.line_count, num_step=body.num_step,
        guidance_scale=body.guidance_scale, seed=body.seed,
    )
    if body.start:
        try:
            return _guard(evaluation.start, doc["id"], runtime.Studio(request.app))
        except Exception:
            evaluation.delete(doc["id"])
            raise
    return doc


@router.get("/evaluations/{eval_id}")
def get_evaluation(eval_id: str):
    return _guard(evaluation.load, eval_id)


@router.post("/evaluations/{eval_id}/start")
async def start_evaluation(eval_id: str, request: Request):
    """Start an evaluation, or continue one: finished takes are kept."""
    return _guard(evaluation.start, eval_id, runtime.Studio(request.app))


@router.post("/evaluations/{eval_id}/cancel")
def cancel_evaluation(eval_id: str):
    return {"cancelled": runtime.cancel(evaluation.job_key(eval_id))}


@router.delete("/evaluations/{eval_id}")
def delete_evaluation(eval_id: str):
    _guard(evaluation.load, eval_id)
    _guard(evaluation.delete, eval_id)
    return {"deleted": eval_id}


@router.get("/evaluations/{eval_id}/audio/{name}")
def evaluation_audio(eval_id: str, name: str):
    return FileResponse(_guard(evaluation.take_path, eval_id, name), media_type="audio/wav")


# -- trained voices ---------------------------------------------------------------

class _VoiceBody(BaseModel):
    run_id: str
    checkpoint: str
    conditioning: str = "reference"
    #: An existing voice profile, or leave empty and give ``new_profile_name``.
    profile_id: Optional[str] = Field(None, max_length=64)
    new_profile_name: Optional[str] = Field(None, max_length=120)


@router.get("/voices")
def list_voices():
    return list(voices.all_voices().values())


@router.post("/voices")
async def attach_voice(body: _VoiceBody, request: Request):
    """Make a voice profile speak with a checkpoint.

    With ``new_profile_name`` the profile is created first, from the dataset's
    held-out reference clip.
    """
    run = _guard(runs.load, body.run_id)
    _guard(runs.checkpoint_path, body.run_id, body.checkpoint)
    profile_id = body.profile_id
    if not profile_id:
        if not (body.new_profile_name or "").strip():
            raise HTTPException(status_code=400, detail="Choose a voice profile, or name a new one.")
        profile_id = await _create_profile(request, run, body.new_profile_name.strip())
    return _guard(voices.attach, profile_id, body.run_id, body.checkpoint, body.conditioning)


@router.delete("/voices/{profile_id}")
def detach_voice(profile_id: str):
    return {"detached": voices.detach(profile_id)}


async def _create_profile(request: Request, run: dict, name: str) -> str:
    """A clone profile from the dataset's reference clip, through the app's own route."""
    import httpx

    reference = _guard(datasets.reference, run["dataset_id"])
    if reference is None:
        raise HTTPException(status_code=409, detail="The dataset has no reference clip to make a profile from.")
    dataset = _guard(datasets.load, run["dataset_id"])
    with open(reference["path"], "rb") as fh:
        payload = fh.read()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=request.app, client=("127.0.0.1", 0)),
        base_url="http://127.0.0.1", timeout=300,
    ) as client:
        resp = await client.post(
            "/profiles",
            data={"name": name, "ref_text": reference["text"], "kind": "clone",
                  "language": dataset.get("language") or "Auto"},
            files={"ref_audio": (os.path.basename(reference["path"]), payload, "audio/wav")},
        )
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=runtime._http_error(resp, "Could not create the voice profile"))
        profile_id = resp.json()["id"]
        basis = (dataset.get("consent") or {}).get("basis")
        if basis:
            await client.post(f"/profiles/{profile_id}/attestation", json={"basis": basis})
    return profile_id
