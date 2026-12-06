# Voice training

Voice cloning from one reference clip (the **Clone** page) copies a voice's colour. **Train voice**
goes further: it teaches an engine one speaker's voice and delivery from many recordings, then lets
you measure the result against the real speaker and use it as a saved voice.

The feature is the same from the GUI (**Voice → Train voice**), the REST API (`/training/...`) and
the MCP server (see [mcp.md](mcp.md)). Every route needs an administrator.

## The steps

1. **Recording set.** Create a set, say whose voice it is (your own, or a speaker who gave you
   permission), and add recordings: WAV, MP3, M4A, FLAC and other formats ffmpeg reads. A transcript
   with the same file name (`.json`, `.srt` or `.vtt`, with start and end times) is used as is.
   Recordings without one are transcribed by the studio's speech-to-text model.
2. **Prepare.** The studio cuts the recordings into clips of 3 to 14 seconds at natural pauses,
   reads each clip back with speech-to-text, and leaves out clips whose text does not match, that
   are noisy, clipped, or spoken unusually fast or slow. It also picks a reference clip (up to 28
   seconds of continuous speech) from a recording kept for testing. **Choose the reference clip
   myself** sets the recording and the seconds it runs from and to instead; that stretch is then
   left out of the test sentences.
   Recordings marked **Keep for testing** are never trained on. With three or more files and none
   marked, the first file is kept.
3. **Train.** Pick a trainer and start. A run is a separate process: it survives a restart of the
   studio, can be stopped (it saves where it is) and continued. One run at a time. The studio
   unloads its own models first, because training needs most of the machine's memory.
   Each pass over the recordings leaves a saved version (checkpoint).
4. **Compare.** Choose trained versions and untrained engines. Each one reads the same sentences
   from the recordings kept for testing, so every take has a real recording of the same words to
   compare with. Comparison takes are not mastered or watermarked and do not enter History.
5. **Use as voice.** Attach a trained version to a saved voice, existing or new. From then on that
   voice speaks with the trained model everywhere: Clone, Stories, Dubbing, the API and MCP.

## What the comparison measures

| Column | Meaning |
|---|---|
| Similarity | Speaker-embedding closeness (ECAPA-TDNN) between the take and the real recordings kept for testing. The "real speaker" row is the real recordings against each other: the practical ceiling. |
| Words right | The take is transcribed back and compared with the script, character by character. |
| Pitch, pitch range | Median pitch and the spread between the 10th and 90th percentile, in semitones. A narrow range sounds flat. |
| Characters per second | Speaking pace. |
| Long pauses | Pauses of 0.6 s or more. |
| Work per second of audio | Compute time divided by audio length. |

Numbers narrow the field; they do not replace listening. Each line has a player for the real
recording and for every candidate.

Similarity needs the `speechbrain` package in the backend's Python environment
(`pip install speechbrain`). Without it the other columns still work and the page says why the
column is empty.

## How a trained voice is guided

| Setting | What the engine receives |
|---|---|
| Trained model with the reference clip (default) | The trained weights and the saved voice's reference audio. |
| Trained model with the reference clip and its text | Also the reference transcript, so the engine continues from it. |
| Trained model alone | Only the trained weights. |

## Trainers

A trainer belongs to one engine and runs in its own Python environment, which **Set up** downloads
and installs on the machine that runs the backend. Set `OMNIVOICE_TRAINER_<ID>_DIR` to use an
environment you manage yourself (for `voxcpm2-lora`: a checkout of the VoxCPM repository with a
`.venv` inside).

| Trainer | Engine | Method | Notes |
|---|---|---|---|
| `voxcpm2-lora` | VoxCPM2 | LoRA | 30 languages, 48 kHz. On an Apple M5 Max: about 6 s a step, up to 58 GB of memory. |

### Adding a trainer

Subclass `Trainer` in `backend/services/voice_training/trainers/` and register it in
`trainers/__init__.py`. A trainer declares its parameters, the steps that install its environment,
how to launch a run from a prepared dataset (it receives the training and validation rows and writes
whatever files its training script wants), how to read progress from the log, and where checkpoints
land. `adapter(path)` returns the extra arguments the engine needs to speak with a checkpoint.
The engine opts in with `supports_trained_voices = True` and accepts those arguments in `generate`.
Datasets, comparisons, the API, the MCP tools and the page work with any trainer and any cloning
engine without further changes.

## Add-on engines

**Compare** can test any engine the studio has that clones from a reference clip. It also offers
cloning engines the studio does not ship with. **Set up** downloads one and installs it into a
folder of its own on the machine that runs the backend; after that it is an ordinary engine: it
appears in the engine list and can speak saved voices everywhere.

| Engine | Languages | Notes | Licence |
|---|---|---|---|
| `chatterbox` | 23, including Hebrew | Chatterbox Multilingual V3, 24 kHz. Hebrew text is vocalized with Phonikud first. Output carries Resemble's inaudible watermark. About 5.5 GB. | MIT |
| `f5-hebrew` | Hebrew | F5-TTS Hebrew v2, 24 kHz. Text is vocalized with Phonikud. Needs the reference clip's transcript. About 4 GB. | Not for commercial use (derives from CC-BY-NC weights) |

Two things the comparison does so that engines are tested fairly:

- An engine that takes only a short reference (F5-TTS: 11 seconds, Chatterbox: 10) gets the
  start of the reference clip, cut at the end of a sentence, with the matching part of the text.
- An engine that cannot clone without the reference's words (F5-TTS) always receives them.

Engines with their own sampling controls run at their recommended settings; the quality steps and
guidance of the comparison apply only to engines that use them.

Set `OMNIVOICE_ENGINE_<ID>_DIR` to use a folder you manage yourself instead.

### Adding an engine

In `backend/engines/extra/`: `<name>.py` holds a `Recipe` (the setup steps: create the
environment, install pinned packages, download the model) and an `ExtraBackend` subclass (name,
languages, sample rate, reference limits); `sidecar/<name>_main.py` holds two functions, `load` and
`synthesize`, and hands them to `kit.serve`, which speaks the studio's sidecar protocol. List the
pair in `registry.py`. `tests/test_voice_training.py` runs a sine-wave engine through the same path.

## Where the data lives

`<data dir>/training/` (override with `OMNIVOICE_TRAINING_DIR`): `datasets/`, `runs/`,
`evals/`, `envs/` (trainer and add-on engine environments) and `voices.json` (which saved voice uses which
checkpoint). Deleting a run also detaches the voices that used it.

## API

| Route | Purpose |
|---|---|
| `GET /training/overview` | Trainers, datasets, runs, evaluations, trained voices |
| `POST /training/trainers/{id}/setup`, `POST /training/engines/{id}/setup` | Install a trainer's or an add-on engine's environment |
| `POST /training/datasets`, `POST /training/datasets/{id}/files`, `POST /training/datasets/{id}/prepare` | Build a dataset |
| `GET /training/datasets/{id}/clips` | The clips and why any were left out |
| `POST /training/runs`, `POST /training/runs/{id}/stop`, `POST /training/runs/{id}/start` | Start, stop, continue a run |
| `POST /training/evaluations`, `GET /training/evaluations/{id}` | Compare candidates |
| `POST /training/voices`, `DELETE /training/voices/{profile_id}` | Attach or detach a trained voice |

The full list is in the OpenAPI document (**Settings → OpenAPI**).
