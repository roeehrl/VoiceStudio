"""VoxCPM2 LoRA fine-tuning, with OpenBMB's own training script.

The script (scripts/train_voxcpm_finetune.py in github.com/OpenBMB/VoxCPM) is
used as published, at a pinned commit. This file only writes its manifests and
config, and reads its log. A checkpoint is ~70 MB of add-on weights; the studio's
VoxCPM2 engine loads it on top of the base model.
"""
from __future__ import annotations

import json
import math
import random
import re
import tarfile
import urllib.request
from pathlib import Path
from typing import Optional

from services.voice_training import store
from services.voice_training.trainers.base import (
    READY_MARKER, Launch, Param, SetupStep, Trainer,
)

SOURCE_COMMIT = "300e426"
SOURCE_TARBALL = f"https://github.com/OpenBMB/VoxCPM/archive/{SOURCE_COMMIT}.tar.gz"
BASE_MODEL = "openbmb/VoxCPM2"
SCRIPT = "scripts/train_voxcpm_finetune.py"

_TRAIN_RE = re.compile(r"\[train\] step (\d+): .*?loss/diff: ([0-9.eE+-]+)")
_VAL_RE = re.compile(r"\[val\] step (\d+): loss/total: ([0-9.eE+-]+)")
_STEP_DIR_RE = re.compile(r"^step_(\d+)$")


def _fetch_source(home: Path) -> None:
    """Download the pinned source and unpack it into *home* (top folder stripped)."""
    home.mkdir(parents=True, exist_ok=True)
    archive = home / "source.tar.gz"
    with urllib.request.urlopen(SOURCE_TARBALL, timeout=120) as resp, open(archive, "wb") as out:  # noqa: S310
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    root = home.resolve()
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            parts = Path(member.name).parts[1:]
            if not parts or not (member.isfile() or member.isdir()):
                continue
            target = (root / Path(*parts)).resolve()
            if root not in target.parents and target != root:
                continue
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            if src is None:
                continue
            with src, open(target, "wb") as out:
                while chunk := src.read(1 << 20):
                    out.write(chunk)
    archive.unlink(missing_ok=True)


class VoxCPM2LoRA(Trainer):
    id = "voxcpm2-lora"
    engine_id = "voxcpm2"
    display_name = "VoxCPM2 (LoRA)"
    method = "lora"
    summary = (
        "Teaches VoxCPM2 one speaker's voice and delivery with small add-on weights. "
        "30 languages including Hebrew, 48 kHz output."
    )
    license = "Apache-2.0"
    homepage = "https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html"
    memory_note = (
        "Measured on an Apple M5 Max with the default settings: about 6 seconds a step "
        "and up to 58 GB of memory at the peak. Other models on the machine may be "
        "squeezed out while it runs."
    )
    min_minutes = 5.0
    recommended_minutes = 30.0
    recipe = "1"
    params = (
        Param("epochs", "Passes over the recordings", "int", 3, 1, 10,
              "1 to 3 is enough for one speaker. More starts to cost word accuracy."),
        Param("learning_rate", "Learning rate", "float", 1e-4, 1e-5, 5e-4, advanced=True),
        Param("rank", "LoRA rank", "int", 32, 4, 128,
              "Size of the add-on weights. 32 suits one speaker.", advanced=True),
        Param("batch_size", "Clips per step", "int", 2, 1, 8,
              "Higher needs more memory.", advanced=True),
        Param("grad_accum", "Steps averaged per update", "int", 2, 1, 8, advanced=True),
        Param("reference_share", "Share of clips trained with a second clip as reference",
              "float", 0.4, 0.0, 0.8,
              "Keeps the trained voice usable together with a reference clip.", advanced=True),
        Param("seed", "Seed", "int", 7, 0, 2**31 - 1, advanced=True),
    )

    def missing_files(self) -> str:
        return "" if (self.home() / SCRIPT).is_file() else SCRIPT

    def setup_steps(self) -> list[SetupStep]:
        home, py = self.home(), str(self.python())
        version = (("SETUPTOOLS_SCM_PRETEND_VERSION", "2.0.3"),)
        return [
            SetupStep("Download the VoxCPM source", action=_fetch_source),
            SetupStep("Create the Python environment",
                      argv=("{uv}", "venv", "--python", "3.11", str(home / ".venv"))),
            SetupStep("Install VoxCPM and its training dependencies",
                      argv=("{uv}", "pip", "install", "--python", py, "-e", str(home), "tensorboardX"),
                      env=version),
            SetupStep("Check the installation",
                      argv=(py, "-c", "import voxcpm, argbind, tensorboardX; "
                                      "from voxcpm.model.voxcpm import LoRAConfig")),
            SetupStep("Mark as ready", action=lambda h: store.write_json(
                h / READY_MARKER, {"recipe": self.recipe, "commit": SOURCE_COMMIT})),
        ]

    def after_setup(self) -> None:
        """Let the studio's VoxCPM2 engine run from this folder, unless it has its own."""
        import os

        engine_var = "OMNIVOICE_VOXCPM2_DIR"
        if os.environ.get(engine_var, "").strip():
            return
        home = self.home()
        (home / ".voicestudio_install_complete").write_text("voice-training\n", encoding="utf-8")
        from core import prefs

        prefs.set_(f"env.{engine_var}", str(home))
        os.environ[engine_var] = str(home)
        try:
            from services.sidecar_install import SPECS
            from services.sidecar_revisions import advance

            SPECS["voxcpm2"].invalidate()
            advance("voxcpm2")
        except Exception:  # noqa: BLE001 - the env var is set; a restart picks it up
            pass

    def plan(self, n_clips: int, params: dict) -> dict:
        per_epoch = max(1, round(n_clips / (params["batch_size"] * params["grad_accum"])))
        steps = per_epoch * params["epochs"]
        return {
            "steps_per_epoch": per_epoch,
            "total_steps": steps,
            "estimated_seconds": int(steps * 6 * params["batch_size"] * params["grad_accum"] / 4 + 240),
            "checkpoints": params["epochs"],
        }

    def launch(self, run_dir: Path, train: list[dict], val: list[dict], params: dict) -> Launch:
        plan = self.plan(len(train), params)
        rng = random.Random(params["seed"])
        pool = [r for r in train if 5.0 <= r["duration"] <= 12.0]

        def row(r: dict) -> dict:
            out = {"audio": r["audio"], "text": r["text"], "duration": r["duration"]}
            # Upstream's guide: 30-50% of the samples carry a second clip of the same
            # speaker, from another recording, so cloning with a reference keeps working.
            if pool and rng.random() < params["reference_share"]:
                others = [p for p in pool if p.get("file") != r.get("file")] or pool
                ref = rng.choice(others)
                if ref["audio"] != r["audio"]:
                    out["ref_audio"], out["ref_duration"] = ref["audio"], ref["duration"]
            return out

        store.write_jsonl(run_dir / "train.jsonl", [row(r) for r in train])
        store.write_jsonl(run_dir / "val.jsonl", [row(r) for r in val])
        config = {
            "pretrained_path": f"hf:{BASE_MODEL}",
            "train_manifest": str(run_dir / "train.jsonl"),
            "val_manifest": str(run_dir / "val.jsonl") if val else "",
            "sample_rate": 16000,
            "out_sample_rate": 48000,
            "batch_size": params["batch_size"],
            "grad_accum_steps": params["grad_accum"],
            "num_workers": 2,
            "preprocessing_num_workers": 4,
            "num_iters": plan["total_steps"],
            "max_steps": plan["total_steps"],
            "log_interval": 5,
            "valid_interval": plan["steps_per_epoch"],
            "save_interval": plan["steps_per_epoch"],
            "learning_rate": params["learning_rate"],
            "weight_decay": 0.01,
            "warmup_steps": max(1, min(100, plan["total_steps"] // 12)),
            "max_batch_tokens": 4096 * params["batch_size"],
            "max_grad_norm": 1.0,
            "save_path": str(run_dir / "checkpoints"),
            "tensorboard": str(run_dir / "logs"),
            "lambdas": {"loss/diff": 1.0, "loss/stop": 1.0},
            "lora": {
                "enable_lm": True, "enable_dit": True, "enable_proj": False,
                "r": params["rank"], "alpha": params["rank"], "dropout": 0.0,
            },
        }
        # JSON is valid YAML, which is what the script reads.
        config_path = run_dir / "config.yaml"
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
        launcher = Path(__file__).with_name("voxcpm2_launch.py")
        return Launch(
            argv=[str(self.python()), "-u", str(launcher), str(config_path), str(self.home() / SCRIPT)],
            cwd=str(self.home()),
            env={"PYTORCH_ENABLE_MPS_FALLBACK": "1", "TOKENIZERS_PARALLELISM": "false"},
            total_steps=plan["total_steps"],
        )

    def read_progress(self, line: str) -> Optional[dict]:
        if m := _TRAIN_RE.search(line):
            loss = float(m.group(2))
            return {"step": int(m.group(1)), "loss": loss} if math.isfinite(loss) else None
        if m := _VAL_RE.search(line):
            loss = float(m.group(2))
            return {"step": int(m.group(1)), "val_loss": loss} if math.isfinite(loss) else None
        if line.startswith("[setup] "):
            return {"stage": line[8:].strip()}
        if "Loading model from" in line:
            return {"stage": "Loading the base model"}
        if "[Audio] Generating sample" in line:
            return {"stage": "Rendering validation samples"}
        return None

    def checkpoints(self, run_dir: Path) -> list[dict]:
        folder = run_dir / "checkpoints"
        found = []
        if folder.is_dir():
            for child in folder.iterdir():
                m = _STEP_DIR_RE.match(child.name)
                if not m or int(m.group(1)) == 0:
                    continue
                if not (child / "lora_weights.safetensors").is_file() or not (child / "lora_config.json").is_file():
                    continue
                found.append({"name": child.name, "step": int(m.group(1)), "path": str(child)})
        found.sort(key=lambda c: c["step"])
        # The script saves both the last step and the step after it; keep the later.
        return [c for i, c in enumerate(found)
                if not (i + 1 < len(found) and found[i + 1]["step"] == c["step"] + 1)]
