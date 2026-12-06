"""Start OpenBMB's VoxCPM fine-tuning script. Runs in the trainer's own Python.

    python voxcpm2_launch.py CONFIG SCRIPT

Finds (or downloads) the base model, writes its folder into the config, then
becomes the training script. Kept to the standard library plus what the VoxCPM
environment already has.
"""
import json
import os
import sys


def main() -> None:
    config_path, script = sys.argv[1], sys.argv[2]
    with open(config_path, encoding="utf-8") as fh:
        config = json.load(fh)
    base = config.get("pretrained_path", "")
    if base.startswith("hf:"):
        print("[setup] Locating the base model", flush=True)
        from huggingface_hub import snapshot_download

        try:
            config["pretrained_path"] = snapshot_download(base[3:], local_files_only=True)
        except Exception:  # noqa: BLE001 - not in the cache yet
            print("[setup] Downloading the base model (about 5 GB)", flush=True)
            config["pretrained_path"] = snapshot_download(base[3:])
        with open(config_path, "w", encoding="utf-8") as fh:
            json.dump(config, fh, ensure_ascii=False, indent=1)
    print("[setup] Starting the trainer", flush=True)
    os.execv(sys.executable, [sys.executable, "-u", script, "--config_path", config_path])


if __name__ == "__main__":
    main()
