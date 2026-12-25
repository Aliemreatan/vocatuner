"""Standalone VoxCPM 2 isolated runner."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _protocol import emit_jsonl, resolve_base_model, run_runner_cli, stream_subprocess_jsonl  # noqa: E402

DEFAULT_BASE = "openbmb/VoxCPM2"


def _validate_manifest(manifest: Path, job_dir: Path, dataset_id: str) -> int:
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    valid = 0
    for row in rows:
        raw_audio = Path(str(row.get("audio", "")))
        audio_path = raw_audio if raw_audio.is_absolute() else (job_dir.parent.parent / "datasets" / dataset_id / raw_audio)
        text = str(row.get("text", "")).strip()
        if audio_path.is_file() and text:
            valid += 1
    return valid


def _run_train(cfg: dict[str, Any]) -> int:
    job_dir = Path(cfg["job_dir"])
    manifest = job_dir / "prepared" / "train.jsonl"
    cancel_flag = job_dir / "cancel.flag"
    ckpt_dir = job_dir / "checkpoints" / f"ckpt-{cfg.get('total_steps', 500)}"
    base_model = str(cfg.get("base_model") or DEFAULT_BASE)

    emit_jsonl({"type": "status", "stage": "preparing", "message": "Validating VoxCPM2 manifest..."})
    valid_count = _validate_manifest(manifest, job_dir, str(cfg.get("dataset_id", "")))
    if valid_count == 0:
        raise RuntimeError("No valid audio/text entries found in prepared VoxCPM2 manifest.")

    train_mod = None
    for candidate in ("voxcpm.train", "voxcpm.training.train"):
        if importlib.util.find_spec(candidate) is not None:
            train_mod = candidate
            break
    if train_mod is None:
        emit_jsonl(
            {
                "type": "error",
                "code": "UNSUPPORTED_UPSTREAM_API",
                "message": "Installed 'voxcpm' package does not expose 'voxcpm.train' or 'voxcpm.training.train'.",
                "hint": "Install a voxcpm release that includes LoRA training scripts or register a command_template custom model.",
            }
        )
        return 1

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        train_mod,
        "--model",
        base_model,
        "--manifest",
        str(manifest),
        "--output-dir",
        str(ckpt_dir),
        "--lora",
        "--lora-r",
        str(cfg.get("lora_rank", 16)),
        "--max-steps",
        str(cfg.get("total_steps", 500)),
        "--lr",
        str(cfg.get("learning_rate", 1e-4)),
        "--save-every",
        str(cfg.get("save_every", 100)),
    ]
    if cfg.get("resume_from_checkpoint"):
        cmd.extend(["--resume", str(cfg["resume_from_checkpoint"])])

    emit_jsonl({"type": "status", "stage": "training", "message": f"Starting VoxCPM2 LoRA fine-tuning ({base_model}, {valid_count} clips)"})
    rc = stream_subprocess_jsonl(cmd, cancel_flag=cancel_flag)
    if rc == 0 and not cancel_flag.exists():
        (ckpt_dir / "adapter_meta.json").write_text(
            json.dumps({"model_id": "voxcpm2", "base_model": base_model}),
            encoding="utf-8",
        )
        emit_jsonl({"type": "checkpoint", "step": int(cfg.get("total_steps", 500)), "path": str(ckpt_dir)})
        emit_jsonl({"type": "status", "stage": "done", "message": "VoxCPM2 LoRA fine-tuning completed."})
    return rc


def _run_infer(req: dict[str, Any]) -> int:
    import soundfile as sf
    from voxcpm import VoxCPM

    base_model = resolve_base_model(req, DEFAULT_BASE)
    emit_jsonl({"type": "status", "stage": "loading", "message": f"Loading VoxCPM2 model ({base_model})..."})
    model = VoxCPM.from_pretrained(base_model)
    if req.get("checkpoint_dir"):
        model.load_lora(str(req["checkpoint_dir"]))

    ec = req.get("emotion_controls") or {}
    gen_kwargs: dict[str, Any] = {"text": req["text"]}
    ref_audio = req.get("ref_audio_path")
    if ref_audio:
        if not Path(str(ref_audio)).is_file():
            raise FileNotFoundError(f"Reference audio file not found: {ref_audio}")
        gen_kwargs["prompt_wav_path"] = str(ref_audio)
        gen_kwargs["prompt_text"] = str(ec.get("prompt_text", ""))

    wav = model.generate(**gen_kwargs)
    out_wav = Path(req["out_wav_path"])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), wav, int(req.get("sample_rate", 48000)))
    emit_jsonl({"type": "status", "stage": "done", "message": str(out_wav)})
    return 0


if __name__ == "__main__":
    sys.exit(run_runner_cli("voxcpm2", "voxcpm", _run_train, _run_infer))
