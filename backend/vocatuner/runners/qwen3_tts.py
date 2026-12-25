"""Standalone Qwen3-TTS 1.7B Base isolated runner."""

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

DEFAULT_BASE = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


def _apply_lora_scale(peft_model: Any, scale: float) -> None:
    if abs(scale - 1.0) < 1e-6:
        return
    for module in peft_model.modules():
        if hasattr(module, "scaling") and isinstance(module.scaling, dict):
            for key in list(module.scaling.keys()):
                module.scaling[key] = float(module.scaling[key]) * scale


def _run_train(cfg: dict[str, Any]) -> int:
    job_dir = Path(cfg["job_dir"])
    manifest = job_dir / "prepared" / "train.jsonl"
    cancel_flag = job_dir / "cancel.flag"
    ckpt_dir = job_dir / "checkpoints" / f"ckpt-{cfg.get('total_steps', 400)}"
    base_model = str(cfg.get("base_model") or DEFAULT_BASE)

    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise RuntimeError("No prepared clips found for Qwen3-TTS training.")

    # Use upstream training module when available; never save untrained random-init LoRA weights.
    if importlib.util.find_spec("qwen_tts.finetune") is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "qwen_tts.finetune",
            "--model",
            base_model,
            "--data",
            str(manifest),
            "--output-dir",
            str(ckpt_dir),
            "--lora-r",
            str(cfg.get("lora_rank", 16)),
            "--lora-alpha",
            str(cfg.get("lora_alpha", 32)),
            "--lr",
            str(cfg.get("learning_rate", 1e-4)),
            "--max-steps",
            str(cfg.get("total_steps", 400)),
            "--save-every",
            str(cfg.get("save_every", 100)),
        ]
        if cfg.get("resume_from_checkpoint"):
            cmd.extend(["--resume", str(cfg["resume_from_checkpoint"])])
        rc = stream_subprocess_jsonl(cmd, cancel_flag=cancel_flag)
        if rc == 0 and not cancel_flag.exists():
            (ckpt_dir / "adapter_meta.json").write_text(
                json.dumps({"model_id": "qwen3_tts", "base_model": base_model}),
                encoding="utf-8",
            )
            emit_jsonl({"type": "checkpoint", "step": int(cfg.get("total_steps", 400)), "path": str(ckpt_dir)})
            emit_jsonl({"type": "status", "stage": "done", "message": "Qwen3-TTS LoRA training completed."})
        return rc

    emit_jsonl(
        {
            "type": "error",
            "code": "UNSUPPORTED_UPSTREAM_API",
            "message": "Installed 'qwen-tts' package does not expose 'qwen_tts.finetune' training entry point.",
            "hint": "Refusing to save untrained LoRA weights. Install a qwen-tts build with finetuning support or register a command_template custom model pointing to your training script.",
        }
    )
    return 1


def _run_infer(req: dict[str, Any]) -> int:
    import soundfile as sf
    from peft import PeftModel
    from qwen_tts import Qwen3TTSModel

    base_model = resolve_base_model(req, DEFAULT_BASE)
    model = Qwen3TTSModel.from_pretrained(base_model)
    if req.get("checkpoint_dir"):
        model.model = PeftModel.from_pretrained(model.model, str(req["checkpoint_dir"]))
        _apply_lora_scale(model.model, float(req.get("lora_scale", 1.0)))

    ref_audio = req.get("ref_audio_path")
    if ref_audio and not Path(str(ref_audio)).is_file():
        raise FileNotFoundError(f"Reference audio file not found: {ref_audio}")
    ec = req.get("emotion_controls") or {}
    kwargs: dict[str, Any] = {
        "text": req["text"],
        "language": req.get("language", "English"),
    }
    if ref_audio:
        kwargs["ref_audio"] = str(ref_audio)
    if ec.get("style_instruction"):
        kwargs["instruct"] = str(ec["style_instruction"])

    wavs, sr = model.generate_voice_clone(**kwargs)
    out_wav = Path(req["out_wav_path"])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), wavs[0], int(sr))
    emit_jsonl({"type": "status", "stage": "done", "message": str(out_wav)})
    return 0


if __name__ == "__main__":
    sys.exit(run_runner_cli("qwen3_tts", "qwen_tts", _run_train, _run_infer))
