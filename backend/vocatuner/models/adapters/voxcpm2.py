"""VoxCPM 2 (OpenBMB) lazy LoRA adapter — ranked #1 Turkish cloning on HF Open TTS Leaderboard."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from vocatuner.models.adapters._common import (
    cli_dispatch,
    load_filtered_clips,
    write_infer_cfg_and_cmd,
    write_jsonl_dataset,
    write_train_cfg_and_cmd,
)
from vocatuner.models.base import InferRequest, ModelAdapter, ModelSpec, PrepareConfig, TrainConfig

DEFAULT_BASE = "openbmb/VoxCPM2"


class VoxCPM2Adapter(ModelAdapter):
    @property
    def spec(self) -> ModelSpec:
        return ModelSpec(
            id="voxcpm2",
            display_name="VoxCPM 2",
            category="modern_expressive",
            license="Apache-2.0",
            commercial_ok=True,
            default_base_checkpoint=DEFAULT_BASE,
            train_method="LoRA (48 kHz)",
            sample_rate=48000,
            min_vram_gb=20,
            recommended_vram_gb=24,
            t4_compatible=False,
            windows_support="native",
            supports_multi_speaker=True,
            supports_inline_tags=False,
            languages=["tr", "en", "de", "fr", "es", "it", "pt", "ru", "zh", "ja", "ko", "ar", "multilingual"],
            emotion_controls_schema={"prompt_style": True, "ref_audio": True},
            description_tr="30 dilde (Türkçe klonlamada lider) 48 kHz stüdyo kalitesi, Apache-2.0 lisanslı modern LoRA modeli.",
            description_en="30-language (top-ranked Turkish cloning) 48 kHz Apache-2.0 model with LoRA fine-tuning.",
            presets={
                "quick": {"total_steps": 500, "save_every": 100, "learning_rate": 1e-4, "lora_rank": 16, "batch_size": 1, "grad_accum": 4},
                "quality": {"total_steps": 1500, "save_every": 250, "learning_rate": 8e-5, "lora_rank": 32, "batch_size": 1, "grad_accum": 8},
            },
        )

    def install_packages(self, os_name: str = "posix") -> list[str]:
        _ = os_name
        return ["voxcpm", "peft", "accelerate", "soundfile"]

    def prepare_dataset(self, canonical_manifest_path: Path, output_dir: Path, config: PrepareConfig) -> dict[str, Any]:
        clips = load_filtered_clips(canonical_manifest_path, config, require_single_speaker=False)
        return write_jsonl_dataset(
            clips,
            output_dir,
            keep_inline_tags=False,
            extra_fn=lambda c: {"target_sr": 48000, "style": c.emotion},
        )

    def build_train_command(self, venv_python: Path, job_dir: Path, config: TrainConfig) -> list[str]:
        return write_train_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.voxcpm2",
            job_dir,
            config,
            DEFAULT_BASE,
            extra_payload={"method": "lora", "sample_rate": 48000},
        )

    def build_infer_command(
        self, venv_python: Path, checkpoint_dir: Path | None, request: InferRequest, out_wav_path: Path
    ) -> list[str]:
        return write_infer_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.voxcpm2",
            checkpoint_dir,
            request,
            out_wav_path,
            DEFAULT_BASE,
            extra_payload={"sample_rate": 48000, "os_name": os.name},
        )


def _run_train(cfg: dict[str, Any]) -> int:
    import json
    import subprocess
    from vocatuner.models.adapters._common import stream_subprocess_jsonl
    from vocatuner.models.base import emit_jsonl

    job_dir = Path(cfg["job_dir"])
    manifest = job_dir / "prepared" / "train.jsonl"
    cancel_flag = job_dir / "cancel.flag"
    ckpt_dir = job_dir / "checkpoints" / f"ckpt-{cfg.get('total_steps', 500)}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    emit_jsonl({"type": "status", "stage": "preparing", "message": "Validating VoxCPM2 manifest..."})
    subprocess.run(["voxcpm", "validate", "--manifest", str(manifest)], check=False)
    emit_jsonl({"type": "status", "stage": "training", "message": f"Starting VoxCPM2 LoRA fine-tuning ({cfg.get('base_model', DEFAULT_BASE)})"})
    rc = stream_subprocess_jsonl(
        [
            sys.executable, "-m", "voxcpm.train",
            "--model", str(cfg.get("base_model", DEFAULT_BASE)),
            "--manifest", str(manifest),
            "--output-dir", str(ckpt_dir),
            "--lora",
            "--lora-r", str(cfg.get("lora_rank", 16)),
            "--max-steps", str(cfg.get("total_steps", 500)),
            "--lr", str(cfg.get("learning_rate", 1e-4)),
            "--save-every", str(cfg.get("save_every", 100)),
        ],
        cancel_flag=cancel_flag,
    )
    if rc == 0 and not cancel_flag.exists():
        (ckpt_dir / "adapter_meta.json").write_text(json.dumps({"model_id": "voxcpm2", "base_model": cfg.get("base_model", DEFAULT_BASE)}), encoding="utf-8")
        emit_jsonl({"type": "checkpoint", "step": int(cfg.get("total_steps", 500)), "path": str(ckpt_dir)})
        emit_jsonl({"type": "status", "stage": "done", "message": "VoxCPM2 LoRA fine-tuning completed."})
    return rc


def _run_infer(req: dict[str, Any]) -> int:
    import soundfile as sf
    from voxcpm import VoxCPM
    from vocatuner.models.base import emit_jsonl

    emit_jsonl({"type": "status", "stage": "loading", "message": "Loading VoxCPM2 model..."})
    model = VoxCPM.from_pretrained(req.get("base_model", DEFAULT_BASE))
    if req.get("checkpoint_dir"):
        model.load_lora(req["checkpoint_dir"])
    wav = model.generate(text=req["text"], prompt_wav_path=req.get("ref_audio_path"))
    out_wav = Path(req["out_wav_path"])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), wav, int(req.get("sample_rate", 48000)))
    emit_jsonl({"type": "status", "stage": "done", "message": str(out_wav)})
    return 0


if __name__ == "__main__":
    from vocatuner.models.adapters._common import run_adapter_cli

    sys.exit(run_adapter_cli("voxcpm2", "voxcpm", _run_train, _run_infer))
