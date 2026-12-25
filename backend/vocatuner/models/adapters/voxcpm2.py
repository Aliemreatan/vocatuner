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


if __name__ == "__main__":
    sys.exit(cli_dispatch("voxcpm2", "voxcpm"))
