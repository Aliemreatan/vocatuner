"""Orpheus TTS 3B lazy LoRA adapter — Unsloth on POSIX/Colab, transformers+peft+bitsandbytes fallback on Windows."""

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

DEFAULT_BASE = "canopyai/orpheus-3b-0.1-pretrained"


class Orpheus3BAdapter(ModelAdapter):
    @property
    def spec(self) -> ModelSpec:
        return ModelSpec(
            id="orpheus_3b",
            display_name="Orpheus TTS 3B",
            category="modern_expressive",
            license="Apache-2.0",
            commercial_ok=True,
            default_base_checkpoint=DEFAULT_BASE,
            train_method="Unsloth 4-bit/16-bit LoRA (POSIX) / PEFT LoRA (Windows)",
            sample_rate=24000,
            min_vram_gb=14,
            recommended_vram_gb=24,
            t4_compatible=True,
            windows_support="native_fallback",
            supports_multi_speaker=True,
            supports_inline_tags=True,
            languages=["en", "tr", "bilingual", "multilingual"],
            turkish_note="Base checkpoint English-centric; add Turkish clips or pass a Turkish base_model_override.",
            emotion_controls_schema={
                "inline_tags": ["<laugh>", "<chuckle>", "<sigh>", "<cough>", "<sniffle>", "<groan>", "<yawn>", "<gasp>"],
            },
            description_tr="Metin içi <laugh>, <sigh>, <gasp> gibi duygu etiketlerini destekleyen Llama tabanlı Apache-2.0 model. Colab T4'te 4-bit LoRA ile çalışır; Windows'ta PEFT fallback kullanır.",
            description_en="Llama-based Apache-2.0 model with inline emotion tags (<laugh>, <sigh>, <gasp>). Runs 4-bit LoRA on Colab T4; uses PEFT fallback on Windows.",
            presets={
                "quick": {"total_steps": 250, "save_every": 50, "learning_rate": 2e-4, "lora_rank": 16, "batch_size": 1, "grad_accum": 4, "quantization": "4bit"},
                "quality": {"total_steps": 800, "save_every": 100, "learning_rate": 1e-4, "lora_rank": 32, "batch_size": 2, "grad_accum": 4, "quantization": "16bit"},
            },
        )

    def install_packages(self, os_name: str = "posix") -> list[str]:
        if os_name == "nt" or os_name.startswith("win"):
            return ["transformers", "peft", "bitsandbytes", "accelerate", "snac", "soundfile"]
        return ["unsloth", "transformers", "peft", "snac", "trl", "soundfile"]

    def prepare_dataset(self, canonical_manifest_path: Path, output_dir: Path, config: PrepareConfig) -> dict[str, Any]:
        clips = load_filtered_clips(canonical_manifest_path, config, require_single_speaker=False)
        # Preserve inline paralinguistic tags (<laugh>, <sigh>, etc.) natively understood by Orpheus
        return write_jsonl_dataset(
            clips,
            output_dir,
            keep_inline_tags=True,
            extra_fn=lambda c: {"codec": "snac_24khz"},
        )

    def build_train_command(self, venv_python: Path, job_dir: Path, config: TrainConfig) -> list[str]:
        backend = "peft_bnb" if os.name == "nt" else "unsloth"
        return write_train_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.orpheus_3b",
            job_dir,
            config,
            DEFAULT_BASE,
            extra_payload={"backend": backend, "codec": "snac_24khz"},
        )

    def build_infer_command(
        self, venv_python: Path, checkpoint_dir: Path | None, request: InferRequest, out_wav_path: Path
    ) -> list[str]:
        return write_infer_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.orpheus_3b",
            checkpoint_dir,
            request,
            out_wav_path,
            DEFAULT_BASE,
            extra_payload={"codec": "snac_24khz"},
        )


if __name__ == "__main__":
    sys.exit(cli_dispatch("orpheus_3b", "snac"))
