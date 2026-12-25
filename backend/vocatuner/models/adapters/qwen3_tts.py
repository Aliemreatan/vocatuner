"""Qwen3-TTS 1.7B Base lazy PEFT LoRA adapter."""

from __future__ import annotations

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

DEFAULT_BASE = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


class Qwen3TTSAdapter(ModelAdapter):
    @property
    def spec(self) -> ModelSpec:
        return ModelSpec(
            id="qwen3_tts",
            display_name="Qwen3-TTS 1.7B Base",
            category="modern_expressive",
            license="Apache-2.0",
            commercial_ok=True,
            default_base_checkpoint=DEFAULT_BASE,
            train_method="PEFT LoRA (12.5 Hz codec)",
            sample_rate=24000,
            min_vram_gb=16,
            recommended_vram_gb=24,
            t4_compatible=False,
            windows_support="native",
            supports_multi_speaker=True,
            supports_inline_tags=False,
            languages=["en", "de", "fr", "es", "it", "pt", "ru", "zh", "ja", "ko"],
            turkish_note="Turkish is not in Qwen3-TTS base 10 languages; fine-tuning adaptation with Turkish speech data is required.",
            emotion_controls_schema={"style_instruction": True, "lora_scale": {"min": 0.1, "max": 1.0, "default": 0.35}},
            description_tr="Doğal dil stil talimatı ve lora_scale (0.3-0.35) kontrollü Apache-2.0 model. Türkçe için ek adaptasyon verisi gerekir.",
            description_en="Apache-2.0 model with natural-language style instructions and tunable lora_scale (0.3-0.35). Requires adaptation for Turkish.",
            presets={
                "quick": {"total_steps": 400, "save_every": 100, "learning_rate": 1e-4, "lora_rank": 16, "batch_size": 1, "grad_accum": 4},
                "quality": {"total_steps": 1200, "save_every": 200, "learning_rate": 5e-5, "lora_rank": 32, "batch_size": 2, "grad_accum": 4},
            },
        )

    def install_packages(self, os_name: str = "posix") -> list[str]:
        _ = os_name
        return ["qwen-tts", "peft", "accelerate", "soundfile"]

    def prepare_dataset(self, canonical_manifest_path: Path, output_dir: Path, config: PrepareConfig) -> dict[str, Any]:
        clips = load_filtered_clips(canonical_manifest_path, config, require_single_speaker=False)
        return write_jsonl_dataset(
            clips,
            output_dir,
            keep_inline_tags=False,
            extra_fn=lambda c: {"style_prompt": f"Speak in a {c.emotion} tone."},
        )

    def build_train_command(self, venv_python: Path, job_dir: Path, config: TrainConfig) -> list[str]:
        return write_train_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.qwen3_tts",
            job_dir,
            config,
            DEFAULT_BASE,
            extra_payload={"method": "peft_lora"},
        )

    def build_infer_command(
        self, venv_python: Path, checkpoint_dir: Path | None, request: InferRequest, out_wav_path: Path
    ) -> list[str]:
        return write_infer_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.qwen3_tts",
            checkpoint_dir,
            request,
            out_wav_path,
            DEFAULT_BASE,
            extra_payload={"lora_scale": request.lora_scale},
        )


if __name__ == "__main__":
    sys.exit(cli_dispatch("qwen3_tts", "qwen_tts"))
