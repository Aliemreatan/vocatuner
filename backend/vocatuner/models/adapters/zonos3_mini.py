"""ZONOS3-Mini (Zyphra) lazy adapter with explicit emotion sliders and Windows pure-PyTorch fallback."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from vocatuner.models.adapters._common import (
    EMOTION_VECTORS,
    cli_dispatch,
    load_filtered_clips,
    write_infer_cfg_and_cmd,
    write_jsonl_dataset,
    write_train_cfg_and_cmd,
)
from vocatuner.models.base import InferRequest, ModelAdapter, ModelSpec, PrepareConfig, TrainConfig

DEFAULT_BASE = "Zyphra/ZONOS3-Mini"


class Zonos3MiniAdapter(ModelAdapter):
    @property
    def spec(self) -> ModelSpec:
        return ModelSpec(
            id="zonos3_mini",
            display_name="ZONOS3-Mini (0.8B)",
            category="modern_expressive",
            license="Apache-2.0",
            commercial_ok=True,
            default_base_checkpoint=DEFAULT_BASE,
            train_method="Speaker Conditioning + Optional LoRA",
            sample_rate=44100,
            min_vram_gb=12,
            recommended_vram_gb=16,
            t4_compatible=True,
            windows_support="native_fallback",
            supports_multi_speaker=True,
            supports_inline_tags=False,
            languages=["tr", "en", "de", "fr", "es", "it", "pt", "ru", "zh", "ja", "ko", "multilingual"],
            emotion_controls_schema={
                "sliders": ["happiness", "sadness", "anger", "fear", "neutral"],
                "pitch_std": True,
                "speaking_rate": True,
            },
            description_tr="22 dilde (Türkçe klonlamada #2) çok hızlı, doğrudan duygu/perde/hız kaydırıcılı Apache-2.0 model. Windows'ta saf PyTorch transformer fallback kullanır.",
            description_en="22-language ultra-fast Apache-2.0 model with direct emotion, pitch, and speed controls. Uses pure-PyTorch transformer fallback on Windows.",
            presets={
                "quick": {"total_steps": 300, "save_every": 100, "learning_rate": 1e-4, "lora_rank": 16, "batch_size": 2, "grad_accum": 2},
                "quality": {"total_steps": 800, "save_every": 200, "learning_rate": 5e-5, "lora_rank": 32, "batch_size": 2, "grad_accum": 4},
            },
        )

    def install_packages(self, os_name: str = "posix") -> list[str]:
        base = ["git+https://github.com/Zyphra/Zonos.git", "soundfile"]
        if os_name == "nt" or os_name.startswith("win"):
            # Pure PyTorch transformer path without Linux-only mamba-ssm kernels
            return base
        return [*base, "mamba-ssm"]

    def prepare_dataset(self, canonical_manifest_path: Path, output_dir: Path, config: PrepareConfig) -> dict[str, Any]:
        clips = load_filtered_clips(canonical_manifest_path, config, require_single_speaker=False)
        return write_jsonl_dataset(
            clips,
            output_dir,
            keep_inline_tags=False,
            extra_fn=lambda c: {"emotion_vector": EMOTION_VECTORS.get(c.emotion, EMOTION_VECTORS["neutral"])},
        )

    def build_train_command(self, venv_python: Path, job_dir: Path, config: TrainConfig) -> list[str]:
        return write_train_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.zonos3_mini",
            job_dir,
            config,
            DEFAULT_BASE,
            extra_payload={"use_pure_torch_fallback": os.name == "nt", "sample_rate": 44100},
        )

    def build_infer_command(
        self, venv_python: Path, checkpoint_dir: Path | None, request: InferRequest, out_wav_path: Path
    ) -> list[str]:
        return write_infer_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.zonos3_mini",
            checkpoint_dir,
            request,
            out_wav_path,
            DEFAULT_BASE,
            extra_payload={"use_pure_torch_fallback": os.name == "nt"},
        )


if __name__ == "__main__":
    sys.exit(cli_dispatch("zonos3_mini", "zonos"))
