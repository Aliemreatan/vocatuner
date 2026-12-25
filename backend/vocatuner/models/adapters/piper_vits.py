"""Piper (VITS / piper1-gpl) single-speaker lightweight adapter with ONNX CPU export."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from vocatuner.models.adapters._common import (
    cli_dispatch,
    load_filtered_clips,
    write_infer_cfg_and_cmd,
    write_ljspeech_csv,
    write_train_cfg_and_cmd,
)
from vocatuner.models.base import InferRequest, ModelAdapter, ModelSpec, PrepareConfig, TrainConfig

DEFAULT_BASE = "rhasspy/piper-checkpoints"


class PiperVITSAdapter(ModelAdapter):
    @property
    def spec(self) -> ModelSpec:
        return ModelSpec(
            id="piper_vits",
            display_name="Piper (VITS)",
            category="classic_lightweight",
            license="GPL-3.0",
            commercial_ok=False,
            default_base_checkpoint=DEFAULT_BASE,
            train_method="VITS Fine-Tune + ONNX CPU Export",
            sample_rate=22050,
            min_vram_gb=0,  # CPU inference allowed; 8 GB GPU recommended for training
            recommended_vram_gb=8,
            t4_compatible=True,
            windows_support="native",
            supports_multi_speaker=False,
            supports_inline_tags=False,
            languages=["tr", "en", "de", "fr", "es", "it", "pt", "ru", "multilingual"],
            emotion_controls_schema={
                "length_scale": {"min": 0.5, "max": 2.0, "default": 1.0},
                "noise_scale": {"min": 0.1, "max": 1.2, "default": 0.667},
            },
            description_tr="Çok hafif, tek konuşmacılı klasik VITS mimarisi. Eğitilen model .onnx/.onnx.json olarak CPU üzerinde gerçek zamanlı çalışır.",
            description_en="Ultra-lightweight single-speaker VITS engine. Exports to .onnx + .onnx.json for real-time CPU inference.",
            presets={
                "quick": {"total_steps": 500, "save_every": 100, "learning_rate": 1e-4, "batch_size": 8, "grad_accum": 1},
                "quality": {"total_steps": 2000, "save_every": 250, "learning_rate": 1e-4, "batch_size": 16, "grad_accum": 1},
            },
        )

    def install_packages(self, os_name: str = "posix") -> list[str]:
        _ = os_name
        return ["piper-tts", "onnxruntime", "soundfile"]

    def prepare_dataset(self, canonical_manifest_path: Path, output_dir: Path, config: PrepareConfig) -> dict[str, Any]:
        # Hard single-speaker invariant for Piper VITS
        clips = load_filtered_clips(canonical_manifest_path, config, require_single_speaker=True)
        return write_ljspeech_csv(clips, output_dir, keep_inline_tags=False, include_lang_speaker=False)

    def build_train_command(self, venv_python: Path, job_dir: Path, config: TrainConfig) -> list[str]:
        return write_train_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.piper_vits",
            job_dir,
            config,
            DEFAULT_BASE,
            extra_payload={"export_onnx": True, "sample_rate": 22050},
        )

    def build_infer_command(
        self, venv_python: Path, checkpoint_dir: Path | None, request: InferRequest, out_wav_path: Path
    ) -> list[str]:
        return write_infer_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.piper_vits",
            checkpoint_dir,
            request,
            out_wav_path,
            DEFAULT_BASE,
            extra_payload={"format": "onnx"},
        )


if __name__ == "__main__":
    sys.exit(cli_dispatch("piper_vits", "piper"))
