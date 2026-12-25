"""F5-TTS (v1 Base) lazy adapter using upstream finetune_cli."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vocatuner.models.adapters._common import (
    load_filtered_clips,
    write_infer_cfg_and_cmd,
    write_ljspeech_csv,
    write_train_cfg_and_cmd,
)
from vocatuner.models.base import InferRequest, ModelAdapter, ModelSpec, PrepareConfig, TrainConfig

DEFAULT_BASE = "SWivid/F5-TTS"


class F5TTSAdapter(ModelAdapter):
    @property
    def spec(self) -> ModelSpec:
        return ModelSpec(
            id="f5_tts",
            display_name="F5-TTS (v1 Base)",
            category="modern_expressive",
            license="MIT code / CC-BY-NC weights",
            commercial_ok=False,
            default_base_checkpoint=DEFAULT_BASE,
            train_method="Official finetune_cli",
            sample_rate=24000,
            min_vram_gb=12,
            recommended_vram_gb=24,
            t4_compatible=True,
            windows_support="native",
            supports_multi_speaker=True,
            supports_inline_tags=False,
            languages=["en", "zh", "bilingual"],
            turkish_note="Base weights are CC-BY-NC (non-commercial) and focused on EN/ZH; fine-tune required for Turkish.",
            emotion_controls_schema={"ref_audio": True, "speed": {"min": 0.5, "max": 2.0, "default": 1.0}},
            description_tr="Flow-matching tabanlı referans ses prosodi transfer modeli. T4 uyumlu; ağırlıklar ticari olmayan CC-BY-NC lisanslıdır.",
            description_en="Flow-matching voice cloning via reference audio prosody. T4 compatible; pretrained weights are CC-BY-NC (non-commercial).",
            presets={
                "quick": {"total_steps": 400, "save_every": 100, "learning_rate": 1e-5, "batch_size": 2, "grad_accum": 2},
                "quality": {"total_steps": 1200, "save_every": 200, "learning_rate": 1e-5, "batch_size": 2, "grad_accum": 4},
            },
        )

    def install_packages(self, os_name: str = "posix") -> list[str]:
        _ = os_name
        return ["torch", "torchaudio", "f5-tts", "peft", "soundfile"]

    def prepare_dataset(self, canonical_manifest_path: Path, output_dir: Path, config: PrepareConfig) -> dict[str, Any]:
        clips = load_filtered_clips(canonical_manifest_path, config, require_single_speaker=False)
        return write_ljspeech_csv(
            clips,
            output_dir,
            keep_inline_tags=False,
            include_lang_speaker=True,
            dataset_dir=canonical_manifest_path.parent,
            materialize_wavs=True,
        )

    def build_train_command(self, venv_python: Path, job_dir: Path, config: TrainConfig) -> list[str]:
        return write_train_cfg_and_cmd(
            venv_python,
            "f5_tts",
            job_dir,
            config,
            DEFAULT_BASE,
            extra_payload={"method": "finetune_cli", "exp_name": "F5TTS_v1_Base"},
        )

    def build_infer_command(
        self, venv_python: Path, checkpoint_dir: Path | None, request: InferRequest, out_wav_path: Path
    ) -> list[str]:
        return write_infer_cfg_and_cmd(
            venv_python,
            "f5_tts",
            checkpoint_dir,
            request,
            out_wav_path,
            DEFAULT_BASE,
            keep_inline_tags=False,
        )
