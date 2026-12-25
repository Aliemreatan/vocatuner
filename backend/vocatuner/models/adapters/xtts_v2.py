"""Coqui XTTS-v2 classic multilingual adapter using the maintained idiap/coqui-ai-TTS fork."""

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

DEFAULT_BASE = "tts_models/multilingual/multi-dataset/xtts_v2"


class XTTSv2Adapter(ModelAdapter):
    @property
    def spec(self) -> ModelSpec:
        return ModelSpec(
            id="xtts_v2",
            display_name="Coqui XTTS-v2",
            category="classic_lightweight",
            license="Coqui Public Model License (Non-Commercial)",
            commercial_ok=False,
            default_base_checkpoint=DEFAULT_BASE,
            train_method="GPT Encoder SFT",
            sample_rate=22050,
            min_vram_gb=12,
            recommended_vram_gb=16,
            t4_compatible=True,
            windows_support="native",
            supports_multi_speaker=True,
            supports_inline_tags=False,
            languages=["tr", "en", "es", "fr", "de", "it", "pt", "pl", "ru", "nl", "cs", "ar", "zh-cn", "ja", "hu", "ko", "hi"],
            emotion_controls_schema={
                "ref_audio": True,
                "temperature": {"min": 0.1, "max": 1.2, "default": 0.75},
                "speed": {"min": 0.5, "max": 2.0, "default": 1.0},
            },
            description_tr="Türkçe ve İngilizce dahil 17 yerleşik dilde klasik ses klonlama ve GPT ince ayar modeli. Ticari kullanıma kapalıdır.",
            description_en="Classic 17-language (including Turkish & English) voice cloning and GPT fine-tuning model. Non-commercial license.",
            presets={
                "quick": {"total_steps": 300, "save_every": 100, "learning_rate": 5e-6, "batch_size": 2, "grad_accum": 4},
                "quality": {"total_steps": 1000, "save_every": 200, "learning_rate": 5e-6, "batch_size": 2, "grad_accum": 8},
            },
        )

    def install_packages(self, os_name: str = "posix") -> list[str]:
        _ = os_name
        return ["torch", "torchaudio", "coqui-tts", "soundfile"]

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
            "xtts_v2",
            job_dir,
            config,
            DEFAULT_BASE,
            extra_payload={"method": "gpt_sft", "sample_rate": 22050},
        )

    def build_infer_command(
        self, venv_python: Path, checkpoint_dir: Path | None, request: InferRequest, out_wav_path: Path
    ) -> list[str]:
        return write_infer_cfg_and_cmd(
            venv_python,
            "xtts_v2",
            checkpoint_dir,
            request,
            out_wav_path,
            DEFAULT_BASE,
            keep_inline_tags=False,
        )
