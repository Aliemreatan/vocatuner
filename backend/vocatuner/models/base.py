"""Standard ModelAdapter contract, metadata specs, tag sanitizers, and JSONL helpers."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from vocatuner.datasets.schemas import INLINE_TAGS

_INLINE_TAG_RE = re.compile(
    "|".join(re.escape(tag) for tag in INLINE_TAGS),
    flags=re.IGNORECASE,
)


def strip_inline_tags(text: str) -> str:
    """Remove angle-bracket paralinguistic tags so incompatible TTS models do not speak them literally."""
    cleaned = _INLINE_TAG_RE.sub(" ", text)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
    return cleaned.strip()


def extract_inline_tags(text: str) -> list[str]:
    """Return lowercase inline paralinguistic tags present in text."""
    return [m.group(0).lower() for m in _INLINE_TAG_RE.finditer(text)]


def emit_jsonl(event: dict[str, Any]) -> None:
    """Emit one JSONL protocol line to stdout and flush immediately."""
    print(json.dumps(event, ensure_ascii=False), flush=True)


class ModelSpec(BaseModel):
    id: str
    display_name: str
    category: Literal["modern_expressive", "classic_lightweight", "simulator", "custom"]
    license: str
    commercial_ok: bool
    default_base_checkpoint: str
    train_method: str
    sample_rate: int = 24000
    min_vram_gb: int = 0
    recommended_vram_gb: int = 0
    t4_compatible: bool = True
    windows_support: Literal["native", "native_fallback"] = "native"
    supports_multi_speaker: bool = True
    supports_inline_tags: bool = False
    languages: list[str] = Field(default_factory=lambda: ["tr", "en"])
    turkish_note: str | None = None
    emotion_controls_schema: dict[str, Any] = Field(default_factory=dict)
    description_tr: str = ""
    description_en: str = ""
    presets: dict[str, dict[str, Any]] = Field(default_factory=dict)


class PrepareConfig(BaseModel):
    dataset_id: str
    bilingual_balance: bool = True
    max_oversample: int = 2
    selected_speaker: str | None = None
    target_languages: list[str] = Field(default_factory=list)


class TrainConfig(BaseModel):
    dataset_id: str
    model_id: str
    job_dir: Path
    base_model_override: str | None = None
    preset: str = "quick"
    total_steps: int = 200
    save_every: int = 50
    learning_rate: float = 1e-4
    lora_rank: int = 16
    lora_alpha: int = 32
    batch_size: int = 2
    grad_accum: int = 4
    quantization: str = "auto"
    selected_speaker: str | None = None
    resume_from_checkpoint: str | None = None
    bilingual_balance: bool = True
    extra: dict[str, Any] = Field(default_factory=dict)


class InferRequest(BaseModel):
    model_id: str
    checkpoint_id: str | None = None
    text: str = Field(..., min_length=1, max_length=2000)
    language: str = "tr"
    speaker_id: str | None = None
    ref_clip_id: str | None = None
    ref_audio_path: str | None = None
    emotion_controls: dict[str, Any] = Field(default_factory=dict)
    lora_scale: float = 0.35


class ModelAdapter(ABC):
    """Base contract implemented by every built-in and custom TTS adapter."""

    @property
    @abstractmethod
    def spec(self) -> ModelSpec: ...

    @abstractmethod
    def install_packages(self, os_name: str = "posix") -> list[str]: ...

    @abstractmethod
    def prepare_dataset(
        self,
        canonical_manifest_path: Path,
        output_dir: Path,
        config: PrepareConfig,
    ) -> dict[str, Any]: ...

    @abstractmethod
    def build_train_command(
        self,
        venv_python: Path,
        job_dir: Path,
        config: TrainConfig,
    ) -> list[str]: ...

    @abstractmethod
    def build_infer_command(
        self,
        venv_python: Path,
        checkpoint_dir: Path | None,
        request: InferRequest,
        out_wav_path: Path,
    ) -> list[str]: ...

    def uses_gpu(self) -> bool:
        return self.spec.min_vram_gb > 0
