"""Canonical Pydantic schemas for datasets, clips, jobs, checkpoints, and custom models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

CANONICAL_EMOTIONS: tuple[str, ...] = (
    "neutral",
    "happy",
    "sad",
    "angry",
    "fear",
    "surprised",
    "excited",
    "whisper",
)

INLINE_TAGS: tuple[str, ...] = (
    "<laugh>",
    "<chuckle>",
    "<sigh>",
    "<cough>",
    "<sniffle>",
    "<groan>",
    "<yawn>",
    "<gasp>",
)

ALLOWED_AUDIO_EXTS: set[str] = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
ALLOWED_ARCHIVE_EXTS: set[str] = {".zip", ".tar.gz", ".tgz", ".tar"}

LanguageMode = Literal["monolingual", "bilingual", "multilingual"]
SpeakerMode = Literal["single", "multi"]
EmotionLabel = Literal[
    "neutral", "happy", "sad", "angry", "fear", "surprised", "excited", "whisper"
]


class DatasetCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    language_mode: LanguageMode = "monolingual"
    target_languages: list[str] = Field(default_factory=lambda: ["tr"])
    speaker_mode: SpeakerMode = "single"
    default_speaker: str = Field(default="speaker_1", min_length=1, max_length=64)
    consent_confirmed: bool

    @field_validator("consent_confirmed")
    @classmethod
    def must_confirm_consent(cls, v: bool) -> bool:
        if not v:
            raise ValueError("Voice ownership or explicit cloning permission must be confirmed.")
        return v

    @field_validator("target_languages")
    @classmethod
    def normalize_languages(cls, langs: list[str]) -> list[str]:
        cleaned = [lang.strip().lower() for lang in langs if lang.strip()]
        if not cleaned:
            raise ValueError("At least one target language is required.")
        return list(dict.fromkeys(cleaned))


class DatasetUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    language_mode: LanguageMode | None = None
    target_languages: list[str] | None = None
    speaker_mode: SpeakerMode | None = None
    default_speaker: str | None = Field(default=None, min_length=1, max_length=64)

    @field_validator("target_languages")
    @classmethod
    def normalize_optional_languages(cls, langs: list[str] | None) -> list[str] | None:
        if langs is None:
            return None
        cleaned = [lang.strip().lower() for lang in langs if lang.strip()]
        if not cleaned:
            raise ValueError("At least one target language is required.")
        return list(dict.fromkeys(cleaned))


class DatasetRecord(BaseModel):
    id: str
    name: str
    language_mode: LanguageMode
    target_languages: list[str]
    speaker_mode: SpeakerMode
    default_speaker: str
    consent_confirmed: bool
    created_at: str
    clip_count: int = 0
    total_duration_sec: float = 0.0


class ClipRecord(BaseModel):
    id: str
    dataset_id: str
    audio_path: str
    duration_sec: float = Field(..., ge=0.0)
    sample_rate: int = Field(default=24000, gt=0)
    text: str = ""
    language: str = "tr"
    emotion: EmotionLabel = "neutral"
    speaker: str = "speaker_1"
    enabled: bool = True
    quality_flags: list[str] = Field(default_factory=list)


class ClipUpdate(BaseModel):
    text: str | None = None
    language: str | None = None
    emotion: EmotionLabel | None = None
    speaker: str | None = Field(default=None, min_length=1, max_length=64)
    enabled: bool | None = None


class HFInspectRequest(BaseModel):
    repo_id: str = Field(..., min_length=3, max_length=200)
    config_name: str | None = None
    split: str = "train"
    hf_token: str | None = None


class HFImportRequest(BaseModel):
    repo_id: str = Field(..., min_length=3, max_length=200)
    config_name: str | None = None
    split: str = "train"
    audio_col: str = "audio"
    text_col: str = "text"
    speaker_col: str | None = None
    speaker_value: str | None = None
    lang_col: str | None = None
    emotion_col: str | None = None
    default_language: str = "tr"
    default_speaker: str = "speaker_1"
    max_clips: int = Field(default=200, ge=1, le=5000)
    max_minutes: float = Field(default=15.0, gt=0.1, le=240.0)
    hf_token: str | None = None


class URLImportRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048)
    default_language: str = "tr"
    default_speaker: str = "speaker_1"


class CustomModelCreate(BaseModel):
    id: str = Field(..., pattern=r"^[a-z0-9][a-z0-9_-]{1,48}$")
    display_name: str = Field(..., min_length=1, max_length=120)
    base_repo: str = Field(..., min_length=1, max_length=240)
    adapter_type: Literal["hf_peft", "command_template"] = "hf_peft"
    category: Literal["modern_expressive", "classic_lightweight", "custom"] = "custom"
    license: str = "Custom"
    commercial_ok: bool = False
    languages: list[str] = Field(default_factory=lambda: ["tr", "en"])
    min_vram_gb: int = Field(default=12, ge=0, le=128)
    recommended_vram_gb: int = Field(default=16, ge=0, le=128)
    supports_multi_speaker: bool = True
    supports_inline_tags: bool = False
    windows_support: Literal["native", "native_fallback"] = "native"
    install_packages: list[str] = Field(default_factory=list)
    train_command_template: str | None = None
    infer_command_template: str | None = None


class JobRecord(BaseModel):
    id: str
    job_type: str
    lane: Literal["gpu_lane", "io_lane"]
    status: Literal["queued", "running", "completed", "failed", "cancelled"]
    model_id: str | None = None
    dataset_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    progress: float = 0.0
    error_message: str | None = None
    created_at: str
    updated_at: str


class CheckpointRecord(BaseModel):
    id: str
    job_id: str
    model_id: str
    name: str
    path: str
    step: int = 0
    languages: list[str] = Field(default_factory=list)
    speakers: list[str] = Field(default_factory=list)
    license: str = "Unknown"
    created_at: str


class SampleRecord(BaseModel):
    id: str
    model_id: str
    checkpoint_id: str | None = None
    text: str
    language: str
    speaker_id: str | None = None
    audio_path: str
    latency_ms: int = 0
    created_at: str
