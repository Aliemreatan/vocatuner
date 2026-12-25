"""Shared dataset preparation and standalone runner command helpers for lazy TTS adapters."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from vocatuner.datasets.preprocess import balance_bilingual_clips, read_manifest
from vocatuner.models.base import (
    InferRequest,
    PrepareConfig,
    TrainConfig,
    strip_inline_tags,
)
from vocatuner.runners import RUNNER_DIR

EMOTION_VECTORS: dict[str, dict[str, float]] = {
    "neutral": {"happiness": 0.0, "sadness": 0.0, "anger": 0.0, "fear": 0.0, "neutral": 1.0},
    "happy": {"happiness": 0.9, "sadness": 0.0, "anger": 0.0, "fear": 0.0, "neutral": 0.1},
    "sad": {"happiness": 0.0, "sadness": 0.9, "anger": 0.0, "fear": 0.0, "neutral": 0.1},
    "angry": {"happiness": 0.0, "sadness": 0.0, "anger": 0.9, "fear": 0.0, "neutral": 0.1},
    "fear": {"happiness": 0.0, "sadness": 0.0, "anger": 0.0, "fear": 0.9, "neutral": 0.1},
    "surprised": {"happiness": 0.6, "sadness": 0.0, "anger": 0.0, "fear": 0.3, "neutral": 0.1},
    "excited": {"happiness": 1.0, "sadness": 0.0, "anger": 0.1, "fear": 0.0, "neutral": 0.0},
    "whisper": {"happiness": 0.0, "sadness": 0.1, "anger": 0.0, "fear": 0.2, "neutral": 0.7},
}


def load_filtered_clips(
    canonical_manifest_path: Path,
    config: PrepareConfig,
    require_single_speaker: bool = False,
) -> list:
    clips = [c for c in read_manifest(canonical_manifest_path, config.dataset_id) if c.enabled]
    speakers = sorted({c.speaker for c in clips})
    if not clips:
        raise ValueError("No enabled clips found in dataset manifest.")
    if require_single_speaker and len(speakers) > 1 and not config.selected_speaker:
        raise ValueError(
            f"This model requires a single speaker, but dataset contains multiple speakers: {', '.join(speakers)}. "
            "Pass selected_speaker to choose one."
        )
    if config.selected_speaker:
        clips = [c for c in clips if c.speaker == config.selected_speaker]
        if not clips:
            raise ValueError(
                f"No enabled clips matched selected_speaker '{config.selected_speaker}'. "
                f"Available speakers: {', '.join(speakers)}"
            )
    return balance_bilingual_clips(clips, enabled=config.bilingual_balance, max_oversample=config.max_oversample)


def _resolve_clip_audio(dataset_dir: Path | None, audio_path: str) -> str:
    p = Path(audio_path)
    if p.is_absolute() or dataset_dir is None:
        return str(p)
    return str((dataset_dir / p).resolve())


def write_jsonl_dataset(
    clips: list,
    output_dir: Path,
    keep_inline_tags: bool,
    extra_fn: Any = None,
    dataset_dir: Path | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_manifest = output_dir / "train.jsonl"
    lines: list[str] = []
    for clip in clips:
        text = clip.text if keep_inline_tags else strip_inline_tags(clip.text)
        row: dict[str, Any] = {
            "id": clip.id,
            "audio": _resolve_clip_audio(dataset_dir, clip.audio_path),
            "text": text,
            "duration_sec": clip.duration_sec,
            "language": clip.language,
            "emotion": clip.emotion,
            "speaker": clip.speaker,
        }
        if extra_fn is not None:
            row.update(extra_fn(clip))
        lines.append(json.dumps(row, ensure_ascii=False))
    out_manifest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {
        "clip_count": len(clips),
        "speakers": sorted({c.speaker for c in clips}),
        "languages": sorted({c.language for c in clips}),
        "manifest": str(out_manifest),
    }


def write_ljspeech_csv(
    clips: list,
    output_dir: Path,
    keep_inline_tags: bool,
    include_lang_speaker: bool = False,
    dataset_dir: Path | None = None,
    materialize_wavs: bool = False,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    wavs_dir = output_dir / "wavs"
    if materialize_wavs:
        wavs_dir.mkdir(parents=True, exist_ok=True)
    out_csv = output_dir / "metadata.csv"
    lines: list[str] = []
    for idx, clip in enumerate(clips, start=1):
        text = (clip.text if keep_inline_tags else strip_inline_tags(clip.text)).replace("|", " ")
        resolved_audio = Path(_resolve_clip_audio(dataset_dir, clip.audio_path))
        stem = resolved_audio.stem or f"clip_{idx:04d}"
        if materialize_wavs and resolved_audio.is_file():
            dst = wavs_dir / f"{stem}{resolved_audio.suffix or '.wav'}"
            if not dst.exists():
                try:
                    os.symlink(resolved_audio, dst)
                except OSError:
                    shutil.copy2(resolved_audio, dst)
        if include_lang_speaker:
            audio_ref = f"wavs/{stem}{resolved_audio.suffix or '.wav'}" if materialize_wavs else str(resolved_audio)
            lines.append(f"{audio_ref}|{text}|{clip.speaker}|{clip.language}")
        else:
            lines.append(f"{stem}|{text}|{text}")
    out_csv.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {
        "clip_count": len(clips),
        "speakers": sorted({c.speaker for c in clips}),
        "languages": sorted({c.language for c in clips}),
        "metadata_csv": str(out_csv),
    }


def _read_ckpt_base_model(checkpoint_dir: Path | None, fallback: str) -> str:
    if checkpoint_dir is not None:
        meta_path = Path(checkpoint_dir) / "adapter_meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(meta, dict) and meta.get("base_model"):
                    return str(meta["base_model"])
            except (OSError, json.JSONDecodeError):
                pass
    return fallback


def write_train_cfg_and_cmd(
    venv_python: Path,
    runner_name: str,
    job_dir: Path,
    config: TrainConfig,
    default_base: str,
    extra_payload: dict[str, Any] | None = None,
) -> list[str]:
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = job_dir / "train_config.json"
    payload = config.model_dump(mode="json")
    payload["base_model"] = config.base_model_override or default_base
    if extra_payload:
        payload.update(extra_payload)
    cfg_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    runner_script = RUNNER_DIR / f"{runner_name}.py"
    return [str(venv_python), str(runner_script), "train", "--config", str(cfg_path)]


def write_infer_cfg_and_cmd(
    venv_python: Path,
    runner_name: str,
    checkpoint_dir: Path | None,
    request: InferRequest,
    out_wav_path: Path,
    default_base: str,
    keep_inline_tags: bool = False,
    extra_payload: dict[str, Any] | None = None,
) -> list[str]:
    req_path = Path(out_wav_path).with_suffix(".req.json")
    req_path.parent.mkdir(parents=True, exist_ok=True)
    payload = request.model_dump(mode="json")
    payload["text"] = request.text if keep_inline_tags else strip_inline_tags(request.text)
    payload["checkpoint_dir"] = str(checkpoint_dir) if checkpoint_dir else None
    payload["out_wav_path"] = str(out_wav_path)
    payload["base_model"] = _read_ckpt_base_model(checkpoint_dir, default_base)
    if extra_payload:
        payload.update(extra_payload)
    req_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    runner_script = RUNNER_DIR / f"{runner_name}.py"
    return [str(venv_python), str(runner_script), "infer", "--request", str(req_path)]
