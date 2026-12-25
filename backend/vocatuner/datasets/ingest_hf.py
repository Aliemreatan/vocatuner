"""Curated Hugging Face presets and strictly capped streaming dataset inspection/import."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from vocatuner.datasets.schemas import (
    CANONICAL_EMOTIONS,
    ClipRecord,
    HFImportRequest,
    HFInspectRequest,
)

HF_PRESETS: list[dict[str, Any]] = [
    {
        "repo_id": "atasoglu/turkish-emotional-speech-11h",
        "title": "Turkish Emotional Speech (11h)",
        "languages": ["tr"],
        "style": "emotional",
        "speaker_mode": "multi",
        "default_max_clips": 200,
    },
    {
        "repo_id": "serdarcaglar/turkish-tts-audiobooks",
        "title": "Turkish TTS Audiobooks",
        "languages": ["tr"],
        "style": "narration",
        "speaker_mode": "multi",
        "default_max_clips": 200,
    },
    {
        "repo_id": "MrDragonFox/Elise",
        "title": "Elise (Expressive Inline Tags)",
        "languages": ["en"],
        "style": "expressive_tags",
        "speaker_mode": "single",
        "default_max_clips": 200,
    },
    {
        "repo_id": "keithito/lj_speech",
        "title": "LJSpeech (Classic Single Speaker)",
        "languages": ["en"],
        "style": "clean_neutral",
        "speaker_mode": "single",
        "default_max_clips": 200,
    },
]

_AUDIO_CANDIDATES = ("audio", "wav", "speech", "sound")
_TEXT_CANDIDATES = ("text", "transcription", "transcript", "sentence", "normalized_text", "caption")
_SPEAKER_CANDIDATES = ("speaker", "speaker_id", "speaker_name", "voice", "reader_id")
_LANG_CANDIDATES = ("language", "lang", "locale")
_EMOTION_CANDIDATES = ("emotion", "style", "mood", "sentiment")


def _default_streaming_loader(
    repo_id: str,
    config_name: str | None = None,
    split: str = "train",
    streaming: bool = True,
    token: str | None = None,
) -> Any:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face streaming requires optional dependency 'datasets'. "
            "Install with: pip install 'vocatuner[audio]'"
        ) from exc
    kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if token:
        kwargs["token"] = token
    if config_name:
        return load_dataset(repo_id, config_name, **kwargs)
    return load_dataset(repo_id, **kwargs)


def detect_columns(row: dict[str, Any]) -> dict[str, str | None]:
    """Guess audio, text, speaker, language, and emotion column names from a sample row."""
    keys = list(row.keys())
    lower_map = {k.lower(): k for k in keys}

    def pick(candidates: tuple[str, ...]) -> str | None:
        for cand in candidates:
            if cand in lower_map:
                return lower_map[cand]
        for cand in candidates:
            for k in keys:
                if cand in k.lower():
                    return k
        return None

    return {
        "audio_col": pick(_AUDIO_CANDIDATES),
        "text_col": pick(_TEXT_CANDIDATES),
        "speaker_col": pick(_SPEAKER_CANDIDATES),
        "lang_col": pick(_LANG_CANDIDATES),
        "emotion_col": pick(_EMOTION_CANDIDATES),
    }


def inspect_hf_dataset(
    req: HFInspectRequest,
    loader: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Peek at the first 3 streaming rows of a Hugging Face dataset to infer its schema."""
    load_fn = loader or _default_streaming_loader
    stream = load_fn(
        req.repo_id,
        config_name=req.config_name,
        split=req.split,
        streaming=True,
        token=req.hf_token,
    )
    samples: list[dict[str, Any]] = []
    columns: list[str] = []
    suggested: dict[str, str | None] = {
        "audio_col": None,
        "text_col": None,
        "speaker_col": None,
        "lang_col": None,
        "emotion_col": None,
    }
    for idx, row in enumerate(stream):
        if idx == 0 and isinstance(row, dict):
            columns = list(row.keys())
            suggested = detect_columns(row)
        preview: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, dict) and "sampling_rate" in v:
                arr = v.get("array")
                length = len(arr) if arr is not None else 0
                preview[k] = f"<audio sr={v.get('sampling_rate')} samples={length}>"
            else:
                preview[k] = str(v)[:160]
        samples.append(preview)
        if len(samples) >= 3:
            break
    return {
        "repo_id": req.repo_id,
        "split": req.split,
        "columns": columns,
        "suggested_columns": suggested,
        "sample_rows": samples,
    }


def _extract_audio_array(audio_obj: Any) -> tuple[np.ndarray, int] | None:
    if isinstance(audio_obj, dict) and audio_obj.get("array") is not None and audio_obj.get("sampling_rate"):
        arr = np.asarray(audio_obj["array"], dtype=np.float32)
        sr = int(audio_obj["sampling_rate"])
        if arr.size == 0 or sr <= 0:
            return None
        if arr.ndim > 1:
            arr = arr.mean(axis=-1 if arr.shape[-1] <= 8 else 0)
        return arr, sr
    if hasattr(audio_obj, "get_all_samples"):
        decoded = audio_obj.get_all_samples()
        data = getattr(decoded, "data", None)
        sr = int(getattr(decoded, "sample_rate", 0))
        if data is None or sr <= 0:
            return None
        arr = data.cpu().numpy() if hasattr(data, "cpu") else np.asarray(data)
        arr = arr.astype(np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=0 if arr.shape[0] <= 8 else -1)
        if arr.size == 0:
            return None
        return arr, sr
    return None


def import_hf_dataset(
    dataset_dir: Path,
    dataset_id: str,
    req: HFImportRequest,
    loader: Callable[..., Any] | None = None,
    on_progress: Callable[[float, str], None] | None = None,
    cancel_flag: Path | None = None,
    max_scanned_rows: int | None = None,
) -> list[ClipRecord]:
    """Stream rows from Hugging Face, saving mono WAV clips until max_clips, max_minutes, or scan cap is reached."""
    load_fn = loader or _default_streaming_loader
    stream = load_fn(
        req.repo_id,
        config_name=req.config_name,
        split=req.split,
        streaming=True,
        token=req.hf_token,
    )
    clips_dir = Path(dataset_dir) / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    max_sec = req.max_minutes * 60.0
    scan_limit = max_scanned_rows if max_scanned_rows is not None else max(req.max_clips * 20, 5000)
    total_sec = 0.0
    scanned = 0
    speaker_col = req.speaker_col
    clips: list[ClipRecord] = []

    for row in stream:
        if cancel_flag is not None and cancel_flag.exists():
            raise RuntimeError("Hugging Face import cancelled by user.")
        if len(clips) >= req.max_clips or total_sec >= max_sec:
            break
        scanned += 1
        if scanned > scan_limit:
            if on_progress:
                on_progress(1.0, f"Stopped after scanning {scan_limit} rows ({len(clips)} matched).")
            break
        if not isinstance(row, dict):
            continue

        if req.speaker_value and not speaker_col:
            detected = detect_columns(row)
            if not detected.get("speaker_col"):
                raise ValueError("speaker_value filter was specified, but no speaker column was found in the dataset.")
            speaker_col = detected["speaker_col"]

        audio_parsed = None
        try:
            audio_parsed = _extract_audio_array(row.get(req.audio_col))
        except Exception:
            continue
        if audio_parsed is None:
            continue
        arr, sr = audio_parsed

        text_val = row.get(req.text_col)
        text = str(text_val).strip() if text_val is not None else ""
        if not text:
            continue

        spk = str(row.get(speaker_col)).strip() if speaker_col and row.get(speaker_col) is not None else req.default_speaker
        if not spk:
            spk = req.default_speaker
        if req.speaker_value and spk != req.speaker_value:
            continue

        dur = float(arr.size) / float(sr)
        if dur <= 0.1:
            continue

        lang = (
            str(row.get(req.lang_col)).strip().lower()
            if req.lang_col and row.get(req.lang_col) is not None
            else req.default_language.lower()
        )
        raw_emo = (
            str(row.get(req.emotion_col)).strip().lower()
            if req.emotion_col and row.get(req.emotion_col) is not None
            else "neutral"
        )
        emo = raw_emo if raw_emo in CANONICAL_EMOTIONS else "neutral"

        clip_id = f"hf_{len(clips) + 1:04d}_{uuid.uuid4().hex[:6]}"
        out_path = clips_dir / f"{clip_id}.wav"
        sf.write(str(out_path), arr, sr, subtype="PCM_16")

        clips.append(
            ClipRecord(
                id=clip_id,
                dataset_id=dataset_id,
                audio_path=f"clips/{out_path.name}",
                duration_sec=round(dur, 2),
                sample_rate=sr,
                text=text,
                language=lang or req.default_language.lower(),
                emotion=emo,  # type: ignore[arg-type]
                speaker=spk,
                enabled=True,
                quality_flags=[],
            )
        )
        total_sec += dur
        if on_progress:
            frac = max(len(clips) / req.max_clips, total_sec / max(max_sec, 1.0))
            on_progress(min(0.99, frac), f"Imported {len(clips)}/{req.max_clips} clips ({total_sec:.1f}s)")

    if on_progress:
        on_progress(1.0, f"Completed HF streaming import: {len(clips)} clips")
    return clips
