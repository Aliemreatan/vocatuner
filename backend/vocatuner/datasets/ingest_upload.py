"""Local file upload, browser microphone clip ingestion, and ready LJSpeech/JSONL ZIP import."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import soundfile as sf

from vocatuner.datasets.ingest_url import ALLOWED_AUDIO_EXTS, safe_extract_zip, sanitize_filename
from vocatuner.datasets.schemas import CANONICAL_EMOTIONS, ClipRecord


def save_raw_audio(dataset_dir: Path, filename: str, content: bytes) -> Path:
    """Save an uploaded raw audio file into dataset_dir/raw with sanitized filename."""
    raw_dir = Path(dataset_dir) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(filename)
    target = raw_dir / safe_name
    if target.exists():
        stem = target.stem
        suffix = target.suffix or ".wav"
        target = raw_dir / f"{stem}_{uuid.uuid4().hex[:6]}{suffix}"
    target.write_bytes(content)
    return target


def save_recorded_clip(
    dataset_dir: Path,
    dataset_id: str,
    filename: str,
    content: bytes,
    text: str,
    language: str,
    emotion: str,
    speaker: str,
) -> ClipRecord:
    """Save a browser-recorded clip, convert to mono PCM WAV if ffmpeg is present, and return ClipRecord."""
    clips_dir = Path(dataset_dir) / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    clip_id = f"clip_{uuid.uuid4().hex[:8]}"
    safe_in = save_raw_audio(dataset_dir, filename, content)
    out_wav = clips_dir / f"{clip_id}.wav"

    if shutil.which("ffmpeg"):
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", str(safe_in), "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(out_wav)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise ValueError(f"ffmpeg failed to convert recorded clip: {proc.stderr[-300:]}")
    else:
        data, sr = sf.read(str(safe_in), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        sf.write(str(out_wav), data, sr, subtype="PCM_16")

    info = sf.info(str(out_wav))
    norm_emotion = emotion if emotion in CANONICAL_EMOTIONS else "neutral"
    return ClipRecord(
        id=clip_id,
        dataset_id=dataset_id,
        audio_path=f"clips/{clip_id}.wav",
        duration_sec=round(float(info.duration), 2),
        sample_rate=int(info.samplerate),
        text=text.strip(),
        language=language.strip().lower() or "tr",
        emotion=norm_emotion,  # type: ignore[arg-type]
        speaker=speaker.strip() or "speaker_1",
        enabled=True,
        quality_flags=[],
    )


def import_ready_archive(
    dataset_dir: Path,
    zip_bytes: bytes,
    default_language: str = "tr",
    default_speaker: str = "speaker_1",
    dataset_id: str = "dataset",
) -> list[ClipRecord]:
    """Import a pre-labeled LJSpeech (metadata.csv + wavs/) or manifest.jsonl ZIP archive."""
    clips_dir = Path(dataset_dir) / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    results: list[ClipRecord] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        zp = tmp_root / "ready.zip"
        zp.write_bytes(zip_bytes)
        extract_dir = tmp_root / "extracted"
        files = safe_extract_zip(zp, extract_dir)

        manifest_file = next((f for f in files if f.name == "manifest.jsonl"), None)
        metadata_file = next((f for f in files if f.name == "metadata.csv"), None)

        if manifest_file is not None:
            for idx, line in enumerate(manifest_file.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                rel_audio = Path(str(row.get("audio_path", "")))
                if rel_audio.is_absolute() or ".." in rel_audio.parts:
                    continue
                src_audio = (manifest_file.parent / rel_audio).resolve()
                if not src_audio.exists() or src_audio.suffix.lower() not in ALLOWED_AUDIO_EXTS:
                    continue
                clip_id = sanitize_filename(str(row.get("id") or f"clip_{idx:04d}")).replace(".", "_")
                dst = clips_dir / f"{clip_id}{src_audio.suffix.lower()}"
                shutil.copy2(src_audio, dst)
                info = sf.info(str(dst))
                emo = str(row.get("emotion", "neutral"))
                results.append(
                    ClipRecord(
                        id=clip_id,
                        dataset_id=dataset_id,
                        audio_path=f"clips/{dst.name}",
                        duration_sec=round(float(info.duration), 2),
                        sample_rate=int(info.samplerate),
                        text=str(row.get("text", "")).strip(),
                        language=str(row.get("language", default_language)).strip().lower(),
                        emotion=(emo if emo in CANONICAL_EMOTIONS else "neutral"),  # type: ignore[arg-type]
                        speaker=str(row.get("speaker", default_speaker)).strip() or default_speaker,
                        enabled=bool(row.get("enabled", True)),
                        quality_flags=list(row.get("quality_flags", [])),
                    )
                )
            return results

        if metadata_file is not None:
            for idx, line in enumerate(metadata_file.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip() or "|" not in line:
                    continue
                parts = [p.strip() for p in line.split("|")]
                key = parts[0]
                text = parts[2] if len(parts) >= 3 and parts[2] else parts[1]
                speaker = parts[3] if len(parts) >= 4 and parts[3] else default_speaker
                lang = parts[4] if len(parts) >= 5 and parts[4] else default_language
                candidate_paths = [
                    metadata_file.parent / "wavs" / f"{key}.wav",
                    metadata_file.parent / "wavs" / key,
                    metadata_file.parent / f"{key}.wav",
                ]
                src_audio = next((p for p in candidate_paths if p.exists()), None)
                if src_audio is None:
                    continue
                clip_id = f"clip_{idx:04d}_{sanitize_filename(key).replace('.', '_')}"
                dst = clips_dir / f"{clip_id}.wav"
                shutil.copy2(src_audio, dst)
                info = sf.info(str(dst))
                results.append(
                    ClipRecord(
                        id=clip_id,
                        dataset_id=dataset_id,
                        audio_path=f"clips/{dst.name}",
                        duration_sec=round(float(info.duration), 2),
                        sample_rate=int(info.samplerate),
                        text=text,
                        language=lang.lower(),
                        emotion="neutral",
                        speaker=speaker,
                        enabled=True,
                        quality_flags=[],
                    )
                )
            return results

        # Fallback: archive of raw audio files without metadata
        for f in files:
            if f.suffix.lower() in ALLOWED_AUDIO_EXTS:
                save_raw_audio(dataset_dir, f.name, f.read_bytes())
        return results
