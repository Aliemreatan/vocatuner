"""Local file upload, browser microphone clip ingestion, and ready LJSpeech/JSONL ZIP import."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import soundfile as sf

from vocatuner.datasets.ingest_url import _is_within, safe_extract_zip, sanitize_filename
from vocatuner.datasets.schemas import ALLOWED_AUDIO_EXTS, CANONICAL_EMOTIONS, ClipRecord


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


def _transcode_to_wav(src_path: Path, dst_wav: Path) -> None:
    if shutil.which("ffmpeg"):
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", str(src_path), "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(dst_wav)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise ValueError(f"ffmpeg failed to convert audio clip: {proc.stderr[-300:]}")
        return
    data, sr = sf.read(str(src_path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    sf.write(str(dst_wav), data, sr, subtype="PCM_16")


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
    """Convert browser-recorded audio in a temp dir so raw/ is never polluted or duplicated."""
    clips_dir = Path(dataset_dir) / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    clip_id = f"clip_{uuid.uuid4().hex[:8]}"
    out_wav = clips_dir / f"{clip_id}.wav"

    with tempfile.TemporaryDirectory() as tmp:
        safe_in = Path(tmp) / sanitize_filename(filename)
        safe_in.write_bytes(content)
        _transcode_to_wav(safe_in, out_wav)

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


def _is_safe_rel_ref(ref: str) -> bool:
    normalized = ref.replace("\\", "/").strip()
    if not normalized or re.match(r"^[A-Za-z]:", normalized):
        return False
    p = Path(normalized)
    return not p.is_absolute() and ".." not in p.parts


def _copy_audio_and_probe(src_audio: Path, dst_stem_path: Path) -> tuple[Path, sf.SoundFile]:
    ext = src_audio.suffix.lower()
    dst = dst_stem_path.with_suffix(ext)
    try:
        shutil.copy2(src_audio, dst)
        info = sf.info(str(dst))
        return dst, info
    except Exception:
        wav_dst = dst_stem_path.with_suffix(".wav")
        _transcode_to_wav(src_audio, wav_dst)
        dst.unlink(missing_ok=True)
        info = sf.info(str(wav_dst))
        return wav_dst, info


def import_ready_archive(
    dataset_dir: Path,
    zip_bytes: bytes,
    default_language: str = "tr",
    default_speaker: str = "speaker_1",
    dataset_id: str = "dataset",
) -> list[ClipRecord]:
    """Import a pre-labeled LJSpeech (metadata.csv + wavs/) or manifest.jsonl ZIP archive safely."""
    clips_dir = Path(dataset_dir) / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    results: list[ClipRecord] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        zp = tmp_root / "ready.zip"
        zp.write_bytes(zip_bytes)
        extract_dir = (tmp_root / "extracted").resolve()
        files = safe_extract_zip(zp, extract_dir)

        manifest_file = next((f for f in files if f.name == "manifest.jsonl"), None)
        metadata_file = next((f for f in files if f.name == "metadata.csv"), None)

        if manifest_file is not None:
            for idx, line in enumerate(manifest_file.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                raw_ref = str(row.get("audio_path", ""))
                if not _is_safe_rel_ref(raw_ref):
                    continue
                src_audio = (manifest_file.parent / raw_ref.replace("\\", "/")).resolve()
                if not _is_within(extract_dir, src_audio) or not src_audio.is_file():
                    continue
                if src_audio.suffix.lower() not in ALLOWED_AUDIO_EXTS:
                    continue
                clip_id = sanitize_filename(str(row.get("id") or f"clip_{idx:04d}")).replace(".", "_")
                dst, info = _copy_audio_and_probe(src_audio, clips_dir / clip_id)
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
                if not _is_safe_rel_ref(key):
                    continue
                norm_key = key.replace("\\", "/")
                text = parts[2] if len(parts) >= 3 and parts[2] else parts[1]
                speaker = parts[3] if len(parts) >= 4 and parts[3] else default_speaker
                lang = parts[4] if len(parts) >= 5 and parts[4] else default_language
                candidate_paths = [
                    metadata_file.parent / "wavs" / f"{norm_key}.wav",
                    metadata_file.parent / "wavs" / norm_key,
                    metadata_file.parent / f"{norm_key}.wav",
                ]
                src_audio = None
                for cand in candidate_paths:
                    resolved = cand.resolve()
                    if (
                        _is_within(extract_dir, resolved)
                        and resolved.is_file()
                        and resolved.suffix.lower() in ALLOWED_AUDIO_EXTS
                    ):
                        src_audio = resolved
                        break
                if src_audio is None:
                    continue
                clip_id = f"clip_{idx:04d}_{sanitize_filename(key).replace('.', '_')}"
                dst, info = _copy_audio_and_probe(src_audio, clips_dir / clip_id)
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

        for f in files:
            if f.suffix.lower() in ALLOWED_AUDIO_EXTS:
                save_raw_audio(dataset_dir, f.name, f.read_bytes())
        return results
