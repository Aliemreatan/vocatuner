"""Audio normalization, energy VAD segmentation, Whisper transcription, quality flags, and bilingual balancing."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from vocatuner.datasets.schemas import ALLOWED_AUDIO_EXTS, ClipRecord


def compute_rms_dbfs(samples: np.ndarray) -> float:
    """Compute RMS level in dBFS for a float waveform in [-1, 1]."""
    if samples.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(samples.astype(np.float64)))))
    if rms <= 1e-12:
        return -120.0
    return 20.0 * math.log10(rms)


def compute_quality_flags(duration_sec: float, text: str, rms_dbfs: float) -> list[str]:
    """Return canonical quality warnings for a prepared clip."""
    flags: list[str] = []
    if duration_sec < 1.0:
        flags.append("too_short")
    if duration_sec > 15.0:
        flags.append("too_long")
    if not text or not text.strip():
        flags.append("empty_text")
    if rms_dbfs < -45.0:
        flags.append("too_quiet")
    return flags


def normalize_waveform(samples: np.ndarray, peak_db: float = -1.0) -> np.ndarray:
    """Peak-normalize mono waveform to target dBFS."""
    if samples.size == 0:
        return samples.astype(np.float32)
    arr = samples.astype(np.float32)
    peak = float(np.max(np.abs(arr)))
    if peak <= 1e-8:
        return arr
    target_amp = float(10.0 ** (peak_db / 20.0))
    return np.clip(arr * (target_amp / peak), -1.0, 1.0).astype(np.float32)


def trim_silence(samples: np.ndarray, sample_rate: int, silence_db: float = -42.0, pad_ms: int = 80) -> np.ndarray:
    """Trim leading and trailing silence below silence_db while keeping small padding."""
    if samples.size == 0:
        return samples
    thresh = 10.0 ** (silence_db / 20.0)
    idx = np.flatnonzero(np.abs(samples) > thresh)
    if idx.size == 0:
        return samples
    pad = int(sample_rate * (pad_ms / 1000.0))
    start = max(0, int(idx[0]) - pad)
    end = min(samples.size, int(idx[-1]) + pad)
    return samples[start:end]


def split_audio_energy_vad(
    samples: np.ndarray,
    sample_rate: int,
    min_sec: float = 2.0,
    max_sec: float = 12.0,
    silence_db: float = -40.0,
) -> list[tuple[int, int]]:
    """Split a long mono waveform on low-energy silence gaps into utterance ranges."""
    if samples.size == 0 or sample_rate <= 0:
        return []
    total_len = samples.size
    frame_len = max(1, int(sample_rate * 0.05))  # 50 ms frames
    thresh = 10.0 ** (silence_db / 20.0)
    min_silence_frames = max(1, int(0.35 / 0.05))  # >= 350 ms gap splits utterances

    num_frames = total_len // frame_len
    if num_frames == 0:
        return [(0, total_len)]

    active = np.zeros(num_frames, dtype=bool)
    for f in range(num_frames):
        chunk = samples[f * frame_len : (f + 1) * frame_len]
        rms = float(np.sqrt(np.mean(np.square(chunk))))
        active[f] = rms > thresh

    raw_segments: list[tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    quiet_run = 0

    for f, is_active in enumerate(active):
        if is_active:
            if not in_seg:
                in_seg = True
                seg_start = max(0, f - 1)
            quiet_run = 0
        elif in_seg:
            quiet_run += 1
            if quiet_run >= min_silence_frames:
                seg_end = min(total_len, (f - quiet_run + 2) * frame_len)
                raw_segments.append((seg_start * frame_len, seg_end))
                in_seg = False
                quiet_run = 0

    if in_seg:
        raw_segments.append((seg_start * frame_len, total_len))

    if not raw_segments:
        return [(0, total_len)]

    # Split overly long segments cleanly at max_sec
    max_samples = int(max_sec * sample_rate)
    min_samples = int(min_sec * sample_rate)
    final: list[tuple[int, int]] = []
    for s, e in raw_segments:
        if e - s > max_samples:
            pos = s
            while pos < e:
                nxt = min(e, pos + max_samples)
                final.append((pos, nxt))
                pos = nxt
        elif e - s >= min_samples or not final:
            final.append((s, e))
        else:
            prev_s, _ = final[-1]
            if e - prev_s <= max_samples:
                final[-1] = (prev_s, e)
            else:
                final.append((s, e))
    return final


def write_manifest(clips: list[ClipRecord], manifest_path: Path) -> None:
    """Write canonical manifest.jsonl atomically."""
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(c.model_dump(exclude={"dataset_id"}), ensure_ascii=False) for c in clips]
    manifest_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def read_manifest(manifest_path: Path, dataset_id: str = "dataset") -> list[ClipRecord]:
    """Read canonical manifest.jsonl back into ClipRecord instances."""
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        return []
    clips: list[ClipRecord] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        data.setdefault("dataset_id", dataset_id)
        clips.append(ClipRecord.model_validate(data))
    return clips


def compute_diagnostics(clips: list[ClipRecord], target_languages: list[str]) -> dict[str, Any]:
    """Compute language and speaker balance diagnostics for UI warnings."""
    enabled_clips = [c for c in clips if c.enabled]
    total_sec = sum(c.duration_sec for c in enabled_clips)

    lang_stats: dict[str, dict[str, Any]] = {}
    lang_groups: dict[str, list[ClipRecord]] = defaultdict(list)
    for c in enabled_clips:
        lang_groups[c.language].append(c)

    for lang in list(dict.fromkeys(target_languages + list(lang_groups.keys()))):
        group = lang_groups.get(lang, [])
        dur = sum(c.duration_sec for c in group)
        share = (dur / total_sec) if total_sec > 0 else 0.0
        warning = (len(target_languages) > 1 or lang in target_languages) and (
            share < 0.15 or (dur / 60.0) < 1.5
        )
        lang_stats[lang] = {
            "count": len(group),
            "duration_sec": round(dur, 2),
            "minutes": round(dur / 60.0, 2),
            "share": round(share, 4),
            "warning": warning,
        }

    spk_stats: dict[str, dict[str, Any]] = {}
    spk_groups: dict[str, list[ClipRecord]] = defaultdict(list)
    for c in enabled_clips:
        spk_groups[c.speaker].append(c)
    for spk, group in sorted(spk_groups.items()):
        dur = sum(c.duration_sec for c in group)
        spk_stats[spk] = {
            "count": len(group),
            "duration_sec": round(dur, 2),
            "minutes": round(dur / 60.0, 2),
        }

    return {
        "total_clips": len(clips),
        "enabled_clips": len(enabled_clips),
        "total_duration_sec": round(total_sec, 2),
        "flagged_clips": sum(1 for c in clips if c.quality_flags),
        "languages": lang_stats,
        "speakers": spk_stats,
    }


def balance_bilingual_clips(
    clips: list[ClipRecord],
    enabled: bool = True,
    max_oversample: int = 2,
) -> list[ClipRecord]:
    """Oversample minority language clips up to max_oversample when skew exceeds 2:1."""
    if not enabled or max_oversample <= 1:
        return list(clips)
    by_lang: dict[str, list[ClipRecord]] = defaultdict(list)
    for c in clips:
        if c.enabled:
            by_lang[c.language].append(c)
    if len(by_lang) < 2:
        return list(clips)

    counts = Counter({lang: len(items) for lang, items in by_lang.items()})
    max_count = max(counts.values())
    result = list(clips)
    for lang, items in by_lang.items():
        if not items:
            continue
        if max_count / len(items) > 2.0:
            target = min(max_count, len(items) * max_oversample)
            needed = target - len(items)
            for idx in range(needed):
                result.append(items[idx % len(items)])
    return result


def _load_mono_wav(audio_path: Path, target_sr: int = 24000) -> tuple[np.ndarray, int]:
    if shutil.which("ffmpeg"):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = Path(tf.name)
        try:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(audio_path),
                    "-ac",
                    "1",
                    "-ar",
                    str(target_sr),
                    "-af",
                    "loudnorm=I=-20:TP=-1:LRA=11",
                    "-c:a",
                    "pcm_s16le",
                    str(tmp_wav),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and tmp_wav.exists() and tmp_wav.stat().st_size > 44:
                data, sr = sf.read(str(tmp_wav), dtype="float32")
                if data.ndim > 1:
                    data = data.mean(axis=1)
                return data, int(sr)
        finally:
            tmp_wav.unlink(missing_ok=True)
    data, sr = sf.read(str(audio_path), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    return data, int(sr)


def _make_whisper_transcriber(model_size: str | None = None) -> Callable[[Path], tuple[str, str]]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Auto-transcription requires optional dependency 'faster-whisper'. "
            "Install with: pip install 'vocatuner[audio]' or pass skip_whisper=True."
        ) from exc
    size = model_size or ("small" if shutil.which("nvidia-smi") else "base")
    device = "cuda" if shutil.which("nvidia-smi") else "cpu"
    compute = "float16" if device == "cuda" else "int8"
    model = WhisperModel(size, device=device, compute_type=compute)

    def _run(path: Path) -> tuple[str, str]:
        segments, info = model.transcribe(str(path), vad_filter=True)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        lang = (info.language or "en").lower()
        return text, lang

    return _run


def preprocess_dataset(
    dataset_dir: Path,
    dataset_id: str,
    target_languages: list[str],
    default_speaker: str = "speaker_1",
    transcriber: Callable[[Path], tuple[str, str]] | None = None,
    existing_clips: list[ClipRecord] | None = None,
    skip_whisper: bool = False,
    whisper_model: str | None = None,
    on_progress: Callable[[float, str], None] | None = None,
    cancel_flag: Path | None = None,
) -> list[ClipRecord]:
    """Normalize raw audio, split with energy VAD, optionally transcribe, flag quality, and write manifest.jsonl."""
    dataset_dir = Path(dataset_dir)
    raw_dir = dataset_dir / "raw"
    raw_done_dir = dataset_dir / "raw_processed"
    clips_dir = dataset_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    default_lang = target_languages[0] if target_languages else "tr"

    raw_files = sorted(
        p for p in (raw_dir.rglob("*") if raw_dir.exists() else []) if p.is_file() and p.suffix.lower() in ALLOWED_AUDIO_EXTS
    )
    needs_transcription = bool(raw_files) or any(not (c.text or "").strip() for c in (existing_clips or []))

    active_transcriber = transcriber
    if active_transcriber is None and not skip_whisper and needs_transcription:
        try:
            active_transcriber = _make_whisper_transcriber(whisper_model)
        except RuntimeError as exc:
            active_transcriber = None
            if on_progress:
                on_progress(0.05, f"WARNING: Auto-transcription disabled: {exc}")

    prepared: list[ClipRecord] = []
    seen_ids: set[str] = set()

    # First normalize/flag any already-imported clips (e.g., HF streaming, recorded mic, or LJSpeech ZIP)
    for clip in existing_clips or []:
        if cancel_flag is not None and cancel_flag.exists():
            raise RuntimeError("Preprocessing cancelled by user.")
        src = dataset_dir / clip.audio_path
        if not src.exists():
            continue
        samples, sr = _load_mono_wav(src)
        samples = normalize_waveform(trim_silence(samples, sr))
        out_rel = f"clips/{clip.id}.wav"
        out_path = dataset_dir / out_rel
        sf.write(str(out_path), samples, sr, subtype="PCM_16")
        if src.resolve() != out_path.resolve() and src.parent == clips_dir:
            src.unlink(missing_ok=True)
        dur = round(float(samples.size) / float(sr), 2)
        text = clip.text
        lang = clip.language
        if not text and active_transcriber is not None:
            text, lang = active_transcriber(out_path)
        flags = compute_quality_flags(dur, text, compute_rms_dbfs(samples))
        seen_ids.add(clip.id)
        prepared.append(
            clip.model_copy(
                update={
                    "audio_path": out_rel,
                    "duration_sec": dur,
                    "sample_rate": sr,
                    "text": text,
                    "language": lang,
                    "quality_flags": flags,
                }
            )
        )

    # Next segment any raw audio files uploaded or downloaded, moving each to raw_processed/ after success
    seq = len(prepared) + 1
    for file_idx, raw_file in enumerate(raw_files, start=1):
        if cancel_flag is not None and cancel_flag.exists():
            raise RuntimeError("Preprocessing cancelled by user.")
        samples, sr = _load_mono_wav(raw_file)
        segments = split_audio_energy_vad(samples, sr)
        for start, end in segments:
            seg = normalize_waveform(trim_silence(samples[start:end], sr))
            if seg.size == 0:
                continue
            while f"clip_{seq:04d}" in seen_ids:
                seq += 1
            clip_id = f"clip_{seq:04d}"
            seen_ids.add(clip_id)
            seq += 1
            out_wav = clips_dir / f"{clip_id}.wav"
            sf.write(str(out_wav), seg, sr, subtype="PCM_16")
            dur = round(float(seg.size) / float(sr), 2)
            text = ""
            lang = default_lang
            if active_transcriber is not None:
                text, lang = active_transcriber(out_wav)
            flags = compute_quality_flags(dur, text, compute_rms_dbfs(seg))
            prepared.append(
                ClipRecord(
                    id=clip_id,
                    dataset_id=dataset_id,
                    audio_path=f"clips/{clip_id}.wav",
                    duration_sec=dur,
                    sample_rate=sr,
                    text=text,
                    language=lang,
                    emotion="neutral",
                    speaker=default_speaker,
                    enabled=True,
                    quality_flags=flags,
                )
            )
        rel_raw = raw_file.relative_to(raw_dir)
        dst_raw = raw_done_dir / rel_raw
        dst_raw.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(raw_file), str(dst_raw))
        if on_progress:
            on_progress(file_idx / max(len(raw_files), 1), f"Processed {raw_file.name}")

    write_manifest(prepared, dataset_dir / "manifest.jsonl")
    if on_progress:
        on_progress(1.0, f"Prepared {len(prepared)} clips")
    return prepared
