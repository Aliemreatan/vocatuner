"""Tests for audio preprocessing, VAD splitting, quality flags, canonical manifest, and bilingual balancing."""

import numpy as np
import soundfile as sf

from vocatuner.datasets.preprocess import (
    balance_bilingual_clips,
    compute_diagnostics,
    compute_quality_flags,
    normalize_waveform,
    preprocess_dataset,
    read_manifest,
    split_audio_energy_vad,
    write_manifest,
)
from vocatuner.datasets.schemas import ClipRecord


def test_quality_flags():
    assert set(compute_quality_flags(0.5, "", -50.0)) == {"too_short", "empty_text", "too_quiet"}
    assert compute_quality_flags(18.0, "ok", -20.0) == ["too_long"]
    assert compute_quality_flags(4.2, "Merhaba", -18.0) == []


def test_vad_splits_silence_gaps():
    sr = 16000
    tone = 0.2 * np.sin(2 * np.pi * 440 * np.arange(sr * 3) / sr)
    silence = np.zeros(sr * 1)
    audio = np.concatenate([tone, silence, tone]).astype(np.float32)
    segs = split_audio_energy_vad(audio, sr, min_sec=2.0, max_sec=12.0)
    assert len(segs) == 2


def test_normalize_waveform_targets_peak_db():
    sr = 16000
    low = (0.05 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)).astype(np.float32)
    norm = normalize_waveform(low, peak_db=-1.0)
    peak = float(np.max(np.abs(norm)))
    assert abs(peak - 10 ** (-1.0 / 20.0)) < 0.02


def test_manifest_roundtrip_diagnostics_and_bilingual_balance(tmp_path):
    clips = [
        ClipRecord(
            id=f"c{i}",
            dataset_id="d1",
            audio_path=f"clips/c{i}.wav",
            duration_sec=5.0,
            sample_rate=24000,
            text="hi",
            language="tr",
            emotion="neutral",
            speaker="s1",
        )
        for i in range(6)
    ] + [
        ClipRecord(
            id="e1",
            dataset_id="d1",
            audio_path="clips/e1.wav",
            duration_sec=5.0,
            sample_rate=24000,
            text="hi",
            language="en",
            emotion="neutral",
            speaker="s2",
        )
    ]
    mp = tmp_path / "manifest.jsonl"
    write_manifest(clips, mp)
    assert len(read_manifest(mp)) == 7
    diag = compute_diagnostics(clips, ["tr", "en"])
    assert diag["languages"]["tr"]["count"] == 6
    assert diag["languages"]["en"]["warning"] is True
    assert set(diag["speakers"].keys()) == {"s1", "s2"}
    balanced = balance_bilingual_clips(clips, enabled=True, max_oversample=2)
    assert sum(1 for c in balanced if c.language == "en") == 2


def test_preprocess_dataset_runs_with_injected_transcriber(tmp_path, tiny_wav_bytes):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    (raw_dir / "talk.wav").write_bytes(tiny_wav_bytes)
    clips = preprocess_dataset(
        tmp_path,
        dataset_id="d1",
        target_languages=["tr", "en"],
        default_speaker="user_1",
        transcriber=lambda path: ("Merhaba dünya", "tr"),
    )
    assert len(clips) == 1
    assert clips[0].text == "Merhaba dünya"
    assert clips[0].language == "tr"
    assert (tmp_path / "manifest.jsonl").exists()
    out_wav = tmp_path / clips[0].audio_path
    assert out_wav.exists()
    info = sf.info(str(out_wav))
    assert info.channels == 1
