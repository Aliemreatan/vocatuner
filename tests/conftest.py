"""Shared pytest fixtures for VocaTuner."""

import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    d = tmp_path / "vocatuner_data"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def tiny_wav_bytes() -> bytes:
    """Generate a 1.5-second 24 kHz mono PCM sine-wave WAV in memory."""
    sr = 24000
    t = np.arange(int(sr * 1.5), dtype=np.float32) / sr
    samples = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
