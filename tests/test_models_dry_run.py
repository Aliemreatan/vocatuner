"""Tests for model adapter contract, cross-platform venv resolver, and dry_run subprocess simulator."""

import json
import subprocess
import sys
from pathlib import Path

from vocatuner.models.adapters.dry_run import DryRunAdapter
from vocatuner.models.base import InferRequest, PrepareConfig, TrainConfig, strip_inline_tags
from vocatuner.models.env_manager import is_env_ready, resolve_venv_python


def test_strip_inline_tags():
    assert strip_inline_tags("Merhaba <laugh> nasılsın? <sigh>") == "Merhaba nasılsın?"
    assert strip_inline_tags("<gasp> Wait <chuckle> really?") == "Wait really?"


def test_resolve_venv_python_cross_platform(tmp_path):
    assert resolve_venv_python(tmp_path / "env", os_name="nt") == tmp_path / "env" / "Scripts" / "python.exe"
    assert resolve_venv_python(tmp_path / "env", os_name="posix") == tmp_path / "env" / "bin" / "python"
    assert is_env_ready(tmp_path, "dry_run") is True
    assert is_env_ready(tmp_path, "voxcpm2") is False


def test_dry_run_train_and_infer_subprocess(tmp_path):
    adapter = DryRunAdapter()
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    cfg = TrainConfig(
        dataset_id="d1",
        model_id="dry_run",
        job_dir=job_dir,
        total_steps=4,
        save_every=2,
        learning_rate=1e-4,
    )
    cmd = adapter.build_train_command(Path(sys.executable), job_dir, cfg)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    events = [json.loads(line) for line in proc.stdout.strip().splitlines()]
    assert any(e["type"] == "metric" and e["step"] == 4 for e in events)
    ckpts = [e for e in events if e["type"] == "checkpoint"]
    assert len(ckpts) >= 1

    out_base = tmp_path / "base.wav"
    out_ft = tmp_path / "ft.wav"
    infer_base = adapter.build_infer_command(
        Path(sys.executable),
        None,
        InferRequest(model_id="dry_run", text="Merhaba <laugh>", language="tr"),
        out_base,
    )
    infer_ft = adapter.build_infer_command(
        Path(sys.executable),
        Path(ckpts[-1]["path"]),
        InferRequest(model_id="dry_run", text="Merhaba <laugh>", language="tr"),
        out_ft,
    )
    subprocess.run(infer_base, capture_output=True, text=True, check=True)
    subprocess.run(infer_ft, capture_output=True, text=True, check=True)
    assert out_base.exists() and out_base.stat().st_size > 1000
    assert out_ft.exists() and out_ft.stat().st_size > 1000
    # Base and fine-tuned dry-run samples should be audibly distinct
    assert out_base.read_bytes() != out_ft.read_bytes()
