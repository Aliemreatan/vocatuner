"""Lazy cross-platform per-model isolated uv/venv environment manager."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from vocatuner.models.base import ModelAdapter


def resolve_venv_python(venv_dir: Path, os_name: str | None = None) -> Path:
    """Resolve the Python executable inside a venv on Windows or POSIX."""
    effective_os = os_name if os_name is not None else os.name
    if effective_os == "nt" or effective_os.startswith("win"):
        return Path(venv_dir) / "Scripts" / "python.exe"
    return Path(venv_dir) / "bin" / "python"


def _ready_marker(envs_dir: Path, model_id: str) -> Path:
    return Path(envs_dir) / model_id / ".ready.json"


def read_env_manifest(envs_dir: Path, model_id: str) -> dict | None:
    if model_id == "dry_run":
        return {"model_id": "dry_run", "packages": [], "builtin": True}
    marker = _ready_marker(envs_dir, model_id)
    if not marker.exists():
        return None
    try:
        return json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def is_env_ready(envs_dir: Path, model_id: str) -> bool:
    if model_id == "dry_run":
        return True
    marker = _ready_marker(envs_dir, model_id)
    if not marker.exists():
        return False
    venv_py = resolve_venv_python(Path(envs_dir) / model_id)
    return venv_py.exists()


def install_model_env(
    envs_dir: Path,
    adapter: ModelAdapter,
    on_log: Callable[[str], None] | None = None,
    cancel_flag: Path | None = None,
    runner: Callable[[list[str]], int] | None = None,
) -> Path:
    """Lazily create an isolated venv for a model and install its pinned packages."""
    model_id = adapter.spec.id
    if model_id == "dry_run":
        if on_log:
            on_log("dry_run uses current Python interpreter; no installation required.")
        return Path(sys.executable)

    envs_dir = Path(envs_dir)
    venv_dir = envs_dir / model_id
    venv_dir.mkdir(parents=True, exist_ok=True)
    venv_py = resolve_venv_python(venv_dir)
    packages = adapter.install_packages(os.name)
    uv_bin = shutil.which("uv")

    def _run_cmd(cmd: list[str]) -> None:
        if cancel_flag and cancel_flag.exists():
            raise RuntimeError("Installation cancelled by user.")
        if on_log:
            on_log(f"$ {' '.join(cmd)}")
        if runner is not None:
            rc = runner(cmd)
            if rc != 0:
                raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)}")
            return
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            if on_log:
                on_log(line.rstrip())
            if cancel_flag and cancel_flag.exists():
                proc.terminate()
                raise RuntimeError("Installation cancelled by user.")
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)}")

    if not venv_py.exists():
        if uv_bin:
            _run_cmd([uv_bin, "venv", str(venv_dir)])
        else:
            _run_cmd([sys.executable, "-m", "venv", str(venv_dir)])

    if packages:
        if uv_bin:
            _run_cmd([uv_bin, "pip", "install", "--python", str(venv_py), *packages])
        else:
            _run_cmd([str(venv_py), "-m", "pip", "install", "--upgrade", *packages])

    # Ensure vocatuner package code is importable inside the isolated venv for adapter runners
    repo_backend = str(Path(__file__).resolve().parents[2])
    _write_backend_pth(venv_dir, repo_backend)
    site_pth_flag = _ready_marker(envs_dir, model_id)
    site_pth_flag.write_text(
        json.dumps(
            {
                "model_id": model_id,
                "packages": packages,
                "os_name": os.name,
                "backend_path": repo_backend,
                "installed_at": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if on_log:
        on_log(f"Environment ready for {model_id}.")
    return venv_py


def _write_backend_pth(venv_dir: Path, repo_backend: str) -> list[Path]:
    """Write vocatuner_backend.pth into any POSIX or Windows site-packages folder found in venv_dir."""
    written: list[Path] = []
    candidates = [venv_dir / "Lib" / "site-packages"]
    candidates.extend(venv_dir.glob("lib/python*/site-packages"))
    for sp in candidates:
        if sp.is_dir():
            pth_file = sp / "vocatuner_backend.pth"
            pth_file.write_text(repo_backend + "\n", encoding="utf-8")
            written.append(pth_file)
    return written
