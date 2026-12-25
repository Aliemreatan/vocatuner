"""Runtime environment detection and application settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping

from vocatuner.auth import generate_access_token

RuntimeEnv = Literal["colab", "kaggle", "runpod", "local"]


@dataclass(frozen=True)
class AppSettings:
    data_dir: Path
    envs_dir: Path
    host: str
    port: int
    runtime_env: RuntimeEnv
    auth_enabled: bool
    access_token: str | None
    allow_private_urls: bool = False
    max_download_bytes: int = 500 * 1024 * 1024


def detect_runtime_env(
    env: Mapping[str, str] | None = None,
    colab_marker: bool | None = None,
    kaggle_marker: bool | None = None,
) -> RuntimeEnv:
    """Detect whether VocaTuner runs on RunPod, Colab, Kaggle, or local machine."""
    environ = env if env is not None else os.environ
    if environ.get("RUNPOD_POD_ID"):
        return "runpod"
    if colab_marker is None:
        colab_marker = Path("/content").exists() and (
            "COLAB_RELEASE_TAG" in environ or "COLAB_GPU" in environ or Path("/content/drive").exists()
        )
    if colab_marker:
        return "colab"
    if kaggle_marker is None:
        kaggle_marker = Path("/kaggle").exists() or "KAGGLE_KERNEL_RUN_TYPE" in environ
    if kaggle_marker:
        return "kaggle"
    return "local"


def _default_data_dir(runtime_env: RuntimeEnv) -> Path:
    if runtime_env == "colab":
        drive_root = Path("/content/drive/MyDrive")
        if drive_root.exists():
            return drive_root / "vocatuner"
        return Path("/content/vocatuner_data")
    if runtime_env == "kaggle":
        return Path("/kaggle/working/vocatuner")
    return Path.home() / ".vocatuner"


def _default_envs_dir(runtime_env: RuntimeEnv, data_dir: Path) -> Path:
    if runtime_env == "colab":
        return Path("/tmp/vocatuner-envs")
    return data_dir / "envs"


def build_settings(
    data_dir: Path | None = None,
    envs_dir: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 7860,
    token: str | None = None,
    no_auth: bool = False,
    allow_public_no_auth: bool = False,
) -> AppSettings:
    """Construct validated application settings for local or cloud execution."""
    runtime_env = detect_runtime_env()
    env_data = os.environ.get("VOCATUNER_DATA_DIR")
    env_envs = os.environ.get("VOCATUNER_ENVS_DIR")
    env_token = os.environ.get("VOCATUNER_TOKEN")

    resolved_data = Path(data_dir or env_data or _default_data_dir(runtime_env)).expanduser()
    resolved_envs = Path(envs_dir or env_envs or _default_envs_dir(runtime_env, resolved_data)).expanduser()

    is_local_bind = host in ("127.0.0.1", "localhost", "::1")
    if no_auth and not is_local_bind and not allow_public_no_auth:
        raise ValueError("Refusing to run with no_auth=True on a public bind address.")

    auth_enabled = not no_auth
    resolved_token: str | None = None
    if auth_enabled:
        resolved_token = token or env_token or generate_access_token()

    return AppSettings(
        data_dir=resolved_data,
        envs_dir=resolved_envs,
        host=host,
        port=port,
        runtime_env=runtime_env,
        auth_enabled=auth_enabled,
        access_token=resolved_token,
    )
