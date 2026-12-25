"""Hardware, OS, VRAM tier, and system dependency probing."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from vocatuner.config import RuntimeEnv, detect_runtime_env

VramTier = Literal["cpu_only", "t4_16gb", "gpu_24gb", "gpu_40gb_plus"]


class HardwareStatus(BaseModel):
    os_name: str
    runtime_env: RuntimeEnv
    gpu_name: str | None = None
    vram_total_mb: int | None = None
    vram_free_mb: int | None = None
    cpu_cores: int
    ram_total_mb: int
    disk_free_gb: float
    tier: VramTier
    has_ffmpeg: bool
    has_uv: bool
    has_espeak_ng: bool


def classify_vram_tier(vram_total_mb: int | None) -> VramTier:
    """Classify total GPU VRAM (MB) into studio compatibility tiers."""
    if vram_total_mb is None or vram_total_mb < 8192:
        return "cpu_only"
    if vram_total_mb < 19456:
        return "t4_16gb"
    if vram_total_mb < 33792:
        return "gpu_24gb"
    return "gpu_40gb_plus"


def _probe_nvidia_gpu() -> tuple[str | None, int | None, int | None]:
    if not shutil.which("nvidia-smi"):
        return None, None, None
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None, None, None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 3:
            return None, None, None
        return parts[0], int(float(parts[1])), int(float(parts[2]))
    except (OSError, subprocess.SubprocessError, ValueError):
        return None, None, None


def _probe_ram_mb() -> int:
    # POSIX fast path
    if hasattr(os, "sysconf"):
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return int((pages * page_size) / (1024 * 1024))
        except (ValueError, OSError):
            pass
    # Windows fallback via ctypes
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullTotalPhys / (1024 * 1024))
        except Exception:
            pass
    return 1024


def probe_hardware(data_dir: Path, runtime_env: RuntimeEnv | None = None) -> HardwareStatus:
    """Inspect local CPU, RAM, disk, NVIDIA GPU, and required audio tools."""
    target = data_dir if data_dir.exists() else data_dir.parent
    while not target.exists() and target != target.parent:
        target = target.parent
    disk = shutil.disk_usage(str(target))
    gpu_name, vram_total, vram_free = _probe_nvidia_gpu()
    sys_name = platform.system().lower() or os.name
    return HardwareStatus(
        os_name=sys_name,
        runtime_env=runtime_env or detect_runtime_env(),
        gpu_name=gpu_name,
        vram_total_mb=vram_total,
        vram_free_mb=vram_free,
        cpu_cores=os.cpu_count() or 1,
        ram_total_mb=_probe_ram_mb(),
        disk_free_gb=round(disk.free / (1024**3), 2),
        tier=classify_vram_tier(vram_total),
        has_ffmpeg=shutil.which("ffmpeg") is not None,
        has_uv=shutil.which("uv") is not None,
        has_espeak_ng=shutil.which("espeak-ng") is not None,
    )
