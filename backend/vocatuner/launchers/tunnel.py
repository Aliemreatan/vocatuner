"""Optional Cloudflare quick tunnel helper for Colab and remote GPU notebooks."""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
from typing import Callable


def start_cloudflared_tunnel(
    port: int,
    on_url: Callable[[str], None] | None = None,
    timeout_sec: float = 15.0,
) -> subprocess.Popen[str] | None:
    """Launch a cloudflared quick tunnel, draining stdout in a daemon thread to prevent pipe deadlocks."""
    binary = shutil.which("cloudflared")
    if not binary:
        return None
    proc = subprocess.Popen(
        [binary, "tunnel", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.stdout is not None:
        url_re = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
        found = threading.Event()

        def _drain() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                if not found.is_set():
                    match = url_re.search(line)
                    if match:
                        found.set()
                        if on_url:
                            on_url(match.group(0))

        t = threading.Thread(target=_drain, daemon=True)
        t.start()
        if on_url:
            deadline = time.monotonic() + timeout_sec
            while not found.is_set() and proc.poll() is None and time.monotonic() < deadline:
                found.wait(timeout=0.1)
    return proc
