"""Optional Cloudflare quick tunnel helper for Colab and remote GPU notebooks."""

from __future__ import annotations

import re
import shutil
import subprocess
from typing import Callable


def start_cloudflared_tunnel(port: int, on_url: Callable[[str], None] | None = None) -> subprocess.Popen[str] | None:
    """Launch a cloudflared quick tunnel if cloudflared is installed; return process handle."""
    binary = shutil.which("cloudflared")
    if not binary:
        return None
    proc = subprocess.Popen(
        [binary, "tunnel", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if on_url and proc.stdout is not None:
        url_re = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
        for line in proc.stdout:
            match = url_re.search(line)
            if match:
                on_url(match.group(0))
                break
    return proc
