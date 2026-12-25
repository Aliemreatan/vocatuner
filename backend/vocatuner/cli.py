"""Command-line entrypoint for VocaTuner."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from vocatuner.config import build_settings
from vocatuner.main import create_app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vocatuner", description="VocaTuner portable TTS fine-tuning studio")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="HTTP port (default: 7860)")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory for datasets, DB, jobs, checkpoints")
    parser.add_argument("--envs-dir", type=Path, default=None, help="Directory for lazy per-model Python venvs")
    parser.add_argument("--token", default=None, help="Single-user access token (auto-generated if omitted)")
    parser.add_argument("--no-auth", action="store_true", help="Disable token auth for strictly local 127.0.0.1 use")
    parser.add_argument("--tunnel", action="store_true", help="Start optional cloudflared quick tunnel")
    args = parser.parse_args(argv)

    settings = build_settings(
        data_dir=args.data_dir,
        envs_dir=args.envs_dir,
        host=args.host,
        port=args.port,
        token=args.token,
        no_auth=args.no_auth,
    )
    app = create_app(settings)

    url_host = "127.0.0.1" if settings.host in ("0.0.0.0", "::") else settings.host
    if settings.auth_enabled and settings.access_token:
        print(f"VocaTuner URL: http://{url_host}:{settings.port}/?token={settings.access_token}", flush=True)
    else:
        print(f"VocaTuner URL: http://{url_host}:{settings.port}/", flush=True)

    tunnel_proc = None
    if args.tunnel:
        from vocatuner.launchers.tunnel import start_cloudflared_tunnel

        def _print_tunnel(url: str) -> None:
            suffix = f"/?token={settings.access_token}" if settings.auth_enabled and settings.access_token else "/"
            print(f"Tunnel URL: {url}{suffix}", flush=True)

        tunnel_proc = start_cloudflared_tunnel(settings.port, on_url=_print_tunnel)

    try:
        uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")
    finally:
        if tunnel_proc is not None:
            tunnel_proc.terminate()


if __name__ == "__main__":
    main()
