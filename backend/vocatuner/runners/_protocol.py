"""Pure Python stdlib JSONL protocol and subprocess utilities for isolated model venvs."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable

INLINE_TAGS: tuple[str, ...] = (
    "<laugh>",
    "<chuckle>",
    "<sigh>",
    "<cough>",
    "<sniffle>",
    "<groan>",
    "<yawn>",
    "<gasp>",
)

_INLINE_TAG_RE = re.compile(
    "|".join(re.escape(tag) for tag in INLINE_TAGS),
    flags=re.IGNORECASE,
)


def extract_inline_tags(text: str) -> list[str]:
    """Return lowercase inline paralinguistic tags present in text."""
    return [m.group(0).lower() for m in _INLINE_TAG_RE.finditer(text)]


def emit_jsonl(event: dict[str, Any]) -> None:
    """Emit one JSONL protocol line to stdout and flush immediately."""
    print(json.dumps(event, ensure_ascii=False), flush=True)


def lazy_runner_stub(model_id: str, required_pkg: str) -> int:
    """Emit structured JSONL error when an isolated runner lacks its required ML package."""
    emit_jsonl(
        {
            "type": "error",
            "code": "DEPENDENCY_MISSING",
            "message": f"{model_id} runtime package '{required_pkg}' is not installed in this isolated environment.",
            "hint": f"Click 'Prepare Environment' for {model_id} or run inside a GPU environment (Colab/RunPod/Windows CUDA).",
        }
    )
    return 1


def resolve_base_model(req: dict[str, Any], default_base: str) -> str:
    """Resolve base model repo/path, preferring adapter_meta.json inside checkpoint_dir when present."""
    ckpt_dir_raw = req.get("checkpoint_dir")
    if ckpt_dir_raw:
        meta_path = Path(ckpt_dir_raw) / "adapter_meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(meta, dict) and meta.get("base_model"):
                    return str(meta["base_model"])
            except (OSError, json.JSONDecodeError):
                pass
    return str(req.get("base_model") or default_base)


def stream_subprocess_jsonl(
    cmd: list[str],
    cancel_flag: Path | None = None,
    on_line: Callable[[str], None] | None = None,
) -> int:
    """Run an upstream training CLI command and stream stdout lines as JSONL log events."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    try:
        for raw in proc.stdout:
            line = raw.rstrip()
            if on_line is not None:
                on_line(line)
            else:
                emit_jsonl({"type": "log", "level": "info", "message": line})
            if cancel_flag is not None and cancel_flag.exists():
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)
                emit_jsonl({"type": "status", "stage": "cancelled", "message": "Stopped via cancel.flag."})
                return 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
    return proc.wait()


def run_runner_cli(
    model_id: str,
    required_pkg: str | None,
    train_fn: Callable[[dict[str, Any]], int],
    infer_fn: Callable[[dict[str, Any]], int],
    argv: list[str] | None = None,
) -> int:
    """Parse train/infer CLI args, verify optional dependency, and emit structured JSONL errors."""
    parser = argparse.ArgumentParser(prog=f"vocatuner.runner.{model_id}")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_train = sub.add_parser("train")
    p_train.add_argument("--config", required=True)
    p_infer = sub.add_parser("infer")
    p_infer.add_argument("--request", required=True)
    args = parser.parse_args(argv)

    if required_pkg:
        try:
            __import__(required_pkg)
        except ImportError:
            return lazy_runner_stub(model_id, required_pkg)

    try:
        if args.cmd == "train":
            cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
            return int(train_fn(cfg))
        req = json.loads(Path(args.request).read_text(encoding="utf-8"))
        return int(infer_fn(req))
    except RuntimeError as exc:
        msg = str(exc)
        if "out of memory" in msg.lower():
            emit_jsonl(
                {
                    "type": "error",
                    "code": "OOM",
                    "message": msg,
                    "hint": "Lower batch_size, enable 4-bit quantization (if supported), or choose a T4-compatible model.",
                }
            )
            return 1
        emit_jsonl({"type": "error", "code": "UNKNOWN", "message": msg, "hint": "Inspect logs.jsonl for full details."})
        return 1
    except Exception as exc:
        emit_jsonl(
            {
                "type": "error",
                "code": "UNKNOWN",
                "message": f"{type(exc).__name__}: {exc}",
                "hint": "Inspect logs.jsonl for full details.",
            }
        )
        return 1


def is_windows() -> bool:
    return os.name == "nt"
