"""Shared dataset preparation and subprocess command helpers for lazy TTS adapters."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from vocatuner.datasets.preprocess import balance_bilingual_clips, read_manifest
from vocatuner.models.base import (
    InferRequest,
    PrepareConfig,
    TrainConfig,
    emit_jsonl,
    strip_inline_tags,
)

EMOTION_VECTORS: dict[str, dict[str, float]] = {
    "neutral": {"happiness": 0.0, "sadness": 0.0, "anger": 0.0, "fear": 0.0, "neutral": 1.0},
    "happy": {"happiness": 0.9, "sadness": 0.0, "anger": 0.0, "fear": 0.0, "neutral": 0.1},
    "sad": {"happiness": 0.0, "sadness": 0.9, "anger": 0.0, "fear": 0.0, "neutral": 0.1},
    "angry": {"happiness": 0.0, "sadness": 0.0, "anger": 0.9, "fear": 0.0, "neutral": 0.1},
    "fear": {"happiness": 0.0, "sadness": 0.0, "anger": 0.0, "fear": 0.9, "neutral": 0.1},
    "surprised": {"happiness": 0.6, "sadness": 0.0, "anger": 0.0, "fear": 0.3, "neutral": 0.1},
    "excited": {"happiness": 1.0, "sadness": 0.0, "anger": 0.1, "fear": 0.0, "neutral": 0.0},
    "whisper": {"happiness": 0.0, "sadness": 0.1, "anger": 0.0, "fear": 0.2, "neutral": 0.7},
}


def load_filtered_clips(
    canonical_manifest_path: Path,
    config: PrepareConfig,
    require_single_speaker: bool = False,
) -> list:
    clips = [c for c in read_manifest(canonical_manifest_path, config.dataset_id) if c.enabled]
    speakers = sorted({c.speaker for c in clips})
    if require_single_speaker and len(speakers) > 1 and not config.selected_speaker:
        raise ValueError(
            f"This model requires a single speaker, but dataset contains multiple speakers: {', '.join(speakers)}. "
            "Pass selected_speaker to choose one."
        )
    if config.selected_speaker:
        clips = [c for c in clips if c.speaker == config.selected_speaker]
    return balance_bilingual_clips(clips, enabled=config.bilingual_balance, max_oversample=config.max_oversample)


def write_jsonl_dataset(
    clips: list,
    output_dir: Path,
    keep_inline_tags: bool,
    extra_fn: Any = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_manifest = output_dir / "train.jsonl"
    lines: list[str] = []
    for clip in clips:
        text = clip.text if keep_inline_tags else strip_inline_tags(clip.text)
        row: dict[str, Any] = {
            "id": clip.id,
            "audio": clip.audio_path,
            "text": text,
            "duration_sec": clip.duration_sec,
            "language": clip.language,
            "emotion": clip.emotion,
            "speaker": clip.speaker,
        }
        if extra_fn is not None:
            row.update(extra_fn(clip))
        lines.append(json.dumps(row, ensure_ascii=False))
    out_manifest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {
        "clip_count": len(clips),
        "speakers": sorted({c.speaker for c in clips}),
        "languages": sorted({c.language for c in clips}),
        "manifest": str(out_manifest),
    }


def write_ljspeech_csv(
    clips: list,
    output_dir: Path,
    keep_inline_tags: bool,
    include_lang_speaker: bool = False,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_csv = output_dir / "metadata.csv"
    lines: list[str] = []
    for clip in clips:
        text = (clip.text if keep_inline_tags else strip_inline_tags(clip.text)).replace("|", " ")
        stem = Path(clip.audio_path).stem
        if include_lang_speaker:
            lines.append(f"{clip.audio_path}|{text}|{clip.speaker}|{clip.language}")
        else:
            lines.append(f"{stem}|{text}|{text}")
    out_csv.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return {
        "clip_count": len(clips),
        "speakers": sorted({c.speaker for c in clips}),
        "languages": sorted({c.language for c in clips}),
        "metadata_csv": str(out_csv),
    }


def write_train_cfg_and_cmd(
    venv_python: Path,
    module_name: str,
    job_dir: Path,
    config: TrainConfig,
    default_base: str,
    extra_payload: dict[str, Any] | None = None,
) -> list[str]:
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = job_dir / "train_config.json"
    payload = config.model_dump(mode="json")
    payload["base_model"] = config.base_model_override or default_base
    if extra_payload:
        payload.update(extra_payload)
    cfg_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return [str(venv_python), "-m", module_name, "train", "--config", str(cfg_path)]


def write_infer_cfg_and_cmd(
    venv_python: Path,
    module_name: str,
    checkpoint_dir: Path | None,
    request: InferRequest,
    out_wav_path: Path,
    default_base: str,
    extra_payload: dict[str, Any] | None = None,
) -> list[str]:
    req_path = Path(out_wav_path).with_suffix(".req.json")
    req_path.parent.mkdir(parents=True, exist_ok=True)
    payload = request.model_dump(mode="json")
    payload["checkpoint_dir"] = str(checkpoint_dir) if checkpoint_dir else None
    payload["out_wav_path"] = str(out_wav_path)
    payload["base_model"] = default_base
    if extra_payload:
        payload.update(extra_payload)
    req_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return [str(venv_python), "-m", module_name, "infer", "--request", str(req_path)]


def lazy_runner_stub(model_id: str, required_pkg: str) -> int:
    """Emit structured JSONL error when an adapter runner is executed before its optional venv package is ready."""
    emit_jsonl(
        {
            "type": "error",
            "code": "DEPENDENCY_MISSING",
            "message": f"{model_id} runtime package '{required_pkg}' is not installed in this isolated environment.",
            "hint": f"Click 'Prepare Environment' for {model_id} or run inside a GPU environment (Colab/RunPod/Windows CUDA).",
        }
    )
    return 1


def stream_subprocess_jsonl(cmd: list[str], cancel_flag: Path | None = None, on_line: Any = None) -> int:
    """Run an upstream training CLI command and stream stdout lines as JSONL log events."""
    import subprocess

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip()
        if on_line is not None:
            on_line(line)
        else:
            emit_jsonl({"type": "log", "level": "info", "message": line})
        if cancel_flag is not None and cancel_flag.exists():
            proc.terminate()
            emit_jsonl({"type": "status", "stage": "cancelled", "message": "Stopped via cancel.flag."})
            return 0
    return proc.wait()


def run_adapter_cli(
    model_id: str,
    required_pkg: str,
    train_fn: Any,
    infer_fn: Any,
    argv: list[str] | None = None,
) -> int:
    """Parse train/infer CLI args, verify lazy dependency, and emit structured JSONL errors."""
    import argparse

    parser = argparse.ArgumentParser(prog=f"vocatuner.{model_id}")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_train = sub.add_parser("train")
    p_train.add_argument("--config", required=True)
    p_infer = sub.add_parser("infer")
    p_infer.add_argument("--request", required=True)
    args = parser.parse_args(argv)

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
        emit_jsonl({"type": "error", "code": "UNKNOWN", "message": f"{type(exc).__name__}: {exc}", "hint": "Inspect logs.jsonl for full details."})
        return 1


def cli_dispatch(model_id: str, required_pkg: str, argv: list[str] | None = None) -> int:
    """Backwards-compatible stub dispatcher."""
    return run_adapter_cli(
        model_id,
        required_pkg,
        lambda cfg: lazy_runner_stub(model_id, required_pkg),
        lambda req: lazy_runner_stub(model_id, required_pkg),
        argv=argv,
    )
