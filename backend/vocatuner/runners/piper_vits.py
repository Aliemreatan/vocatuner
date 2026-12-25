"""Standalone Piper (VITS / piper1-gpl) isolated runner with ONNX + config export."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _protocol import emit_jsonl, run_runner_cli, stream_subprocess_jsonl  # noqa: E402


def _find_latest_ckpt(ckpt_dir: Path) -> Path | None:
    direct = ckpt_dir / "last.ckpt"
    if direct.is_file():
        return direct
    matches = sorted(ckpt_dir.rglob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


def _run_train(cfg: dict[str, Any]) -> int:
    if importlib.util.find_spec("piper.train") is None:
        emit_jsonl(
            {
                "type": "error",
                "code": "DEPENDENCY_MISSING",
                "message": "Installed 'piper' package does not contain 'piper.train'.",
                "hint": "Click 'Prepare Environment' to install git+https://github.com/OHF-Voice/piper1-gpl.git.",
            }
        )
        return 1

    job_dir = Path(cfg["job_dir"])
    prepared_dir = job_dir / "prepared"
    if not (prepared_dir / "metadata.csv").is_file() or not (prepared_dir / "wavs").is_dir():
        raise RuntimeError("Piper VITS requires prepared/metadata.csv and prepared/wavs/.")

    cache_dir = job_dir / "piper_cache"
    ckpt_dir = job_dir / "checkpoints" / f"ckpt-{cfg.get('total_steps', 500)}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cancel_flag = job_dir / "cancel.flag"

    if importlib.util.find_spec("piper.train.preprocess") is not None:
        emit_jsonl({"type": "status", "stage": "preparing", "message": "Running Piper phonemization preprocessing..."})
        prep_rc = stream_subprocess_jsonl(
            [
                sys.executable,
                "-m",
                "piper.train.preprocess",
                "--language",
                str(cfg.get("language", "tr")),
                "--input-dir",
                str(prepared_dir),
                "--output-dir",
                str(cache_dir),
                "--dataset-format",
                "ljspeech",
                "--single-speaker",
                "--sample-rate",
                str(cfg.get("sample_rate", 22050)),
            ],
            cancel_flag=cancel_flag,
        )
        if prep_rc != 0 or cancel_flag.exists():
            return prep_rc
    else:
        cache_dir = prepared_dir

    emit_jsonl({"type": "status", "stage": "training", "message": "Launching Piper VITS training..."})
    train_cmd = [
        sys.executable,
        "-m",
        "piper.train",
        "--dataset-dir",
        str(cache_dir),
        "--max_epochs",
        str(max(1, int(cfg.get("total_steps", 500)) // 50)),
        "--batch-size",
        str(cfg.get("batch_size", 8)),
        "--default_root_dir",
        str(ckpt_dir),
    ]
    if cfg.get("resume_from_checkpoint"):
        train_cmd.extend(["--resume_from_checkpoint", str(cfg["resume_from_checkpoint"])])

    rc = stream_subprocess_jsonl(train_cmd, cancel_flag=cancel_flag)
    if rc != 0 or cancel_flag.exists():
        return rc

    if cfg.get("export_onnx", True):
        ckpt_file = _find_latest_ckpt(ckpt_dir)
        if ckpt_file is None:
            raise RuntimeError(f"Piper training exited 0 but no .ckpt file was found in {ckpt_dir}")
        onnx_path = ckpt_dir / "model.onnx"
        emit_jsonl({"type": "status", "stage": "saving", "message": f"Exporting Piper ONNX from {ckpt_file.name}..."})
        export_rc = stream_subprocess_jsonl(
            [
                sys.executable,
                "-m",
                "piper.train.export_onnx",
                "--checkpoint",
                str(ckpt_file),
                "--output-file",
                str(onnx_path),
            ],
            cancel_flag=cancel_flag,
        )
        if export_rc != 0:
            return export_rc
        src_cfg = cache_dir / "config.json"
        if src_cfg.is_file():
            shutil.copy2(src_cfg, ckpt_dir / "model.onnx.json")

    (ckpt_dir / "adapter_meta.json").write_text(
        json.dumps({"model_id": "piper_vits", "format": "onnx"}),
        encoding="utf-8",
    )
    emit_jsonl({"type": "checkpoint", "step": int(cfg.get("total_steps", 500)), "path": str(ckpt_dir)})
    emit_jsonl({"type": "status", "stage": "done", "message": "Piper VITS training and ONNX export completed."})
    return 0


def _run_infer(req: dict[str, Any]) -> int:
    import wave
    from piper import PiperVoice
    from piper.config import SynthesisConfig

    ckpt_dir = Path(req["checkpoint_dir"]) if req.get("checkpoint_dir") else Path(".")
    onnx_model = ckpt_dir / "model.onnx"
    onnx_json = ckpt_dir / "model.onnx.json"
    if not onnx_model.is_file():
        raise FileNotFoundError(f"Piper ONNX model not found at {onnx_model}")
    if not onnx_json.is_file():
        raise FileNotFoundError(f"Piper ONNX config not found at {onnx_json}")

    voice = PiperVoice.load(str(onnx_model), config_path=str(onnx_json))
    ec = req.get("emotion_controls") or {}
    syn_cfg = SynthesisConfig(
        length_scale=float(ec.get("length_scale", 1.0)),
        noise_scale=float(ec.get("noise_scale", 0.667)),
    )
    out_wav = Path(req["out_wav_path"])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wav_file:
        voice.synthesize(req["text"], wav_file, syn_config=syn_cfg)
    emit_jsonl({"type": "status", "stage": "done", "message": str(out_wav)})
    return 0


if __name__ == "__main__":
    sys.exit(run_runner_cli("piper_vits", "piper", _run_train, _run_infer))
