"""Standalone F5-TTS isolated runner using upstream dataset prep and finetune_cli."""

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

from _protocol import emit_jsonl, resolve_base_model, run_runner_cli, stream_subprocess_jsonl  # noqa: E402

DEFAULT_BASE = "SWivid/F5-TTS"


def _find_checkpoint_weight(ckpt_dir: Path) -> Path | None:
    candidates = sorted(
        [*ckpt_dir.rglob("*.safetensors"), *ckpt_dir.rglob("*.pt"), *ckpt_dir.rglob("*.ckpt")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def _run_train(cfg: dict[str, Any]) -> int:
    job_dir = Path(cfg["job_dir"])
    prepared_dir = job_dir / "prepared"
    metadata_csv = prepared_dir / "metadata.csv"
    wavs_dir = prepared_dir / "wavs"
    if not metadata_csv.is_file() or not wavs_dir.is_dir():
        raise RuntimeError("F5-TTS requires prepared/metadata.csv and prepared/wavs/.")

    ckpt_dir = job_dir / "checkpoints" / f"ckpt-{cfg.get('total_steps', 400)}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cancel_flag = job_dir / "cancel.flag"
    base_model = str(cfg.get("base_model") or DEFAULT_BASE)
    ds_name = str(cfg.get("dataset_id", "custom"))
    f5_ds_dir = job_dir / "f5_dataset"

    if importlib.util.find_spec("f5_tts.train.datasets.prepare_csv_wavs") is not None:
        emit_jsonl({"type": "status", "stage": "preparing", "message": "Preparing F5-TTS Arrow dataset..."})
        prep_rc = stream_subprocess_jsonl(
            [sys.executable, "-m", "f5_tts.train.datasets.prepare_csv_wavs", str(prepared_dir), str(f5_ds_dir)],
            cancel_flag=cancel_flag,
        )
        if prep_rc != 0:
            return prep_rc
        if cancel_flag.exists():
            return 0

    emit_jsonl({"type": "status", "stage": "training", "message": "Launching F5-TTS finetune_cli..."})
    cmd = [
        sys.executable,
        "-m",
        "f5_tts.train.finetune_cli",
        "--exp_name",
        str(cfg.get("exp_name", "F5TTS_v1_Base")),
        "--learning_rate",
        str(cfg.get("learning_rate", 1e-5)),
        "--batch_size_per_gpu",
        str(cfg.get("batch_size", 2)),
        "--save_per_updates",
        str(cfg.get("save_every", 100)),
        "--epochs",
        str(max(1, int(cfg.get("total_steps", 400)) // 50)),
        "--dataset_name",
        str(f5_ds_dir if f5_ds_dir.is_dir() else ds_name),
        "--finetune",
        "--logger",
        "None",
    ]
    if cfg.get("resume_from_checkpoint"):
        cmd.extend(["--pretrain", str(cfg["resume_from_checkpoint"])])

    rc = stream_subprocess_jsonl(cmd, cancel_flag=cancel_flag)
    if rc != 0 or cancel_flag.exists():
        return rc

    # Locate produced weight file under ckpt_dir or job_dir/ckpts
    weight = _find_checkpoint_weight(job_dir)
    if weight is None:
        raise RuntimeError("F5-TTS finetune_cli exited 0 but no .safetensors/.pt checkpoint weight was found.")
    dst_weight = ckpt_dir / weight.name
    if weight.resolve() != dst_weight.resolve():
        shutil.copy2(weight, dst_weight)

    (ckpt_dir / "adapter_meta.json").write_text(
        json.dumps({"model_id": "f5_tts", "base_model": base_model, "checkpoint_file": dst_weight.name}),
        encoding="utf-8",
    )
    emit_jsonl({"type": "checkpoint", "step": int(cfg.get("total_steps", 400)), "path": str(ckpt_dir)})
    emit_jsonl({"type": "status", "stage": "done", "message": "F5-TTS fine-tuning completed."})
    return 0


def _run_infer(req: dict[str, Any]) -> int:
    from f5_tts.api import F5TTS

    _ = resolve_base_model(req, DEFAULT_BASE)
    ref_audio = req.get("ref_audio_path")
    if not ref_audio or not Path(str(ref_audio)).is_file():
        raise ValueError("F5-TTS requires a valid reference audio clip (ref_audio_path / ref_clip_id).")

    ckpt_file = ""
    if req.get("checkpoint_dir"):
        cdir = Path(str(req["checkpoint_dir"]))
        meta_path = cdir / "adapter_meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("checkpoint_file") and (cdir / meta["checkpoint_file"]).is_file():
                ckpt_file = str(cdir / meta["checkpoint_file"])
        if not ckpt_file:
            found = _find_checkpoint_weight(cdir)
            if found is None:
                raise FileNotFoundError(f"No .safetensors/.pt checkpoint file found inside {cdir}")
            ckpt_file = str(found)

    ec = req.get("emotion_controls") or {}
    tts = F5TTS(ckpt_file=ckpt_file)
    out_wav = Path(req["out_wav_path"])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tts.infer(
        ref_file=str(ref_audio),
        ref_text=str(ec.get("ref_text", "")),
        gen_text=req["text"],
        file_wave=str(out_wav),
        speed=float(ec.get("speed", 1.0)),
    )
    emit_jsonl({"type": "status", "stage": "done", "message": str(out_wav)})
    return 0


if __name__ == "__main__":
    sys.exit(run_runner_cli("f5_tts", "f5_tts", _run_train, _run_infer))
