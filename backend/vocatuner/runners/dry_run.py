"""Standalone CPU dry-run simulator runner (stdlib + numpy + soundfile only)."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _protocol import emit_jsonl, extract_inline_tags, run_runner_cli  # noqa: E402


def _run_train(cfg: dict[str, Any]) -> int:
    job_dir = Path(cfg["job_dir"])
    total_steps = max(1, int(cfg.get("total_steps", 10)))
    save_every = max(1, int(cfg.get("save_every", max(1, total_steps // 2))))
    lr = float(cfg.get("learning_rate", 1e-4))
    ckpt_root = job_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    cancel_flag = job_dir / "cancel.flag"

    emit_jsonl({"type": "status", "stage": "loading", "message": "Loading dry-run simulator..."})
    emit_jsonl({"type": "status", "stage": "training", "message": f"Starting {total_steps} simulated steps"})

    loss = 2.4
    for step in range(1, total_steps + 1):
        if cancel_flag.exists():
            emit_jsonl({"type": "log", "level": "warn", "message": f"cancel.flag detected at step {step}"})
            emit_jsonl({"type": "status", "stage": "cancelled", "message": "Stopped safely."})
            return 0
        time.sleep(0.02)
        loss = max(0.18, loss * 0.88)
        epoch = round(step / max(total_steps / 2.0, 1.0), 2)
        emit_jsonl(
            {
                "type": "metric",
                "step": step,
                "total_steps": total_steps,
                "epoch": epoch,
                "loss": round(loss, 4),
                "lr": lr,
                "vram_mb": 0,
                "eta_sec": max(0, round((total_steps - step) * 0.05)),
            }
        )
        if step % save_every == 0 or step == total_steps:
            ckdir = ckpt_root / f"ckpt-{step}"
            ckdir.mkdir(parents=True, exist_ok=True)
            (ckdir / "adapter_meta.json").write_text(
                json.dumps({"model_id": "dry_run", "step": step, "loss": round(loss, 4)}),
                encoding="utf-8",
            )
            emit_jsonl({"type": "checkpoint", "step": step, "path": str(ckdir)})

    emit_jsonl({"type": "status", "stage": "done", "message": "Dry-run training completed."})
    return 0


def _run_infer(req: dict[str, Any]) -> int:
    import numpy as np
    import soundfile as sf

    out_wav = Path(req["out_wav_path"])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    text = str(req.get("text", "test"))
    tags = extract_inline_tags(text)
    is_finetuned = bool(req.get("checkpoint_dir"))
    speaker = str(req.get("speaker_id") or "default")

    sr = 24000
    duration = min(4.0, max(1.0, len(text) * 0.055))
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False, dtype=np.float32)

    spk_hash = int(hashlib.md5(speaker.encode("utf-8")).hexdigest()[:4], 16) % 60
    base_freq = (240.0 if is_finetuned else 165.0) + spk_hash
    mod_rate = 5.5 if is_finetuned else 2.2
    mod_depth = 18.0 if "<laugh>" in tags else 8.0
    freq_curve = base_freq + mod_depth * np.sin(2.0 * np.pi * mod_rate * t)
    phase = 2.0 * np.pi * np.cumsum(freq_curve) / sr
    envelope = np.sin(np.pi * np.clip(t / duration, 0.0, 1.0)) ** 0.4
    waveform = (0.32 * envelope * (0.7 * np.sin(phase) + 0.3 * np.sin(2.0 * phase))).astype(np.float32)

    sf.write(str(out_wav), waveform, sr, format="WAV", subtype="PCM_16")
    emit_jsonl(
        {
            "type": "log",
            "level": "info",
            "message": f"Synthesized dry-run WAV ({duration:.2f}s, finetuned={is_finetuned}, tags={tags})",
        }
    )
    emit_jsonl({"type": "status", "stage": "done", "message": str(out_wav)})
    return 0


def main(argv: list[str] | None = None) -> int:
    return run_runner_cli("dry_run", None, _run_train, _run_infer, argv=argv)


if __name__ == "__main__":
    sys.exit(main())
