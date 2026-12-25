"""Zero-dependency CPU dry-run simulator exercising the full JSONL runner protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from vocatuner.datasets.preprocess import balance_bilingual_clips, read_manifest
from vocatuner.models.base import (
    InferRequest,
    ModelAdapter,
    ModelSpec,
    PrepareConfig,
    TrainConfig,
    emit_jsonl,
    extract_inline_tags,
)


class DryRunAdapter(ModelAdapter):
    """Built-in simulator for CPU preview, CI verification, and end-to-end testing."""

    @property
    def spec(self) -> ModelSpec:
        return ModelSpec(
            id="dry_run",
            display_name="Demo / Dry-Run Simulator",
            category="simulator",
            license="MIT (Internal)",
            commercial_ok=True,
            default_base_checkpoint="builtin://dry-run-v1",
            train_method="Simulated LoRA Loop",
            sample_rate=24000,
            min_vram_gb=0,
            recommended_vram_gb=0,
            t4_compatible=True,
            windows_support="native",
            supports_multi_speaker=True,
            supports_inline_tags=True,
            languages=["tr", "en", "bilingual", "multilingual"],
            emotion_controls_schema={
                "inline_tags": ["<laugh>", "<chuckle>", "<sigh>", "<gasp>"],
                "sliders": ["happy", "sad", "angry", "energy"],
            },
            description_tr="GPU olmadan tüm veri hazırlama, eğitim, SSE grafik ve A/B ses akışını test eden simülatör.",
            description_en="Zero-dependency CPU simulator for testing the full fine-tuning, SSE, and A/B audio pipeline.",
            presets={
                "quick": {"total_steps": 20, "save_every": 10, "learning_rate": 1e-4},
                "balanced": {"total_steps": 50, "save_every": 25, "learning_rate": 8e-5},
            },
        )

    def install_packages(self, os_name: str = "posix") -> list[str]:
        return []

    def prepare_dataset(
        self,
        canonical_manifest_path: Path,
        output_dir: Path,
        config: PrepareConfig,
    ) -> dict[str, Any]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        clips = [c for c in read_manifest(canonical_manifest_path, config.dataset_id) if c.enabled]
        if config.selected_speaker:
            clips = [c for c in clips if c.speaker == config.selected_speaker]
        clips = balance_bilingual_clips(clips, enabled=config.bilingual_balance, max_oversample=config.max_oversample)
        out_manifest = output_dir / "train.jsonl"
        lines = [json.dumps(c.model_dump(exclude={"dataset_id"}), ensure_ascii=False) for c in clips]
        out_manifest.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        speakers = sorted({c.speaker for c in clips})
        languages = sorted({c.language for c in clips})
        return {"clip_count": len(clips), "speakers": speakers, "languages": languages, "manifest": str(out_manifest)}

    def build_train_command(self, venv_python: Path, job_dir: Path, config: TrainConfig) -> list[str]:
        cfg_file = Path(job_dir) / "dry_run_train_cfg.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "job_dir": str(job_dir),
                    "total_steps": config.total_steps,
                    "save_every": config.save_every,
                    "learning_rate": config.learning_rate,
                }
            ),
            encoding="utf-8",
        )
        return [str(venv_python), "-m", "vocatuner.models.adapters.dry_run", "train", "--config", str(cfg_file)]

    def build_infer_command(
        self,
        venv_python: Path,
        checkpoint_dir: Path | None,
        request: InferRequest,
        out_wav_path: Path,
    ) -> list[str]:
        req_file = Path(out_wav_path).with_suffix(".req.json")
        req_file.parent.mkdir(parents=True, exist_ok=True)
        req_file.write_text(
            json.dumps(
                {
                    "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir else None,
                    "text": request.text,
                    "language": request.language,
                    "speaker_id": request.speaker_id,
                    "emotion_controls": request.emotion_controls,
                    "out_wav_path": str(out_wav_path),
                }
            ),
            encoding="utf-8",
        )
        return [str(venv_python), "-m", "vocatuner.models.adapters.dry_run", "infer", "--request", str(req_file)]


def _run_train(config_path: Path) -> int:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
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


def _run_infer(request_path: Path) -> int:
    req = json.loads(request_path.read_text(encoding="utf-8"))
    out_wav = Path(req["out_wav_path"])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    text = str(req.get("text", "test"))
    tags = extract_inline_tags(text)
    is_finetuned = bool(req.get("checkpoint_dir"))
    speaker = str(req.get("speaker_id") or "default")

    sr = 24000
    duration = min(4.0, max(1.0, len(text) * 0.055))
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False, dtype=np.float32)

    # Audibly distinguish base vs fine-tuned checkpoint and speaker identity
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
    request_path.unlink(missing_ok=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vocatuner.dry_run")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_train = sub.add_parser("train")
    p_train.add_argument("--config", required=True)
    p_infer = sub.add_parser("infer")
    p_infer.add_argument("--request", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "train":
        return _run_train(Path(args.config))
    return _run_infer(Path(args.request))


if __name__ == "__main__":
    sys.exit(main())
