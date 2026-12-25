"""F5-TTS (v1 Base) lazy adapter using upstream finetune_cli."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from vocatuner.models.adapters._common import (
    cli_dispatch,
    load_filtered_clips,
    write_infer_cfg_and_cmd,
    write_ljspeech_csv,
    write_train_cfg_and_cmd,
)
from vocatuner.models.base import InferRequest, ModelAdapter, ModelSpec, PrepareConfig, TrainConfig

DEFAULT_BASE = "SWivid/F5-TTS"


class F5TTSAdapter(ModelAdapter):
    @property
    def spec(self) -> ModelSpec:
        return ModelSpec(
            id="f5_tts",
            display_name="F5-TTS (v1 Base)",
            category="modern_expressive",
            license="MIT code / CC-BY-NC weights",
            commercial_ok=False,
            default_base_checkpoint=DEFAULT_BASE,
            train_method="Official finetune_cli",
            sample_rate=24000,
            min_vram_gb=12,
            recommended_vram_gb=24,
            t4_compatible=True,
            windows_support="native",
            supports_multi_speaker=True,
            supports_inline_tags=False,
            languages=["en", "zh", "bilingual"],
            turkish_note="Base weights are CC-BY-NC (non-commercial) and focused on EN/ZH; fine-tune required for Turkish.",
            emotion_controls_schema={"ref_audio": True, "speed": {"min": 0.5, "max": 2.0, "default": 1.0}},
            description_tr="Flow-matching tabanlı referans ses prosodi transfer modeli. T4 uyumlu; ağırlıklar ticari olmayan CC-BY-NC lisanslıdır.",
            description_en="Flow-matching voice cloning via reference audio prosody. T4 compatible; pretrained weights are CC-BY-NC (non-commercial).",
            presets={
                "quick": {"total_steps": 400, "save_every": 100, "learning_rate": 1e-5, "batch_size": 2, "grad_accum": 2},
                "quality": {"total_steps": 1200, "save_every": 200, "learning_rate": 1e-5, "batch_size": 2, "grad_accum": 4},
            },
        )

    def install_packages(self, os_name: str = "posix") -> list[str]:
        _ = os_name
        return ["f5-tts", "peft", "soundfile"]

    def prepare_dataset(self, canonical_manifest_path: Path, output_dir: Path, config: PrepareConfig) -> dict[str, Any]:
        clips = load_filtered_clips(canonical_manifest_path, config, require_single_speaker=False)
        return write_ljspeech_csv(clips, output_dir, keep_inline_tags=False, include_lang_speaker=True)

    def build_train_command(self, venv_python: Path, job_dir: Path, config: TrainConfig) -> list[str]:
        return write_train_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.f5_tts",
            job_dir,
            config,
            DEFAULT_BASE,
            extra_payload={"method": "finetune_cli", "exp_name": "F5TTS_v1_Base"},
        )

    def build_infer_command(
        self, venv_python: Path, checkpoint_dir: Path | None, request: InferRequest, out_wav_path: Path
    ) -> list[str]:
        return write_infer_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.f5_tts",
            checkpoint_dir,
            request,
            out_wav_path,
            DEFAULT_BASE,
        )


def _run_train(cfg: dict[str, Any]) -> int:
    import json
    from vocatuner.models.adapters._common import stream_subprocess_jsonl
    from vocatuner.models.base import emit_jsonl

    job_dir = Path(cfg["job_dir"])
    ckpt_dir = job_dir / "checkpoints" / f"ckpt-{cfg.get('total_steps', 400)}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cancel_flag = job_dir / "cancel.flag"
    emit_jsonl({"type": "status", "stage": "training", "message": "Launching F5-TTS finetune_cli..."})
    rc = stream_subprocess_jsonl(
        [
            sys.executable, "-m", "f5_tts.train.finetune_cli",
            "--exp_name", str(cfg.get("exp_name", "F5TTS_v1_Base")),
            "--learning_rate", str(cfg.get("learning_rate", 1e-5)),
            "--batch_size_per_gpu", str(cfg.get("batch_size", 2)),
            "--save_per_updates", str(cfg.get("save_every", 100)),
            "--epochs", str(max(1, int(cfg.get("total_steps", 400)) // 50)),
            "--dataset_name", str(cfg.get("dataset_id", "custom")),
        ],
        cancel_flag=cancel_flag,
    )
    if rc == 0 and not cancel_flag.exists():
        (ckpt_dir / "adapter_meta.json").write_text(json.dumps({"model_id": "f5_tts", "base_model": cfg.get("base_model", DEFAULT_BASE)}), encoding="utf-8")
        emit_jsonl({"type": "checkpoint", "step": int(cfg.get("total_steps", 400)), "path": str(ckpt_dir)})
        emit_jsonl({"type": "status", "stage": "done", "message": "F5-TTS fine-tuning completed."})
    return rc


def _run_infer(req: dict[str, Any]) -> int:
    from f5_tts.api import F5TTS
    from vocatuner.models.base import emit_jsonl

    tts = F5TTS(ckpt_file=req.get("checkpoint_dir") or "")
    out_wav = Path(req["out_wav_path"])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tts.infer(
        ref_file=req.get("ref_audio_path") or "",
        ref_text="",
        gen_text=req["text"],
        file_wave=str(out_wav),
    )
    emit_jsonl({"type": "status", "stage": "done", "message": str(out_wav)})
    return 0


if __name__ == "__main__":
    from vocatuner.models.adapters._common import run_adapter_cli

    sys.exit(run_adapter_cli("f5_tts", "f5_tts", _run_train, _run_infer))
