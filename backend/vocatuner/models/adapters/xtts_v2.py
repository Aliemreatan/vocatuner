"""Coqui XTTS-v2 classic multilingual adapter using the maintained idiap/coqui-ai-TTS fork."""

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

DEFAULT_BASE = "tts_models/multilingual/multi-dataset/xtts_v2"


class XTTSv2Adapter(ModelAdapter):
    @property
    def spec(self) -> ModelSpec:
        return ModelSpec(
            id="xtts_v2",
            display_name="Coqui XTTS-v2",
            category="classic_lightweight",
            license="Coqui Public Model License (Non-Commercial)",
            commercial_ok=False,
            default_base_checkpoint=DEFAULT_BASE,
            train_method="GPT Encoder SFT",
            sample_rate=22050,
            min_vram_gb=12,
            recommended_vram_gb=16,
            t4_compatible=True,
            windows_support="native",
            supports_multi_speaker=True,
            supports_inline_tags=False,
            languages=["tr", "en", "es", "fr", "de", "it", "pt", "pl", "ru", "nl", "cs", "ar", "zh-cn", "ja", "hu", "ko", "hi"],
            emotion_controls_schema={
                "ref_audio": True,
                "temperature": {"min": 0.1, "max": 1.2, "default": 0.75},
                "speed": {"min": 0.5, "max": 2.0, "default": 1.0},
            },
            description_tr="Türkçe ve İngilizce dahil 17 yerleşik dilde klasik ses klonlama ve GPT ince ayar modeli. Ticari kullanıma kapalıdır.",
            description_en="Classic 17-language (including Turkish & English) voice cloning and GPT fine-tuning model. Non-commercial license.",
            presets={
                "quick": {"total_steps": 300, "save_every": 100, "learning_rate": 5e-6, "batch_size": 2, "grad_accum": 4},
                "quality": {"total_steps": 1000, "save_every": 200, "learning_rate": 5e-6, "batch_size": 2, "grad_accum": 8},
            },
        )

    def install_packages(self, os_name: str = "posix") -> list[str]:
        _ = os_name
        return ["coqui-tts", "soundfile"]

    def prepare_dataset(self, canonical_manifest_path: Path, output_dir: Path, config: PrepareConfig) -> dict[str, Any]:
        clips = load_filtered_clips(canonical_manifest_path, config, require_single_speaker=False)
        return write_ljspeech_csv(clips, output_dir, keep_inline_tags=False, include_lang_speaker=True)

    def build_train_command(self, venv_python: Path, job_dir: Path, config: TrainConfig) -> list[str]:
        return write_train_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.xtts_v2",
            job_dir,
            config,
            DEFAULT_BASE,
            extra_payload={"method": "gpt_sft", "sample_rate": 22050},
        )

    def build_infer_command(
        self, venv_python: Path, checkpoint_dir: Path | None, request: InferRequest, out_wav_path: Path
    ) -> list[str]:
        return write_infer_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.xtts_v2",
            checkpoint_dir,
            request,
            out_wav_path,
            DEFAULT_BASE,
        )


def _run_train(cfg: dict[str, Any]) -> int:
    import json
    from TTS.tts.configs.xtts_config import XttsConfig
    from vocatuner.models.adapters._common import stream_subprocess_jsonl
    from vocatuner.models.base import emit_jsonl

    job_dir = Path(cfg["job_dir"])
    ckpt_dir = job_dir / "checkpoints" / f"ckpt-{cfg.get('total_steps', 300)}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cancel_flag = job_dir / "cancel.flag"
    _ = XttsConfig()
    emit_jsonl({"type": "status", "stage": "training", "message": f"Starting XTTS-v2 GPT SFT ({cfg.get('base_model', DEFAULT_BASE)})"})
    rc = stream_subprocess_jsonl(
        [
            sys.executable, "-m", "TTS.bin.train_tts",
            "--config_path", str(job_dir / "train_config.json"),
            "--output_path", str(ckpt_dir),
        ],
        cancel_flag=cancel_flag,
    )
    if rc == 0 and not cancel_flag.exists():
        (ckpt_dir / "adapter_meta.json").write_text(json.dumps({"model_id": "xtts_v2", "base_model": cfg.get("base_model", DEFAULT_BASE)}), encoding="utf-8")
        emit_jsonl({"type": "checkpoint", "step": int(cfg.get("total_steps", 300)), "path": str(ckpt_dir)})
        emit_jsonl({"type": "status", "stage": "done", "message": "XTTS-v2 fine-tuning completed."})
    return rc


def _run_infer(req: dict[str, Any]) -> int:
    from TTS.api import TTS
    from vocatuner.models.base import emit_jsonl

    tts = TTS(model_name=req.get("base_model", DEFAULT_BASE))
    out_wav = Path(req["out_wav_path"])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tts.tts_to_file(
        text=req["text"],
        speaker_wav=req.get("ref_audio_path"),
        language=req.get("language", "tr"),
        file_path=str(out_wav),
    )
    emit_jsonl({"type": "status", "stage": "done", "message": str(out_wav)})
    return 0


if __name__ == "__main__":
    from vocatuner.models.adapters._common import run_adapter_cli

    sys.exit(run_adapter_cli("xtts_v2", "TTS", _run_train, _run_infer))
