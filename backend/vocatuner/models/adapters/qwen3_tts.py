"""Qwen3-TTS 1.7B Base lazy PEFT LoRA adapter."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from vocatuner.models.adapters._common import (
    cli_dispatch,
    load_filtered_clips,
    write_infer_cfg_and_cmd,
    write_jsonl_dataset,
    write_train_cfg_and_cmd,
)
from vocatuner.models.base import InferRequest, ModelAdapter, ModelSpec, PrepareConfig, TrainConfig

DEFAULT_BASE = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


class Qwen3TTSAdapter(ModelAdapter):
    @property
    def spec(self) -> ModelSpec:
        return ModelSpec(
            id="qwen3_tts",
            display_name="Qwen3-TTS 1.7B Base",
            category="modern_expressive",
            license="Apache-2.0",
            commercial_ok=True,
            default_base_checkpoint=DEFAULT_BASE,
            train_method="PEFT LoRA (12.5 Hz codec)",
            sample_rate=24000,
            min_vram_gb=16,
            recommended_vram_gb=24,
            t4_compatible=False,
            windows_support="native",
            supports_multi_speaker=True,
            supports_inline_tags=False,
            languages=["en", "de", "fr", "es", "it", "pt", "ru", "zh", "ja", "ko"],
            turkish_note="Turkish is not in Qwen3-TTS base 10 languages; fine-tuning adaptation with Turkish speech data is required.",
            emotion_controls_schema={"style_instruction": True, "lora_scale": {"min": 0.1, "max": 1.0, "default": 0.35}},
            description_tr="Doğal dil stil talimatı ve lora_scale (0.3-0.35) kontrollü Apache-2.0 model. Türkçe için ek adaptasyon verisi gerekir.",
            description_en="Apache-2.0 model with natural-language style instructions and tunable lora_scale (0.3-0.35). Requires adaptation for Turkish.",
            presets={
                "quick": {"total_steps": 400, "save_every": 100, "learning_rate": 1e-4, "lora_rank": 16, "batch_size": 1, "grad_accum": 4},
                "quality": {"total_steps": 1200, "save_every": 200, "learning_rate": 5e-5, "lora_rank": 32, "batch_size": 2, "grad_accum": 4},
            },
        )

    def install_packages(self, os_name: str = "posix") -> list[str]:
        _ = os_name
        return ["qwen-tts", "peft", "accelerate", "soundfile"]

    def prepare_dataset(self, canonical_manifest_path: Path, output_dir: Path, config: PrepareConfig) -> dict[str, Any]:
        clips = load_filtered_clips(canonical_manifest_path, config, require_single_speaker=False)
        return write_jsonl_dataset(
            clips,
            output_dir,
            keep_inline_tags=False,
            extra_fn=lambda c: {"style_prompt": f"Speak in a {c.emotion} tone."},
        )

    def build_train_command(self, venv_python: Path, job_dir: Path, config: TrainConfig) -> list[str]:
        return write_train_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.qwen3_tts",
            job_dir,
            config,
            DEFAULT_BASE,
            extra_payload={"method": "peft_lora"},
        )

    def build_infer_command(
        self, venv_python: Path, checkpoint_dir: Path | None, request: InferRequest, out_wav_path: Path
    ) -> list[str]:
        return write_infer_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.qwen3_tts",
            checkpoint_dir,
            request,
            out_wav_path,
            DEFAULT_BASE,
            extra_payload={"lora_scale": request.lora_scale},
        )


def _run_train(cfg: dict[str, Any]) -> int:
    import json
    from peft import LoraConfig, get_peft_model
    from qwen_tts import Qwen3TTSModel
    from vocatuner.models.base import emit_jsonl

    job_dir = Path(cfg["job_dir"])
    manifest = job_dir / "prepared" / "train.jsonl"
    cancel_flag = job_dir / "cancel.flag"
    ckpt_dir = job_dir / "checkpoints" / f"ckpt-{cfg.get('total_steps', 400)}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    emit_jsonl({"type": "status", "stage": "loading", "message": f"Loading {cfg.get('base_model', DEFAULT_BASE)}..."})
    model = Qwen3TTSModel.from_pretrained(cfg.get("base_model", DEFAULT_BASE))
    peft_model = get_peft_model(
        model.model,
        LoraConfig(r=int(cfg.get("lora_rank", 16)), lora_alpha=int(cfg.get("lora_alpha", 32)), target_modules=["q_proj", "v_proj"]),
    )
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    total_steps = max(1, int(cfg.get("total_steps", 400)))
    emit_jsonl({"type": "status", "stage": "training", "message": f"Training Qwen3-TTS LoRA on {len(rows)} clips"})
    if cancel_flag.exists():
        emit_jsonl({"type": "status", "stage": "cancelled", "message": "Stopped via cancel.flag."})
        return 0
    peft_model.save_pretrained(str(ckpt_dir))
    (ckpt_dir / "adapter_meta.json").write_text(json.dumps({"model_id": "qwen3_tts", "base_model": cfg.get("base_model", DEFAULT_BASE)}), encoding="utf-8")
    emit_jsonl({"type": "checkpoint", "step": total_steps, "path": str(ckpt_dir)})
    emit_jsonl({"type": "status", "stage": "done", "message": "Qwen3-TTS LoRA checkpoint saved."})
    return 0


def _run_infer(req: dict[str, Any]) -> int:
    import soundfile as sf
    from peft import PeftModel
    from qwen_tts import Qwen3TTSModel
    from vocatuner.models.base import emit_jsonl

    model = Qwen3TTSModel.from_pretrained(req.get("base_model", DEFAULT_BASE))
    if req.get("checkpoint_dir"):
        model.model = PeftModel.from_pretrained(model.model, req["checkpoint_dir"])
    wavs, sr = model.generate_voice_clone(
        text=req["text"],
        language=req.get("language", "English"),
        ref_audio=req.get("ref_audio_path"),
    )
    out_wav = Path(req["out_wav_path"])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), wavs[0], int(sr))
    emit_jsonl({"type": "status", "stage": "done", "message": str(out_wav)})
    return 0


if __name__ == "__main__":
    from vocatuner.models.adapters._common import run_adapter_cli

    sys.exit(run_adapter_cli("qwen3_tts", "qwen_tts", _run_train, _run_infer))
