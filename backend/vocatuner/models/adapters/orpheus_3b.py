"""Orpheus TTS 3B lazy LoRA adapter — Unsloth on POSIX/Colab, transformers+peft+bitsandbytes fallback on Windows."""

from __future__ import annotations

import os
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

DEFAULT_BASE = "canopyai/orpheus-3b-0.1-pretrained"


class Orpheus3BAdapter(ModelAdapter):
    @property
    def spec(self) -> ModelSpec:
        return ModelSpec(
            id="orpheus_3b",
            display_name="Orpheus TTS 3B",
            category="modern_expressive",
            license="Apache-2.0",
            commercial_ok=True,
            default_base_checkpoint=DEFAULT_BASE,
            train_method="Unsloth 4-bit/16-bit LoRA (POSIX) / PEFT LoRA (Windows)",
            sample_rate=24000,
            min_vram_gb=14,
            recommended_vram_gb=24,
            t4_compatible=True,
            windows_support="native_fallback",
            supports_multi_speaker=True,
            supports_inline_tags=True,
            languages=["en", "tr", "bilingual", "multilingual"],
            turkish_note="Base checkpoint English-centric; add Turkish clips or pass a Turkish base_model_override.",
            emotion_controls_schema={
                "inline_tags": ["<laugh>", "<chuckle>", "<sigh>", "<cough>", "<sniffle>", "<groan>", "<yawn>", "<gasp>"],
            },
            description_tr="Metin içi <laugh>, <sigh>, <gasp> gibi duygu etiketlerini destekleyen Llama tabanlı Apache-2.0 model. Colab T4'te 4-bit LoRA ile çalışır; Windows'ta PEFT fallback kullanır.",
            description_en="Llama-based Apache-2.0 model with inline emotion tags (<laugh>, <sigh>, <gasp>). Runs 4-bit LoRA on Colab T4; uses PEFT fallback on Windows.",
            presets={
                "quick": {"total_steps": 250, "save_every": 50, "learning_rate": 2e-4, "lora_rank": 16, "batch_size": 1, "grad_accum": 4, "quantization": "4bit"},
                "quality": {"total_steps": 800, "save_every": 100, "learning_rate": 1e-4, "lora_rank": 32, "batch_size": 2, "grad_accum": 4, "quantization": "16bit"},
            },
        )

    def install_packages(self, os_name: str = "posix") -> list[str]:
        if os_name == "nt" or os_name.startswith("win"):
            return ["transformers", "peft", "bitsandbytes", "accelerate", "snac", "soundfile"]
        return ["unsloth", "transformers", "peft", "snac", "trl", "soundfile"]

    def prepare_dataset(self, canonical_manifest_path: Path, output_dir: Path, config: PrepareConfig) -> dict[str, Any]:
        clips = load_filtered_clips(canonical_manifest_path, config, require_single_speaker=False)
        # Preserve inline paralinguistic tags (<laugh>, <sigh>, etc.) natively understood by Orpheus
        return write_jsonl_dataset(
            clips,
            output_dir,
            keep_inline_tags=True,
            extra_fn=lambda c: {"codec": "snac_24khz"},
        )

    def build_train_command(self, venv_python: Path, job_dir: Path, config: TrainConfig) -> list[str]:
        backend = "peft_bnb" if os.name == "nt" else "unsloth"
        return write_train_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.orpheus_3b",
            job_dir,
            config,
            DEFAULT_BASE,
            extra_payload={"backend": backend, "codec": "snac_24khz"},
        )

    def build_infer_command(
        self, venv_python: Path, checkpoint_dir: Path | None, request: InferRequest, out_wav_path: Path
    ) -> list[str]:
        return write_infer_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.orpheus_3b",
            checkpoint_dir,
            request,
            out_wav_path,
            DEFAULT_BASE,
            extra_payload={"codec": "snac_24khz"},
        )


def _run_train(cfg: dict[str, Any]) -> int:
    import json
    import torch
    from datasets import load_dataset
    from transformers import Trainer, TrainerCallback, TrainingArguments
    from vocatuner.models.base import emit_jsonl

    job_dir = Path(cfg["job_dir"])
    cancel_flag = job_dir / "cancel.flag"
    ckpt_root = job_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    base_model = str(cfg.get("base_model", DEFAULT_BASE))
    use_unsloth = cfg.get("backend") == "unsloth" and os.name != "nt"

    emit_jsonl({"type": "status", "stage": "loading", "message": f"Loading Orpheus 3B ({'unsloth' if use_unsloth else 'transformers+peft'})..."})
    if use_unsloth:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=base_model,
            max_seq_length=2048,
            load_in_4bit=(cfg.get("quantization") in ("auto", "4bit")),
        )
        model = FastLanguageModel.get_peft_model(model, r=int(cfg.get("lora_rank", 16)), lora_alpha=int(cfg.get("lora_alpha", 32)))
    else:
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(base_model)
        model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32, device_map="auto")
        lora_cfg = LoraConfig(r=int(cfg.get("lora_rank", 16)), lora_alpha=int(cfg.get("lora_alpha", 32)), target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        model = get_peft_model(model, lora_cfg)

    class JsonlCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                vram = int(torch.cuda.memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0
                emit_jsonl({"type": "metric", "step": state.global_step, "total_steps": state.max_steps, "epoch": round(state.epoch or 0.0, 2), "loss": round(float(logs["loss"]), 4), "lr": float(logs.get("learning_rate", 0.0)), "vram_mb": vram, "eta_sec": 0})
            if cancel_flag.exists():
                control.should_training_stop = True

    ds = load_dataset("json", data_files=str(job_dir / "prepared" / "train.jsonl"), split="train")
    tokenized = ds.map(lambda r: tokenizer(r["text"], truncation=True, max_length=2048))
    targs = TrainingArguments(
        output_dir=str(ckpt_root),
        max_steps=int(cfg.get("total_steps", 250)),
        per_device_train_batch_size=int(cfg.get("batch_size", 1)),
        gradient_accumulation_steps=int(cfg.get("grad_accum", 4)),
        learning_rate=float(cfg.get("learning_rate", 2e-4)),
        logging_steps=1,
        save_steps=int(cfg.get("save_every", 50)),
        fp16=torch.cuda.is_available(),
        report_to=[],
    )
    Trainer(model=model, args=targs, train_dataset=tokenized, callbacks=[JsonlCallback()]).train()
    final_dir = ckpt_root / f"ckpt-{cfg.get('total_steps', 250)}"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    (final_dir / "adapter_meta.json").write_text(json.dumps({"model_id": "orpheus_3b", "base_model": base_model}), encoding="utf-8")
    emit_jsonl({"type": "checkpoint", "step": int(cfg.get("total_steps", 250)), "path": str(final_dir)})
    emit_jsonl({"type": "status", "stage": "done", "message": "Orpheus 3B LoRA training completed."})
    return 0


def _run_infer(req: dict[str, Any]) -> int:
    import soundfile as sf
    import torch
    from peft import PeftModel
    from snac import SNAC
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vocatuner.models.base import emit_jsonl

    base_model = req.get("base_model", DEFAULT_BASE)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model).to(device)
    if req.get("checkpoint_dir"):
        model = PeftModel.from_pretrained(model, req["checkpoint_dir"])
    inputs = tokenizer(req["text"], return_tensors="pt").to(device)
    with torch.no_grad():
        generated = model.generate(**inputs, max_new_tokens=512, do_sample=True, temperature=0.6)
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to(device)
    audio_tokens = [int(t) - 128266 for t in generated[0].tolist() if int(t) >= 128266]
    # Decode minimal SNAC frame alignment
    n = (len(audio_tokens) // 7) * 7
    codes = [torch.tensor(audio_tokens[:n:7], device=device).unsqueeze(0)]
    if n >= 7:
        c1 = [audio_tokens[i + o] - 4096 for i in range(0, n, 7) for o in (1, 4)]
        c2 = [audio_tokens[i + o] - 8192 for i in range(0, n, 7) for o in (2, 3, 5, 6)]
        codes.append(torch.tensor(c1, device=device).unsqueeze(0))
        codes.append(torch.tensor(c2, device=device).unsqueeze(0))
        wav = snac_model.decode(codes).squeeze().cpu().numpy()
    else:
        raise RuntimeError("Model produced fewer than 7 SNAC audio tokens.")
    out_wav = Path(req["out_wav_path"])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), wav, 24000)
    emit_jsonl({"type": "status", "stage": "done", "message": str(out_wav)})
    return 0


if __name__ == "__main__":
    from vocatuner.models.adapters._common import run_adapter_cli

    sys.exit(run_adapter_cli("orpheus_3b", "snac", _run_train, _run_infer))
