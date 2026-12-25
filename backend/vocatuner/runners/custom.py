"""Standalone custom HF PEFT isolated runner with a real Trainer loop."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _protocol import emit_jsonl, run_runner_cli  # noqa: E402


def _run_train(cfg: dict[str, Any]) -> int:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    job_dir = Path(cfg["job_dir"])
    manifest = job_dir / "prepared" / "train.jsonl"
    cancel_flag = job_dir / "cancel.flag"
    ckpt_root = job_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    base_model = str(cfg.get("base_model", ""))

    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = [str(r.get("text", "")).strip() for r in rows if str(r.get("text", "")).strip()]
    if not texts:
        raise RuntimeError("No non-empty text rows found in prepared manifest for custom HF PEFT training.")

    emit_jsonl({"type": "status", "stage": "loading", "message": f"Loading custom model {base_model}..."})
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(base_model)
    peft_model = get_peft_model(
        model,
        LoraConfig(
            r=int(cfg.get("lora_rank", 16)),
            lora_alpha=int(cfg.get("lora_alpha", 32)),
        ),
    )

    class JsonlCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                vram = int(torch.cuda.memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0
                emit_jsonl(
                    {
                        "type": "metric",
                        "step": state.global_step,
                        "total_steps": state.max_steps,
                        "epoch": round(state.epoch or 0.0, 2),
                        "loss": round(float(logs["loss"]), 4),
                        "lr": float(logs.get("learning_rate", 0.0)),
                        "vram_mb": vram,
                        "eta_sec": 0,
                    }
                )
            if cancel_flag.exists():
                control.should_training_stop = True

    ds = Dataset.from_list([{"text": t} for t in texts])
    tokenized = ds.map(lambda r: tokenizer(r["text"], truncation=True, max_length=1024), remove_columns=["text"])
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    total_steps = max(1, int(cfg.get("total_steps", 200)))
    targs = TrainingArguments(
        output_dir=str(ckpt_root),
        max_steps=total_steps,
        per_device_train_batch_size=int(cfg.get("batch_size", 1)),
        gradient_accumulation_steps=int(cfg.get("grad_accum", 4)),
        learning_rate=float(cfg.get("learning_rate", 1e-4)),
        logging_steps=1,
        save_steps=int(cfg.get("save_every", 50)),
        fp16=torch.cuda.is_available(),
        report_to=[],
    )
    Trainer(
        model=peft_model,
        args=targs,
        train_dataset=tokenized,
        data_collator=collator,
        callbacks=[JsonlCallback()],
    ).train(resume_from_checkpoint=cfg.get("resume_from_checkpoint") or None)

    if cancel_flag.exists():
        emit_jsonl({"type": "status", "stage": "cancelled", "message": "Custom HF PEFT training stopped via cancel.flag."})
        return 0

    ckpt_dir = ckpt_root / f"ckpt-{total_steps}"
    peft_model.save_pretrained(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))
    (ckpt_dir / "adapter_meta.json").write_text(
        json.dumps({"model_id": cfg.get("model_id", "custom"), "base_model": base_model}),
        encoding="utf-8",
    )
    emit_jsonl({"type": "checkpoint", "step": total_steps, "path": str(ckpt_dir)})
    emit_jsonl({"type": "status", "stage": "done", "message": "Custom HF PEFT adapter checkpoint saved."})
    return 0


def _run_infer(req: dict[str, Any]) -> int:
    _ = req
    emit_jsonl(
        {
            "type": "error",
            "code": "UNKNOWN",
            "message": "Custom HF PEFT models require a model-specific infer_command_template for audio decoding.",
            "hint": "Register the model with adapter_type='command_template' to decode custom audio tokens.",
        }
    )
    return 1


if __name__ == "__main__":
    sys.exit(run_runner_cli("custom", "transformers", _run_train, _run_infer))
