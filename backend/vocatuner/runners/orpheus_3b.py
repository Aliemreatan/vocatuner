"""Standalone Orpheus TTS 3B isolated runner with exact SNAC 24kHz 7-slot codec framing."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _protocol import emit_jsonl, resolve_base_model, run_runner_cli  # noqa: E402

DEFAULT_BASE = "canopyai/orpheus-3b-0.1-pretrained"

# Orpheus TTS special framing & SNAC 24kHz offset constants
START_OF_SPEECH = 128257
END_OF_SPEECH = 128258
START_OF_HUMAN = 128259
END_OF_HUMAN = 128260
START_OF_AI = 128261
END_OF_AI = 128262
END_OF_TEXT = 128009
AUDIO_TOKENS_START = 128266
SNAC_SLOT_OFFSETS: tuple[int, ...] = (0, 4096, 8192, 12288, 16384, 20480, 24576)


def encode_snac_frames(c0: list[int], c1: list[int], c2: list[int]) -> list[int]:
    """Interleave 3-level SNAC codes (rates 1:2:4) into Orpheus 7-token frames."""
    n_frames = min(len(c0), len(c1) // 2, len(c2) // 4)
    tokens: list[int] = []
    for i in range(n_frames):
        frame_vals = (
            int(c0[i]),
            int(c1[2 * i]),
            int(c2[4 * i]),
            int(c2[4 * i + 1]),
            int(c1[2 * i + 1]),
            int(c2[4 * i + 2]),
            int(c2[4 * i + 3]),
        )
        for slot, val in enumerate(frame_vals):
            if not (0 <= val < 4096):
                raise ValueError(f"SNAC code value {val} out of range [0, 4095] at slot {slot}.")
            tokens.append(AUDIO_TOKENS_START + SNAC_SLOT_OFFSETS[slot] + val)
    return tokens


def decode_snac_frames(audio_tokens: list[int]) -> tuple[list[int], list[int], list[int]]:
    """De-interleave Orpheus 7-token frames back into 3-level SNAC codebooks with bounds validation."""
    n_frames = len(audio_tokens) // 7
    if n_frames <= 0:
        raise ValueError("Model produced fewer than 7 SNAC audio tokens.")
    c0: list[int] = []
    c1: list[int] = []
    c2: list[int] = []
    for f in range(n_frames):
        base = f * 7
        vals: list[int] = []
        for slot in range(7):
            raw = int(audio_tokens[base + slot]) - AUDIO_TOKENS_START - SNAC_SLOT_OFFSETS[slot]
            if not (0 <= raw < 4096):
                raise ValueError(f"Decoded SNAC code {raw} out of range [0, 4095] at frame {f} slot {slot}.")
            vals.append(raw)
        c0.append(vals[0])
        c1.extend((vals[1], vals[4]))
        c2.extend((vals[2], vals[3], vals[5], vals[6]))
    return c0, c1, c2


def _build_training_sequence(text_ids: list[int], snac_ids: list[int]) -> list[int]:
    return [START_OF_HUMAN, *text_ids, END_OF_TEXT, END_OF_HUMAN, START_OF_AI, START_OF_SPEECH, *snac_ids, END_OF_SPEECH, END_OF_AI]


def _run_train(cfg: dict[str, Any]) -> int:
    import torch
    import torchaudio
    from datasets import Dataset
    from snac import SNAC
    from transformers import Trainer, TrainerCallback, TrainingArguments

    job_dir = Path(cfg["job_dir"])
    cancel_flag = job_dir / "cancel.flag"
    ckpt_root = job_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    base_model = str(cfg.get("base_model") or DEFAULT_BASE)
    use_unsloth = cfg.get("backend") == "unsloth" and os.name != "nt"

    emit_jsonl({"type": "status", "stage": "loading", "message": f"Loading Orpheus 3B ({'unsloth' if use_unsloth else 'transformers+peft'})..."})
    if use_unsloth:
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=base_model,
            max_seq_length=2048,
            load_in_4bit=(cfg.get("quantization") in ("auto", "4bit")),
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=int(cfg.get("lora_rank", 16)),
            lora_alpha=int(cfg.get("lora_alpha", 32)),
        )
    else:
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(base_model)
        dtype = (
            (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
            if torch.cuda.is_available()
            else torch.float32
        )
        load_kwargs: dict[str, Any] = {"torch_dtype": dtype}
        if torch.cuda.is_available():
            load_kwargs["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)
        lora_cfg = LoraConfig(
            r=int(cfg.get("lora_rank", 16)),
            lora_alpha=int(cfg.get("lora_alpha", 32)),
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        model = get_peft_model(model, lora_cfg)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to(device)
    manifest = job_dir / "prepared" / "train.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    dataset_records: list[dict[str, Any]] = []
    for row in rows:
        audio_path = Path(str(row.get("audio", "")))
        if not audio_path.is_absolute():
            audio_path = job_dir.parent.parent / "datasets" / str(cfg.get("dataset_id", "")) / audio_path
        if not audio_path.is_file():
            continue
        wav, sr = torchaudio.load(str(audio_path))
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if int(sr) != 24000:
            wav = torchaudio.functional.resample(wav, int(sr), 24000)
        with torch.no_grad():
            codes = snac_model.encode(wav.unsqueeze(0).to(device))
        snac_ids = encode_snac_frames(
            codes[0].squeeze(0).cpu().tolist(),
            codes[1].squeeze(0).cpu().tolist(),
            codes[2].squeeze(0).cpu().tolist(),
        )
        text_ids = tokenizer.encode(str(row.get("text", "")), add_special_tokens=False)
        seq = _build_training_sequence(text_ids, snac_ids)[:2048]
        dataset_records.append({"input_ids": seq, "attention_mask": [1] * len(seq), "labels": list(seq)})

    if not dataset_records:
        raise RuntimeError("No valid SNAC-encoded audio samples available for Orpheus training.")

    def _collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in batch)
        pad_id = int(tokenizer.pad_token_id or 0)
        input_ids, attn_masks, labels = [], [], []
        for item in batch:
            pad_n = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_id] * pad_n)
            attn_masks.append(item["attention_mask"] + [0] * pad_n)
            labels.append(item["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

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

    train_ds = Dataset.from_list(dataset_records)
    targs = TrainingArguments(
        output_dir=str(ckpt_root),
        max_steps=int(cfg.get("total_steps", 250)),
        per_device_train_batch_size=int(cfg.get("batch_size", 1)),
        gradient_accumulation_steps=int(cfg.get("grad_accum", 4)),
        learning_rate=float(cfg.get("learning_rate", 2e-4)),
        logging_steps=1,
        save_steps=int(cfg.get("save_every", 50)),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        report_to=[],
        remove_unused_columns=False,
    )
    Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        data_collator=_collate,
        callbacks=[JsonlCallback()],
    ).train(resume_from_checkpoint=cfg.get("resume_from_checkpoint") or None)

    if cancel_flag.exists():
        emit_jsonl({"type": "status", "stage": "cancelled", "message": "Orpheus 3B training stopped via cancel.flag."})
        return 0

    final_dir = ckpt_root / f"ckpt-{cfg.get('total_steps', 250)}"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    (final_dir / "adapter_meta.json").write_text(
        json.dumps({"model_id": "orpheus_3b", "base_model": base_model}),
        encoding="utf-8",
    )
    emit_jsonl({"type": "checkpoint", "step": int(cfg.get("total_steps", 250)), "path": str(final_dir)})
    emit_jsonl({"type": "status", "stage": "done", "message": "Orpheus 3B LoRA training completed."})
    return 0


def _run_infer(req: dict[str, Any]) -> int:
    import soundfile as sf
    import torch
    from peft import PeftModel
    from snac import SNAC
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_model = resolve_base_model(req, DEFAULT_BASE)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if torch.cuda.is_available()
        else torch.float32
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    load_kwargs: dict[str, Any] = {"torch_dtype": dtype}
    if torch.cuda.is_available():
        load_kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)
    if req.get("checkpoint_dir"):
        model = PeftModel.from_pretrained(model, str(req["checkpoint_dir"]))
    if not torch.cuda.is_available():
        model = model.to(device)

    text_ids = tokenizer.encode(str(req["text"]), add_special_tokens=False)
    prompt_ids = [START_OF_HUMAN, *text_ids, END_OF_TEXT, END_OF_HUMAN, START_OF_AI, START_OF_SPEECH]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        generated = model.generate(
            input_ids=input_ids,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.6,
            eos_token_id=END_OF_SPEECH,
        )
    new_tokens = generated[0][len(prompt_ids):].tolist()
    audio_tokens = [int(t) for t in new_tokens if int(t) >= AUDIO_TOKENS_START]
    c0, c1, c2 = decode_snac_frames(audio_tokens)
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to(device)
    with torch.no_grad():
        codes = [
            torch.tensor(c0, device=device).unsqueeze(0),
            torch.tensor(c1, device=device).unsqueeze(0),
            torch.tensor(c2, device=device).unsqueeze(0),
        ]
        wav = snac_model.decode(codes).squeeze().cpu().numpy()
    out_wav = Path(req["out_wav_path"])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), wav, 24000)
    emit_jsonl({"type": "status", "stage": "done", "message": str(out_wav)})
    return 0


if __name__ == "__main__":
    sys.exit(run_runner_cli("orpheus_3b", "snac", _run_train, _run_infer))
