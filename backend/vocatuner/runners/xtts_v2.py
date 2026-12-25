"""Standalone Coqui XTTS-v2 isolated runner with GPTTrainerConfig and fine-tuned checkpoint loading."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _protocol import emit_jsonl, resolve_base_model, run_runner_cli  # noqa: E402

DEFAULT_BASE = "tts_models/multilingual/multi-dataset/xtts_v2"


def _run_train(cfg: dict[str, Any]) -> int:
    from trainer import Trainer, TrainerArgs
    from TTS.config.shared_configs import BaseDatasetConfig
    from TTS.tts.configs.xtts_config import XttsArgs
    from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTTrainer, GPTTrainerConfig, XttsAudioConfig
    from TTS.utils.manage import ModelManager

    job_dir = Path(cfg["job_dir"])
    prepared_dir = job_dir / "prepared"
    if not (prepared_dir / "metadata.csv").is_file():
        raise RuntimeError("XTTS-v2 requires prepared/metadata.csv.")

    ckpt_dir = job_dir / "checkpoints" / f"ckpt-{cfg.get('total_steps', 300)}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    base_model = str(cfg.get("base_model") or DEFAULT_BASE)

    emit_jsonl({"type": "status", "stage": "loading", "message": f"Resolving XTTS-v2 base artifacts ({base_model})..."})
    manager = ModelManager()
    model_path, _, _ = manager.download_model(base_model)
    base_dir = Path(model_path)

    ds_cfg = BaseDatasetConfig(
        formatter="coqui",
        dataset_name=str(cfg.get("dataset_id", "vocatuner")),
        path=str(prepared_dir),
        meta_file_train="metadata.csv",
    )
    model_args = XttsArgs(
        max_conditioning_length=132300,
        min_conditioning_length=66150,
        max_wav_length=255995,
        max_text_length=200,
        mel_norm_file=str(base_dir / "mel_stats.pth"),
        dvae_checkpoint=str(base_dir / "dvae.pth"),
        xtts_checkpoint=str(cfg.get("resume_from_checkpoint") or (base_dir / "model.pth")),
        tokenizer_file=str(base_dir / "vocab.json"),
        gpt_num_audio_tokens=1026,
        gpt_start_audio_token=1024,
        gpt_stop_audio_token=1025,
    )
    audio_cfg = XttsAudioConfig(sample_rate=22050, dvae_sample_rate=22050, output_sample_rate=24000)
    trainer_cfg = GPTTrainerConfig(
        epochs=max(1, int(cfg.get("total_steps", 300)) // 50),
        output_path=str(ckpt_dir),
        model_args=model_args,
        audio=audio_cfg,
        batch_size=int(cfg.get("batch_size", 2)),
        num_loader_workers=0,
        eval_split_size=0.0,
        print_step=10,
        save_step=int(cfg.get("save_every", 100)),
        lr=float(cfg.get("learning_rate", 5e-6)),
    )
    model = GPTTrainer.init_from_config(trainer_cfg)
    from TTS.tts.datasets import load_tts_samples

    train_samples, eval_samples = load_tts_samples([ds_cfg], eval_split=False)
    emit_jsonl({"type": "status", "stage": "training", "message": f"Starting XTTS-v2 GPT SFT on {len(train_samples)} clips"})
    trainer = Trainer(
        TrainerArgs(restore_path=cfg.get("resume_from_checkpoint") or None),
        trainer_cfg,
        output_path=str(ckpt_dir),
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples or [],
    )
    trainer.fit()

    for asset in ("vocab.json", "speakers_xtts.pth"):
        src = base_dir / asset
        if src.is_file() and not (ckpt_dir / asset).exists():
            shutil.copy2(src, ckpt_dir / asset)

    (ckpt_dir / "adapter_meta.json").write_text(
        json.dumps({"model_id": "xtts_v2", "base_model": base_model}),
        encoding="utf-8",
    )
    emit_jsonl({"type": "checkpoint", "step": int(cfg.get("total_steps", 300)), "path": str(ckpt_dir)})
    emit_jsonl({"type": "status", "stage": "done", "message": "XTTS-v2 fine-tuning completed."})
    return 0


def _run_infer(req: dict[str, Any]) -> int:
    import soundfile as sf
    import torch
    from TTS.api import TTS
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts

    ref_audio = req.get("ref_audio_path")
    if not ref_audio or not Path(str(ref_audio)).is_file():
        raise ValueError("XTTS-v2 requires a valid reference audio clip (ref_audio_path / ref_clip_id).")

    ec = req.get("emotion_controls") or {}
    temperature = float(ec.get("temperature", 0.75))
    speed = float(ec.get("speed", 1.0))
    out_wav = Path(req["out_wav_path"])
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    if req.get("checkpoint_dir"):
        ckpt_dir = Path(str(req["checkpoint_dir"]))
        cfg_file = ckpt_dir / "config.json"
        if not cfg_file.is_file():
            raise FileNotFoundError(f"Fine-tuned XTTS-v2 config.json not found in {ckpt_dir}")
        config = XttsConfig()
        config.load_json(str(cfg_file))
        model = Xtts.init_from_config(config)
        model.load_checkpoint(config, checkpoint_dir=str(ckpt_dir), eval=True)
        if torch.cuda.is_available():
            model.cuda()
        gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(audio_path=[str(ref_audio)])
        out = model.inference(
            text=req["text"],
            language=req.get("language", "tr"),
            gpt_cond_latent=gpt_cond_latent,
            speaker_embedding=speaker_embedding,
            temperature=temperature,
            speed=speed,
        )
        sf.write(str(out_wav), out["wav"], 24000)
    else:
        base_model = resolve_base_model(req, DEFAULT_BASE)
        tts = TTS(model_name=base_model)
        tts.tts_to_file(
            text=req["text"],
            speaker_wav=str(ref_audio),
            language=req.get("language", "tr"),
            file_path=str(out_wav),
            speed=speed,
        )

    emit_jsonl({"type": "status", "stage": "done", "message": str(out_wav)})
    return 0


if __name__ == "__main__":
    sys.exit(run_runner_cli("xtts_v2", "TTS", _run_train, _run_infer))
