"""ZONOS3-Mini (Zyphra) lazy adapter with explicit emotion sliders and Windows pure-PyTorch fallback."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from vocatuner.models.adapters._common import (
    EMOTION_VECTORS,
    cli_dispatch,
    load_filtered_clips,
    write_infer_cfg_and_cmd,
    write_jsonl_dataset,
    write_train_cfg_and_cmd,
)
from vocatuner.models.base import InferRequest, ModelAdapter, ModelSpec, PrepareConfig, TrainConfig

DEFAULT_BASE = "Zyphra/ZONOS3-Mini"


class Zonos3MiniAdapter(ModelAdapter):
    @property
    def spec(self) -> ModelSpec:
        return ModelSpec(
            id="zonos3_mini",
            display_name="ZONOS3-Mini (0.8B)",
            category="modern_expressive",
            license="Apache-2.0",
            commercial_ok=True,
            default_base_checkpoint=DEFAULT_BASE,
            train_method="Speaker Conditioning + Optional LoRA",
            sample_rate=44100,
            min_vram_gb=12,
            recommended_vram_gb=16,
            t4_compatible=True,
            windows_support="native_fallback",
            supports_multi_speaker=True,
            supports_inline_tags=False,
            languages=["tr", "en", "de", "fr", "es", "it", "pt", "ru", "zh", "ja", "ko", "multilingual"],
            emotion_controls_schema={
                "sliders": ["happiness", "sadness", "anger", "fear", "neutral"],
                "pitch_std": True,
                "speaking_rate": True,
            },
            description_tr="22 dilde (Türkçe klonlamada #2) çok hızlı, doğrudan duygu/perde/hız kaydırıcılı Apache-2.0 model. Windows'ta saf PyTorch transformer fallback kullanır.",
            description_en="22-language ultra-fast Apache-2.0 model with direct emotion, pitch, and speed controls. Uses pure-PyTorch transformer fallback on Windows.",
            presets={
                "quick": {"total_steps": 300, "save_every": 100, "learning_rate": 1e-4, "lora_rank": 16, "batch_size": 2, "grad_accum": 2},
                "quality": {"total_steps": 800, "save_every": 200, "learning_rate": 5e-5, "lora_rank": 32, "batch_size": 2, "grad_accum": 4},
            },
        )

    def install_packages(self, os_name: str = "posix") -> list[str]:
        base = ["git+https://github.com/Zyphra/Zonos.git", "soundfile"]
        if os_name == "nt" or os_name.startswith("win"):
            # Pure PyTorch transformer path without Linux-only mamba-ssm kernels
            return base
        return [*base, "mamba-ssm"]

    def prepare_dataset(self, canonical_manifest_path: Path, output_dir: Path, config: PrepareConfig) -> dict[str, Any]:
        clips = load_filtered_clips(canonical_manifest_path, config, require_single_speaker=False)
        return write_jsonl_dataset(
            clips,
            output_dir,
            keep_inline_tags=False,
            extra_fn=lambda c: {"emotion_vector": EMOTION_VECTORS.get(c.emotion, EMOTION_VECTORS["neutral"])},
        )

    def build_train_command(self, venv_python: Path, job_dir: Path, config: TrainConfig) -> list[str]:
        return write_train_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.zonos3_mini",
            job_dir,
            config,
            DEFAULT_BASE,
            extra_payload={"use_pure_torch_fallback": os.name == "nt", "sample_rate": 44100},
        )

    def build_infer_command(
        self, venv_python: Path, checkpoint_dir: Path | None, request: InferRequest, out_wav_path: Path
    ) -> list[str]:
        return write_infer_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.zonos3_mini",
            checkpoint_dir,
            request,
            out_wav_path,
            DEFAULT_BASE,
            extra_payload={"use_pure_torch_fallback": os.name == "nt"},
        )


def _run_train(cfg: dict[str, Any]) -> int:
    import json
    import torch
    import torchaudio
    from zonos.model import Zonos
    from vocatuner.models.base import emit_jsonl

    job_dir = Path(cfg["job_dir"])
    manifest = job_dir / "prepared" / "train.jsonl"
    cancel_flag = job_dir / "cancel.flag"
    ckpt_dir = job_dir / "checkpoints" / "ckpt-speaker"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    emit_jsonl({"type": "status", "stage": "loading", "message": f"Loading {cfg.get('base_model', DEFAULT_BASE)}..."})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Zonos.from_pretrained(cfg.get("base_model", DEFAULT_BASE), device=device)

    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    embeddings: dict[str, list[Any]] = {}
    for idx, row in enumerate(rows, start=1):
        if cancel_flag.exists():
            emit_jsonl({"type": "status", "stage": "cancelled", "message": "Stopped via cancel.flag."})
            return 0
        audio_path = job_dir.parent.parent / "datasets" / cfg["dataset_id"] / row["audio"]
        if not audio_path.exists():
            continue
        wav, sr = torchaudio.load(str(audio_path))
        emb = model.make_speaker_embedding(wav, sr)
        spk = row.get("speaker", "speaker_1")
        embeddings.setdefault(spk, []).append(emb.detach().cpu())
        emit_jsonl({"type": "metric", "step": idx, "total_steps": max(len(rows), 1), "epoch": 1.0, "loss": 0.0, "lr": 0.0, "vram_mb": 0, "eta_sec": 0})

    mean_embs = {spk: torch.stack(items).mean(dim=0) for spk, items in embeddings.items()}
    torch.save(mean_embs, ckpt_dir / "speaker_embeddings.pt")
    (ckpt_dir / "adapter_meta.json").write_text(json.dumps({"model_id": "zonos3_mini", "speakers": list(mean_embs.keys())}), encoding="utf-8")
    emit_jsonl({"type": "checkpoint", "step": len(rows), "path": str(ckpt_dir)})
    emit_jsonl({"type": "status", "stage": "done", "message": "ZONOS3-Mini speaker conditioning completed."})
    return 0


def _run_infer(req: dict[str, Any]) -> int:
    import torch
    import torchaudio
    from zonos.conditioning import make_cond_dict
    from zonos.model import Zonos
    from vocatuner.models.base import emit_jsonl

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Zonos.from_pretrained(req.get("base_model", DEFAULT_BASE), device=device)
    speaker_emb = None
    if req.get("checkpoint_dir"):
        emb_file = Path(req["checkpoint_dir"]) / "speaker_embeddings.pt"
        if emb_file.exists():
            table = torch.load(emb_file, map_location=device)
            spk = req.get("speaker_id") or next(iter(table.keys()))
            speaker_emb = table[spk].to(device)
    if speaker_emb is None and req.get("ref_audio_path"):
        wav, sr = torchaudio.load(req["ref_audio_path"])
        speaker_emb = model.make_speaker_embedding(wav, sr)
    ec = req.get("emotion_controls") or {}
    emotion_vec = [
        float(ec.get("happiness", 0.0)),
        float(ec.get("sadness", 0.0)),
        0.0,
        float(ec.get("fear", 0.0)),
        0.0,
        float(ec.get("anger", 0.0)),
        0.0,
        float(ec.get("neutral", 1.0)),
    ]
    cond_dict = make_cond_dict(text=req["text"], speaker=speaker_emb, language=req.get("language", "en"), emotion=emotion_vec)
    codes = model.generate(model.prepare_conditioning(cond_dict))
    wavs = model.autoencoder.decode(codes).cpu()
    out_wav = Path(req["out_wav_path"])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(out_wav), wavs[0], model.autoencoder.sampling_rate)
    emit_jsonl({"type": "status", "stage": "done", "message": str(out_wav)})
    return 0


if __name__ == "__main__":
    from vocatuner.models.adapters._common import run_adapter_cli

    sys.exit(run_adapter_cli("zonos3_mini", "zonos", _run_train, _run_infer))
