"""Standalone ZONOS3-Mini isolated runner (safe .npz speaker embeddings, zero pickle RCE)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _protocol import emit_jsonl, resolve_base_model, run_runner_cli  # noqa: E402

DEFAULT_BASE = "Zyphra/ZONOS3-Mini"


def _resolve_audio_path(job_dir: Path, dataset_id: str, raw_audio: str) -> Path:
    p = Path(raw_audio)
    if p.is_absolute():
        return p
    return job_dir.parent.parent / "datasets" / dataset_id / raw_audio


def _run_train(cfg: dict[str, Any]) -> int:
    import numpy as np
    import torch
    import torchaudio
    from zonos.model import Zonos

    job_dir = Path(cfg["job_dir"])
    manifest = job_dir / "prepared" / "train.jsonl"
    cancel_flag = job_dir / "cancel.flag"
    ckpt_dir = job_dir / "checkpoints" / "ckpt-speaker"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    base_model = str(cfg.get("base_model") or DEFAULT_BASE)

    if cfg.get("use_pure_torch_fallback"):
        emit_jsonl({"type": "log", "level": "info", "message": "Using pure-PyTorch transformer fallback mode."})
    emit_jsonl({"type": "status", "stage": "loading", "message": f"Loading {base_model}..."})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Zonos.from_pretrained(base_model, device=device)

    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    embeddings: dict[str, list[Any]] = {}
    for idx, row in enumerate(rows, start=1):
        if cancel_flag.exists():
            emit_jsonl({"type": "status", "stage": "cancelled", "message": "Stopped via cancel.flag."})
            return 0
        audio_path = _resolve_audio_path(job_dir, str(cfg.get("dataset_id", "")), str(row.get("audio", "")))
        if not audio_path.is_file():
            emit_jsonl({"type": "log", "level": "warn", "message": f"Skipping missing audio clip: {audio_path}"})
            continue
        wav, sr = torchaudio.load(str(audio_path))
        emb = model.make_speaker_embedding(wav, sr)
        spk = str(row.get("speaker") or "speaker_1")
        embeddings.setdefault(spk, []).append(emb.detach().cpu().numpy().astype(np.float32))
        emit_jsonl(
            {
                "type": "metric",
                "step": idx,
                "total_steps": max(len(rows), 1),
                "epoch": 1.0,
                "loss": 0.0,
                "lr": 0.0,
                "vram_mb": int(torch.cuda.memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0,
                "eta_sec": 0,
            }
        )

    if not embeddings:
        raise RuntimeError("No valid audio clips were found to compute ZONOS3-Mini speaker embeddings.")

    mean_np = {spk: np.mean(np.stack(items, axis=0), axis=0).astype(np.float32) for spk, items in embeddings.items()}
    np.savez(str(ckpt_dir / "speaker_embeddings.npz"), **mean_np)
    (ckpt_dir / "adapter_meta.json").write_text(
        json.dumps({"model_id": "zonos3_mini", "base_model": base_model, "speakers": list(mean_np.keys())}),
        encoding="utf-8",
    )
    emit_jsonl({"type": "checkpoint", "step": len(rows), "path": str(ckpt_dir)})
    emit_jsonl({"type": "status", "stage": "done", "message": "ZONOS3-Mini speaker conditioning completed."})
    return 0


def _load_speaker_embedding(ckpt_dir: Path, speaker_id: str | None, device: str):
    import numpy as np
    import torch

    npz_file = ckpt_dir / "speaker_embeddings.npz"
    if npz_file.is_file():
        with np.load(str(npz_file), allow_pickle=False) as data:
            keys = list(data.files)
            if not keys:
                raise ValueError("Checkpoint speaker_embeddings.npz contains no speakers.")
            spk = speaker_id if speaker_id else keys[0]
            if spk not in data.files:
                raise ValueError(f"Unknown speaker_id '{spk}'. Available speakers: {', '.join(keys)}")
            return torch.from_numpy(np.array(data[spk], copy=True)).to(device)

    pt_file = ckpt_dir / "speaker_embeddings.pt"
    if pt_file.is_file():
        table = torch.load(str(pt_file), map_location=device, weights_only=True)
        if not isinstance(table, dict) or not table:
            raise ValueError("Checkpoint speaker_embeddings.pt contains no speakers.")
        spk = speaker_id if speaker_id else next(iter(table.keys()))
        if spk not in table:
            raise ValueError(f"Unknown speaker_id '{spk}'. Available speakers: {', '.join(table.keys())}")
        return table[spk].to(device)

    return None


def _run_infer(req: dict[str, Any]) -> int:
    import torch
    import torchaudio
    from zonos.conditioning import make_cond_dict
    from zonos.model import Zonos

    if req.get("use_pure_torch_fallback"):
        emit_jsonl({"type": "log", "level": "info", "message": "Using pure-PyTorch transformer fallback mode."})
    base_model = resolve_base_model(req, DEFAULT_BASE)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Zonos.from_pretrained(base_model, device=device)

    speaker_emb = None
    if req.get("checkpoint_dir"):
        speaker_emb = _load_speaker_embedding(Path(req["checkpoint_dir"]), req.get("speaker_id"), device)
    if speaker_emb is None and req.get("ref_audio_path"):
        wav, sr = torchaudio.load(str(req["ref_audio_path"]))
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
    cond_dict = make_cond_dict(
        text=req["text"],
        speaker=speaker_emb,
        language=req.get("language", "en"),
        emotion=emotion_vec,
        pitch_std=float(ec.get("pitch_std", 20.0)),
        speaking_rate=float(ec.get("speaking_rate", 15.0)),
    )
    codes = model.generate(model.prepare_conditioning(cond_dict))
    wavs = model.autoencoder.decode(codes).cpu()
    out_wav = Path(req["out_wav_path"])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(out_wav), wavs[0], model.autoencoder.sampling_rate)
    emit_jsonl({"type": "status", "stage": "done", "message": str(out_wav)})
    return 0


if __name__ == "__main__":
    sys.exit(run_runner_cli("zonos3_mini", "zonos", _run_train, _run_infer))
