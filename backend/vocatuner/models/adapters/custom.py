"""User-registered custom model adapter backed by SQLite custom_models records."""

from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any

from vocatuner.models.adapters._common import (
    load_filtered_clips,
    write_infer_cfg_and_cmd,
    write_jsonl_dataset,
    write_train_cfg_and_cmd,
)
from vocatuner.models.base import (
    InferRequest,
    ModelAdapter,
    ModelSpec,
    PrepareConfig,
    TrainConfig,
    strip_inline_tags,
)


def _split_and_substitute(template: str, mapping: dict[str, str]) -> list[str]:
    """Split CLI template first, then substitute placeholders per argument to prevent injection and quote crashes."""
    is_win = os.name == "nt"
    tokens = shlex.split(template, posix=not is_win)
    out: list[str] = []
    for tok in tokens:
        if is_win and len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ("'", '"'):
            tok = tok[1:-1]
        for key, val in mapping.items():
            tok = tok.replace("{" + key + "}", val)
        out.append(tok)
    return out


class CustomModelAdapter(ModelAdapter):
    """Generic adapter for user-supplied Hugging Face/PEFT checkpoints or CLI command templates."""

    def __init__(self, record: dict[str, Any]) -> None:
        self._record = dict(record)

    @property
    def spec(self) -> ModelSpec:
        r = self._record
        min_vram = int(r.get("min_vram_gb", 12))
        return ModelSpec(
            id=str(r["id"]),
            display_name=str(r["display_name"]),
            category=r.get("category", "custom"),
            license=str(r.get("license", "Custom")),
            commercial_ok=bool(r.get("commercial_ok", False)),
            default_base_checkpoint=str(r["base_repo"]),
            train_method="Custom HF PEFT LoRA" if r.get("adapter_type", "hf_peft") == "hf_peft" else "Custom CLI Template",
            sample_rate=int(r.get("sample_rate", 24000)),
            min_vram_gb=min_vram,
            recommended_vram_gb=int(r.get("recommended_vram_gb", max(min_vram, 16))),
            t4_compatible=min_vram <= 16,
            windows_support=r.get("windows_support", "native"),
            supports_multi_speaker=bool(r.get("supports_multi_speaker", True)),
            supports_inline_tags=bool(r.get("supports_inline_tags", False)),
            languages=list(r.get("languages", ["tr", "en"])),
            description_tr=f"Kullanıcı tarafından eklenen özel model ({r['base_repo']}).",
            description_en=f"User-registered custom model ({r['base_repo']}).",
            presets={
                "quick": {"total_steps": 200, "save_every": 50, "learning_rate": 1e-4, "lora_rank": 16},
            },
        )

    def install_packages(self, os_name: str = "posix") -> list[str]:
        _ = os_name
        custom_pkgs = self._record.get("install_packages") or []
        if custom_pkgs:
            return list(custom_pkgs)
        return ["torch", "transformers", "peft", "accelerate", "datasets", "soundfile"]

    def prepare_dataset(self, canonical_manifest_path: Path, output_dir: Path, config: PrepareConfig) -> dict[str, Any]:
        clips = load_filtered_clips(
            canonical_manifest_path,
            config,
            require_single_speaker=not self.spec.supports_multi_speaker,
        )
        return write_jsonl_dataset(
            clips,
            output_dir,
            keep_inline_tags=self.spec.supports_inline_tags,
            dataset_dir=canonical_manifest_path.parent,
        )

    def build_train_command(self, venv_python: Path, job_dir: Path, config: TrainConfig) -> list[str]:
        tmpl = self._record.get("train_command_template")
        if tmpl and self._record.get("adapter_type") == "command_template":
            base_model = config.base_model_override or self.spec.default_base_checkpoint
            return _split_and_substitute(
                tmpl,
                {
                    "python": str(venv_python),
                    "job_dir": str(job_dir),
                    "base_model": base_model,
                    "dataset_id": config.dataset_id,
                },
            )
        return write_train_cfg_and_cmd(
            venv_python,
            "custom",
            job_dir,
            config,
            self.spec.default_base_checkpoint,
            extra_payload={"adapter_type": self._record.get("adapter_type", "hf_peft")},
        )

    def build_infer_command(
        self, venv_python: Path, checkpoint_dir: Path | None, request: InferRequest, out_wav_path: Path
    ) -> list[str]:
        tmpl = self._record.get("infer_command_template")
        safe_text = request.text if self.spec.supports_inline_tags else strip_inline_tags(request.text)
        if tmpl and self._record.get("adapter_type") == "command_template":
            return _split_and_substitute(
                tmpl,
                {
                    "python": str(venv_python),
                    "checkpoint_dir": str(checkpoint_dir or ""),
                    "out_wav": str(out_wav_path),
                    "text": safe_text,
                    "language": request.language,
                },
            )
        return write_infer_cfg_and_cmd(
            venv_python,
            "custom",
            checkpoint_dir,
            request,
            out_wav_path,
            self.spec.default_base_checkpoint,
            keep_inline_tags=self.spec.supports_inline_tags,
        )
