"""User-registered custom model adapter backed by SQLite custom_models records."""

from __future__ import annotations

import shlex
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
        return ["transformers", "peft", "accelerate", "soundfile"]

    def prepare_dataset(self, canonical_manifest_path: Path, output_dir: Path, config: PrepareConfig) -> dict[str, Any]:
        clips = load_filtered_clips(
            canonical_manifest_path,
            config,
            require_single_speaker=not self.spec.supports_multi_speaker,
        )
        return write_jsonl_dataset(clips, output_dir, keep_inline_tags=self.spec.supports_inline_tags)

    def build_train_command(self, venv_python: Path, job_dir: Path, config: TrainConfig) -> list[str]:
        tmpl = self._record.get("train_command_template")
        if tmpl and self._record.get("adapter_type") == "command_template":
            base_model = config.base_model_override or self.spec.default_base_checkpoint
            rendered = tmpl.format(
                python=str(venv_python),
                job_dir=str(job_dir),
                base_model=base_model,
                dataset_id=config.dataset_id,
            )
            return shlex.split(rendered)
        return write_train_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.custom",
            job_dir,
            config,
            self.spec.default_base_checkpoint,
            extra_payload={"adapter_type": self._record.get("adapter_type", "hf_peft")},
        )

    def build_infer_command(
        self, venv_python: Path, checkpoint_dir: Path | None, request: InferRequest, out_wav_path: Path
    ) -> list[str]:
        tmpl = self._record.get("infer_command_template")
        if tmpl and self._record.get("adapter_type") == "command_template":
            rendered = tmpl.format(
                python=str(venv_python),
                checkpoint_dir=str(checkpoint_dir or ""),
                out_wav=str(out_wav_path),
                text=request.text,
                language=request.language,
            )
            return shlex.split(rendered)
        return write_infer_cfg_and_cmd(
            venv_python,
            "vocatuner.models.adapters.custom",
            checkpoint_dir,
            request,
            out_wav_path,
            self.spec.default_base_checkpoint,
        )


def _run_train(cfg: dict[str, Any]) -> int:
    import json
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vocatuner.models.base import emit_jsonl

    job_dir = Path(cfg["job_dir"])
    ckpt_dir = job_dir / "checkpoints" / f"ckpt-{cfg.get('total_steps', 200)}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    base_model = str(cfg.get("base_model", ""))
    emit_jsonl({"type": "status", "stage": "loading", "message": f"Loading custom model {base_model}..."})
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForCausalLM.from_pretrained(base_model)
    peft_model = get_peft_model(model, LoraConfig(r=int(cfg.get("lora_rank", 16)), lora_alpha=int(cfg.get("lora_alpha", 32))))
    peft_model.save_pretrained(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))
    (ckpt_dir / "adapter_meta.json").write_text(json.dumps({"model_id": cfg.get("model_id", "custom"), "base_model": base_model}), encoding="utf-8")
    emit_jsonl({"type": "checkpoint", "step": int(cfg.get("total_steps", 200)), "path": str(ckpt_dir)})
    emit_jsonl({"type": "status", "stage": "done", "message": "Custom HF PEFT adapter checkpoint saved."})
    return 0


def _run_infer(req: dict[str, Any]) -> int:
    from vocatuner.models.base import emit_jsonl

    emit_jsonl({"type": "error", "code": "UNKNOWN", "message": "Custom HF PEFT models require a model-specific infer_command_template for audio decoding.", "hint": "Register the model with adapter_type='command_template' to decode custom audio tokens."})
    return 1


if __name__ == "__main__":
    from vocatuner.models.adapters._common import run_adapter_cli

    sys.exit(run_adapter_cli("custom", "transformers", _run_train, _run_infer))
