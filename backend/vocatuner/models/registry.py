"""Unified model adapter registry combining built-in adapters and user-registered custom models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vocatuner.hardware import VramTier
from vocatuner.models.adapters.custom import CustomModelAdapter
from vocatuner.models.adapters.dry_run import DryRunAdapter
from vocatuner.models.adapters.f5_tts import F5TTSAdapter
from vocatuner.models.adapters.orpheus_3b import Orpheus3BAdapter
from vocatuner.models.adapters.piper_vits import PiperVITSAdapter
from vocatuner.models.adapters.qwen3_tts import Qwen3TTSAdapter
from vocatuner.models.adapters.voxcpm2 import VoxCPM2Adapter
from vocatuner.models.adapters.zonos3_mini import Zonos3MiniAdapter
from vocatuner.models.base import ModelAdapter
from vocatuner.models.env_manager import is_env_ready
from vocatuner.storage import StudioStore

_TIER_MAX_VRAM_GB: dict[VramTier, int] = {
    "cpu_only": 0,
    "t4_16gb": 16,
    "gpu_24gb": 24,
    "gpu_40gb_plus": 80,
}


class ModelRegistry:
    """Resolve built-in and SQLite-stored custom TTS model adapters."""

    def __init__(self, store: StudioStore | None = None) -> None:
        self.store = store
        self._builtins: dict[str, ModelAdapter] = {
            "voxcpm2": VoxCPM2Adapter(),
            "zonos3_mini": Zonos3MiniAdapter(),
            "orpheus_3b": Orpheus3BAdapter(),
            "qwen3_tts": Qwen3TTSAdapter(),
            "f5_tts": F5TTSAdapter(),
            "xtts_v2": XTTSv2Adapter_loader(),
            "piper_vits": PiperVITSAdapter(),
            "dry_run": DryRunAdapter(),
        }

    def builtin_ids(self) -> list[str]:
        return list(self._builtins.keys())

    def get_adapter(self, model_id: str) -> ModelAdapter:
        if model_id in self._builtins:
            return self._builtins[model_id]
        if self.store is not None:
            for rec in self.store.list_custom_models():
                if rec["id"] == model_id:
                    return CustomModelAdapter(rec)
        raise KeyError(f"Unknown model adapter: {model_id}")

    def list_models(
        self,
        os_name: str = "linux",
        vram_tier: VramTier = "cpu_only",
        envs_dir: Path | None = None,
    ) -> list[dict[str, Any]]:
        available_gb = _TIER_MAX_VRAM_GB.get(vram_tier, 0)
        adapters: list[tuple[ModelAdapter, bool]] = [(a, False) for a in self._builtins.values()]
        if self.store is not None:
            for rec in self.store.list_custom_models():
                adapters.append((CustomModelAdapter(rec), True))

        items: list[dict[str, Any]] = []
        for adapter, is_custom in adapters:
            spec = adapter.spec
            installed = is_env_ready(envs_dir, spec.id) if envs_dir is not None else (spec.id == "dry_run")
            if spec.min_vram_gb == 0:
                compat = "recommended"
            elif available_gb >= spec.recommended_vram_gb:
                compat = "recommended"
            elif available_gb >= spec.min_vram_gb or (vram_tier == "t4_16gb" and spec.t4_compatible):
                compat = "compatible"
            else:
                compat = "insufficient_vram"
            items.append(
                {
                    **spec.model_dump(),
                    "is_custom": is_custom,
                    "installed": installed,
                    "hardware_status": compat,
                    "active_os": os_name,
                }
            )
        return items


def XTTSv2Adapter_loader() -> ModelAdapter:
    from vocatuner.models.adapters.xtts_v2 import XTTSv2Adapter

    return XTTSv2Adapter()
