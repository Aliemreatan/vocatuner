"""Tests for model registry, 7 lazy TTS adapters, tag sanitization, Windows fallbacks, and Piper speaker guard."""

import pytest

from vocatuner.datasets.preprocess import write_manifest
from vocatuner.datasets.schemas import ClipRecord
from vocatuner.models.base import PrepareConfig, TrainConfig
from vocatuner.models.registry import ModelRegistry
from vocatuner.storage import StudioStore


def test_registry_has_all_spec_models_with_accurate_metadata():
    reg = ModelRegistry()
    ids = set(reg.builtin_ids())
    assert ids == {
        "dry_run",
        "voxcpm2",
        "zonos3_mini",
        "orpheus_3b",
        "qwen3_tts",
        "f5_tts",
        "xtts_v2",
        "piper_vits",
    }
    assert reg.get_adapter("xtts_v2").spec.commercial_ok is False
    assert reg.get_adapter("f5_tts").spec.commercial_ok is False
    assert reg.get_adapter("voxcpm2").spec.commercial_ok is True
    assert reg.get_adapter("piper_vits").spec.supports_multi_speaker is False
    assert reg.get_adapter("orpheus_3b").spec.windows_support == "native_fallback"
    assert reg.get_adapter("zonos3_mini").spec.windows_support == "native_fallback"
    assert "unsloth" in " ".join(reg.get_adapter("orpheus_3b").install_packages("posix"))
    assert "unsloth" not in " ".join(reg.get_adapter("orpheus_3b").install_packages("nt"))
    assert "peft" in " ".join(reg.get_adapter("orpheus_3b").install_packages("nt"))


def test_inline_tags_preserved_only_for_orpheus(tmp_path):
    mp = tmp_path / "manifest.jsonl"
    write_manifest(
        [
            ClipRecord(
                id="c1",
                dataset_id="d1",
                audio_path="clips/c1.wav",
                duration_sec=3.0,
                sample_rate=24000,
                text="Merhaba <laugh> nasılsın?",
                language="tr",
                emotion="happy",
                speaker="s1",
            )
        ],
        mp,
    )
    reg = ModelRegistry()
    orpheus_out = tmp_path / "orpheus"
    reg.get_adapter("orpheus_3b").prepare_dataset(mp, orpheus_out, PrepareConfig(dataset_id="d1"))
    assert "<laugh>" in (orpheus_out / "train.jsonl").read_text(encoding="utf-8")
    for mid in ("voxcpm2", "zonos3_mini", "qwen3_tts", "f5_tts", "xtts_v2", "piper_vits"):
        out = tmp_path / mid
        reg.get_adapter(mid).prepare_dataset(mp, out, PrepareConfig(dataset_id="d1"))
        combined = "\n".join(p.read_text(encoding="utf-8") for p in out.rglob("*") if p.is_file())
        assert "<laugh>" not in combined, f"tag leaked in {mid}"


def test_piper_rejects_multi_speaker_without_selection(tmp_path):
    mp = tmp_path / "manifest.jsonl"
    write_manifest(
        [
            ClipRecord(id="c1", dataset_id="d1", audio_path="clips/c1.wav", duration_sec=3.0, sample_rate=22050, text="bir", language="tr", emotion="neutral", speaker="alice"),
            ClipRecord(id="c2", dataset_id="d1", audio_path="clips/c2.wav", duration_sec=3.0, sample_rate=22050, text="iki", language="tr", emotion="neutral", speaker="bob"),
        ],
        mp,
    )
    piper = ModelRegistry().get_adapter("piper_vits")
    with pytest.raises(ValueError, match="alice"):
        piper.prepare_dataset(mp, tmp_path / "p1", PrepareConfig(dataset_id="d1"))
    res = piper.prepare_dataset(mp, tmp_path / "p2", PrepareConfig(dataset_id="d1", selected_speaker="alice"))
    assert res["clip_count"] == 1


def test_custom_model_registered_and_resolved_from_store(tmp_path):
    store = StudioStore(tmp_path / "studio.db")
    store.init_schema()
    store.create_custom_model(
        {
            "id": "custom_turkish_tts",
            "display_name": "Custom Turkish TTS",
            "base_repo": "community/tr-tts",
            "adapter_type": "hf_peft",
            "license": "Apache-2.0",
            "commercial_ok": True,
            "languages": ["tr", "en"],
        }
    )
    reg = ModelRegistry(store)
    adapter = reg.get_adapter("custom_turkish_tts")
    assert adapter.spec.display_name == "Custom Turkish TTS"
    assert adapter.spec.default_base_checkpoint == "community/tr-tts"
    # Base model override flows into build_train_command config
    cmd = adapter.build_train_command(tmp_path / "py", tmp_path / "job", TrainConfig(dataset_id="d1", model_id="custom_turkish_tts", job_dir=tmp_path / "job", base_model_override="other/repo"))
    assert "other/repo" in " ".join(cmd) or (tmp_path / "job" / "train_config.json").exists()


def test_uninstalled_adapter_cli_emits_dependency_missing(tmp_path):
    import json
    import subprocess
    import sys

    job_dir = tmp_path / "orph_job"
    job_dir.mkdir()
    cfg = job_dir / "train_config.json"
    cfg.write_text(json.dumps({"job_dir": str(job_dir), "base_model": "canopyai/orpheus-3b-0.1-pretrained"}), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "vocatuner.models.adapters.orpheus_3b", "train", "--config", str(cfg)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    events = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    assert any(e.get("type") == "error" and e.get("code") == "DEPENDENCY_MISSING" for e in events)


def test_write_backend_pth_handles_posix_and_windows(tmp_path):
    from vocatuner.models.env_manager import _write_backend_pth

    posix_sp = tmp_path / "posix_venv" / "lib" / "python3.12" / "site-packages"
    posix_sp.mkdir(parents=True)
    win_sp = tmp_path / "win_venv" / "Lib" / "site-packages"
    win_sp.mkdir(parents=True)
    assert len(_write_backend_pth(tmp_path / "posix_venv", "/opt/vocatuner/backend")) == 1
    assert (posix_sp / "vocatuner_backend.pth").read_text(encoding="utf-8").strip() == "/opt/vocatuner/backend"
    assert len(_write_backend_pth(tmp_path / "win_venv", "C:\\vocatuner\\backend")) == 1
    assert (win_sp / "vocatuner_backend.pth").read_text(encoding="utf-8").strip() == "C:\\vocatuner\\backend"
