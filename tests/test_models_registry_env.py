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
    import json

    cmd = adapter.build_train_command(
        tmp_path / "py",
        tmp_path / "job",
        TrainConfig(
            dataset_id="d1",
            model_id="custom_turkish_tts",
            job_dir=tmp_path / "job",
            base_model_override="other/repo",
        ),
    )
    assert cmd[2] == "train"
    train_cfg = json.loads((tmp_path / "job" / "train_config.json").read_text(encoding="utf-8"))
    assert train_cfg["base_model"] == "other/repo"


def test_clean_isolated_venv_runner_emits_dependency_missing(tmp_path):
    import json
    import subprocess
    import venv

    from vocatuner.models.registry import ModelRegistry

    venv_dir = tmp_path / "clean_venv"
    venv.create(venv_dir, with_pip=False)
    from vocatuner.models.env_manager import resolve_venv_python

    venv_py = resolve_venv_python(venv_dir)
    job_dir = tmp_path / "orph_job"
    job_dir.mkdir()
    adapter = ModelRegistry().get_adapter("orpheus_3b")
    cmd = adapter.build_train_command(
        venv_py,
        job_dir,
        TrainConfig(dataset_id="d1", model_id="orpheus_3b", job_dir=job_dir),
    )
    # Must execute standalone script path, NOT host PYTHONPATH or -m vocatuner...
    assert "-m" not in cmd
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": ""},
    )
    assert proc.returncode == 1
    assert "ModuleNotFoundError" not in (proc.stdout + proc.stderr)
    events = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    assert any(e.get("type") == "error" and e.get("code") == "DEPENDENCY_MISSING" for e in events)


def test_infer_strips_inline_tags_for_incompatible_models(tmp_path):
    import json

    from vocatuner.models.base import InferRequest
    from vocatuner.models.registry import ModelRegistry

    reg = ModelRegistry()
    req = InferRequest(model_id="xtts_v2", text="Merhaba <laugh> nasılsın? <sigh>", language="tr")

    # Orpheus preserves tags
    out_orph = tmp_path / "orph.wav"
    reg.get_adapter("orpheus_3b").build_infer_command(tmp_path / "py", None, req.model_copy(update={"model_id": "orpheus_3b"}), out_orph)
    assert "<laugh>" in json.loads(out_orph.with_suffix(".req.json").read_text(encoding="utf-8"))["text"]

    # All 6 incompatible adapters strip tags at inference time
    for mid in ("voxcpm2", "zonos3_mini", "qwen3_tts", "f5_tts", "xtts_v2", "piper_vits"):
        out_wav = tmp_path / f"{mid}.wav"
        reg.get_adapter(mid).build_infer_command(tmp_path / "py", None, req.model_copy(update={"model_id": mid}), out_wav)
        infer_txt = json.loads(out_wav.with_suffix(".req.json").read_text(encoding="utf-8"))["text"]
        assert "<laugh>" not in infer_txt and "<sigh>" not in infer_txt, f"tag leaked at infer in {mid}"


def test_zero_clips_raises_value_error(tmp_path):
    mp = tmp_path / "manifest.jsonl"
    write_manifest(
        [
            ClipRecord(
                id="c1",
                dataset_id="d1",
                audio_path="clips/c1.wav",
                duration_sec=3.0,
                sample_rate=22050,
                text="bir",
                language="tr",
                emotion="neutral",
                speaker="alice",
            ),
        ],
        mp,
    )
    adapter = ModelRegistry().get_adapter("xtts_v2")
    with pytest.raises(ValueError, match="alice|No enabled clips"):
        adapter.prepare_dataset(mp, tmp_path / "out", PrepareConfig(dataset_id="d1", selected_speaker="nonexistent"))


def test_orpheus_snac_7slot_offset_roundtrip():
    import importlib.util
    from pathlib import Path

    runner_path = Path(__file__).resolve().parents[1] / "backend" / "vocatuner" / "runners" / "orpheus_3b.py"
    spec = importlib.util.spec_from_file_location("orpheus_runner", runner_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    c0 = [10, 42]
    c1 = [100, 200, 300, 400]
    c2 = [1, 2, 3, 4, 5, 6, 7, 8]
    encoded = mod.encode_snac_frames(c0, c1, c2)
    assert len(encoded) == 14
    d0, d1, d2 = mod.decode_snac_frames(encoded)
    assert (d0, d1, d2) == (c0, c1, c2)


def test_zonos3_runner_avoids_unsafe_pickle_load():
    from pathlib import Path

    runner_path = Path(__file__).resolve().parents[1] / "backend" / "vocatuner" / "runners" / "zonos3_mini.py"
    src = runner_path.read_text(encoding="utf-8")
    assert "allow_pickle=False" in src
    if "torch.load(" in src:
        assert "weights_only=True" in src


def test_custom_command_template_safe_quoting_and_windows_paths(tmp_path):
    from pathlib import Path

    from vocatuner.models.adapters.custom import CustomModelAdapter
    from vocatuner.models.base import InferRequest

    adapter = CustomModelAdapter(
        {
            "id": "custom_cli",
            "display_name": "Custom CLI",
            "base_repo": "org/repo",
            "adapter_type": "command_template",
            "infer_command_template": '{python} infer.py --text {text} --out {out_wav} --lang {language}',
        }
    )
    evil_text = "İstanbul'da --evil flag"
    win_out = Path("C:\\Users\\Ali Emre\\data\\out.wav")
    cmd = adapter.build_infer_command(
        Path("C:\\Users\\Ali Emre\\.venv\\Scripts\\python.exe"),
        None,
        InferRequest(model_id="custom_cli", text=evil_text, language="tr"),
        win_out,
    )
    # Must stay a single argv element for --text so quotes/flags cannot inject or crash shlex.split
    idx = cmd.index("--text")
    assert cmd[idx + 1] == evil_text
    out_idx = cmd.index("--out")
    assert str(win_out) == cmd[out_idx + 1]
    assert "C:\\Users\\Ali Emre" in cmd[0]

