"""Tests for canonical dataset schemas, guided prompt decks, and SQLite storage."""

import pytest
from pydantic import ValidationError

from vocatuner.datasets.prompts import get_prompt_decks
from vocatuner.datasets.schemas import CANONICAL_EMOTIONS, ClipRecord, DatasetCreate
from vocatuner.storage import StudioStore


def test_dataset_requires_consent():
    with pytest.raises(ValidationError):
        DatasetCreate(
            name="test",
            language_mode="bilingual",
            target_languages=["tr", "en"],
            speaker_mode="single",
            consent_confirmed=False,
        )


def test_clip_rejects_unknown_emotion():
    with pytest.raises(ValidationError):
        ClipRecord(
            id="c1",
            dataset_id="d1",
            audio_path="clips/c1.wav",
            duration_sec=2.0,
            sample_rate=24000,
            text="hi",
            language="en",
            emotion="sleepy",
            speaker="s1",
        )
    assert "neutral" in CANONICAL_EMOTIONS and "whisper" in CANONICAL_EMOTIONS


def test_store_crud_and_cascade(tmp_path):
    store = StudioStore(tmp_path / "studio.db")
    store.init_schema()
    ds = store.create_dataset(
        DatasetCreate(
            name="my-tr",
            language_mode="bilingual",
            target_languages=["tr", "en"],
            speaker_mode="multi",
            consent_confirmed=True,
        )
    )
    store.upsert_clip(
        ClipRecord(
            id="clip_0001",
            dataset_id=ds.id,
            audio_path="clips/clip_0001.wav",
            duration_sec=3.2,
            sample_rate=24000,
            text="Merhaba",
            language="tr",
            emotion="happy",
            speaker="spk_a",
        )
    )
    updated = store.update_clip(ds.id, "clip_0001", {"speaker": "spk_b", "emotion": "excited"})
    assert updated.speaker == "spk_b"
    assert updated.emotion == "excited"
    store.delete_dataset(ds.id)
    assert store.list_clips(ds.id) == []


def test_store_jobs_checkpoints_samples_and_custom_models(tmp_path):
    store = StudioStore(tmp_path / "studio.db")
    store.init_schema()
    job = store.create_job(job_type="train", lane="gpu_lane", model_id="dry_run", dataset_id="d1", payload={"k": 1})
    assert job.status == "queued"
    job = store.update_job(job.id, status="running", progress=0.5)
    assert job.status == "running" and job.progress == 0.5
    ckpt = store.create_checkpoint(
        job_id=job.id,
        model_id="dry_run",
        name="ckpt-1",
        path=str(tmp_path / "ck1"),
        step=10,
        languages=["tr", "en"],
        license="Internal",
        speakers=["alice"],
    )
    assert store.get_checkpoint(ckpt.id).step == 10
    sample = store.create_sample(
        model_id="dry_run",
        checkpoint_id=ckpt.id,
        text="Test",
        language="tr",
        speaker_id="alice",
        audio_path=str(tmp_path / "s.wav"),
        latency_ms=42,
    )
    assert store.get_sample(sample.id).latency_ms == 42
    cm = store.create_custom_model(
        {
            "id": "my_tr",
            "display_name": "My TR",
            "base_repo": "org/tr",
            "adapter_type": "hf_peft",
            "license": "Apache-2.0",
            "commercial_ok": True,
            "languages": ["tr"],
        }
    )
    assert cm["id"] == "my_tr"
    assert len(store.list_custom_models()) == 1
    assert store.delete_custom_model("my_tr") is True


def test_prompt_decks_cover_tr_en_bilingual():
    decks = get_prompt_decks()
    for key in ("tr", "en", "bilingual"):
        assert len(decks[key]) >= 20
        assert all({"id", "text", "language", "emotion"} <= set(item.keys()) for item in decks[key])
