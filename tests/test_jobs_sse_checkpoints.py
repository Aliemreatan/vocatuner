"""Tests for two-lane job scheduling, GPU conflict 409, cancellation, SSE replay, and checkpoint bundles."""

import asyncio
import io
import zipfile

import pytest

from vocatuner.jobs.manager import GPUConflictError, JobManager
from vocatuner.models.base import InferRequest
from vocatuner.models.registry import ModelRegistry
from vocatuner.storage import StudioStore


@pytest.mark.asyncio
async def test_gpu_conflict_and_dry_run_allowed(tmp_path):
    store = StudioStore(tmp_path / "studio.db")
    store.init_schema()
    jm = JobManager(store, ModelRegistry(store), tmp_path, tmp_path / "envs")
    started = asyncio.Event()
    release = asyncio.Event()

    async def fake_train(ctx):
        started.set()
        await release.wait()

    job = await jm.submit_gpu_job("train", {"model_id": "xtts_v2"}, runner_coro_factory=fake_train)
    await started.wait()
    with pytest.raises(GPUConflictError):
        await jm.run_sync_synthesize(
            "xtts_v2",
            None,
            InferRequest(model_id="xtts_v2", text="hi", language="tr"),
            uses_gpu=True,
        )
    # CPU dry_run must remain unblocked while GPU train is active
    sample = await jm.run_sync_synthesize(
        "dry_run",
        None,
        InferRequest(model_id="dry_run", text="hi", language="tr"),
        uses_gpu=False,
    )
    assert sample.audio_path.endswith(".wav")
    release.set()
    await jm.wait_for_job(job.id)
    assert store.get_job(job.id).status == "completed"


@pytest.mark.asyncio
async def test_cancel_writes_flag_and_stops_job(tmp_path):
    store = StudioStore(tmp_path / "studio.db")
    store.init_schema()
    jm = JobManager(store, ModelRegistry(store), tmp_path, tmp_path / "envs")
    seen_flag = asyncio.Event()

    async def slow_job(ctx):
        while not (ctx.job_dir / "cancel.flag").exists():
            await asyncio.sleep(0.03)
        seen_flag.set()

    job = await jm.submit_gpu_job("train", {"model_id": "dry_run"}, runner_coro_factory=slow_job)
    await asyncio.sleep(0.05)
    await jm.cancel_job(job.id)
    await asyncio.wait_for(seen_flag.wait(), timeout=2.0)
    await jm.wait_for_job(job.id)
    assert store.get_job(job.id).status == "cancelled"


@pytest.mark.asyncio
async def test_io_lane_dedupes_duplicate_model_install(tmp_path):
    store = StudioStore(tmp_path / "studio.db")
    store.init_schema()
    jm = JobManager(store, ModelRegistry(store), tmp_path, tmp_path / "envs")
    release = asyncio.Event()

    async def fake_install(ctx):
        await release.wait()

    await jm.submit_io_job("model_install", {"model_id": "voxcpm2"}, runner_coro_factory=fake_install)
    await asyncio.sleep(0.02)
    with pytest.raises(ValueError, match="already installing"):
        await jm.submit_io_job("model_install", {"model_id": "voxcpm2"}, runner_coro_factory=fake_install)
    release.set()
    await jm.shutdown()


@pytest.mark.asyncio
async def test_sse_replays_persisted_events(tmp_path):
    store = StudioStore(tmp_path / "studio.db")
    store.init_schema()
    jm = JobManager(store, ModelRegistry(store), tmp_path, tmp_path / "envs")

    async def emit_job(ctx):
        await ctx.emit({"type": "status", "stage": "training", "message": "step 1"})
        await ctx.emit({"type": "metric", "step": 1, "total_steps": 1, "epoch": 1.0, "loss": 1.2, "lr": 1e-4, "vram_mb": 0, "eta_sec": 0})

    job = await jm.submit_gpu_job("train", {"model_id": "dry_run"}, runner_coro_factory=emit_job)
    await jm.wait_for_job(job.id)
    events = [ev async for ev in jm.stream_events(job.id)]
    assert any(ev.get("type") == "metric" and ev.get("step") == 1 for ev in events)


def test_checkpoint_export_import_and_hf_push_private_default(tmp_path):
    store = StudioStore(tmp_path / "studio.db")
    store.init_schema()
    ckdir = tmp_path / "ck1"
    ckdir.mkdir()
    (ckdir / "adapter_model.safetensors").write_bytes(b"weights")
    (ckdir / "optimizer.pt").write_bytes(b"huge-opt")
    ckpt = store.create_checkpoint(
        job_id="j1",
        model_id="voxcpm2",
        name="v1",
        path=str(ckdir),
        step=100,
        languages=["tr", "en"],
        license="Apache-2.0",
    )
    jm = JobManager(store, ModelRegistry(store), tmp_path, tmp_path / "envs")
    zpath = jm.export_checkpoint_zip(ckpt.id)
    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
        assert "adapter_model.safetensors" in names
        assert "MODEL_CARD.md" in names
        assert "optimizer.pt" not in names
        card = zf.read("MODEL_CARD.md").decode("utf-8")
        assert "Apache-2.0" in card

    # Import valid ZIP succeeds
    imported = jm.import_checkpoint_zip(zpath.read_bytes(), "voxcpm2", "imported-v1")
    assert imported.model_id == "voxcpm2" and imported.name == "imported-v1"

    # Import zip-slip rejected
    bad_buf = io.BytesIO()
    with zipfile.ZipFile(bad_buf, "w") as zf:
        zf.writestr("../bad.bin", b"x")
    with pytest.raises(ValueError):
        jm.import_checkpoint_zip(bad_buf.getvalue(), "voxcpm2", "bad")

    # HF push defaults to private=True
    calls = {}

    class FakeHfApi:
        def create_repo(self, repo_id, private=True, exist_ok=True):
            calls["create"] = (repo_id, private)

        def upload_folder(self, folder_path, repo_id, repo_type="model"):
            calls["upload"] = (repo_id, repo_type)

    url = jm.push_checkpoint_to_hf(ckpt.id, "user/my-voice", hf_token="hf_ephemeral", api_client=FakeHfApi())
    assert calls["create"] == ("user/my-voice", True)
    assert "user/my-voice" in url


@pytest.mark.asyncio
async def test_io_lane_cancel_marks_cancelled_and_emits_event(tmp_path):
    store = StudioStore(tmp_path / "studio.db")
    store.init_schema()
    jm = JobManager(store, ModelRegistry(store), tmp_path, tmp_path / "envs")

    async def raising_install(ctx):
        while not ctx.cancel_flag.exists():
            await asyncio.sleep(0.02)
        raise RuntimeError("Installation cancelled by user.")

    job = await jm.submit_io_job("model_install", {"model_id": "xtts_v2"}, runner_coro_factory=raising_install)
    await asyncio.sleep(0.04)
    await jm.cancel_job(job.id)
    await jm.wait_for_job(job.id)
    assert store.get_job(job.id).status == "cancelled"
    events = [ev async for ev in jm.stream_events(job.id)]
    assert any(ev.get("type") == "status" and ev.get("stage") == "cancelled" for ev in events)

