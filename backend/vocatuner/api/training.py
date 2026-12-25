"""Training jobs, SSE live streams, checkpoint export/import/HF-push, and A/B synthesis routes."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from vocatuner.datasets.ingest_url import _is_within
from vocatuner.jobs.manager import GPUConflictError
from vocatuner.models.base import InferRequest, PrepareConfig, TrainConfig
from vocatuner.models.env_manager import is_env_ready, resolve_venv_python

router = APIRouter()


class TrainRequest(BaseModel):
    dataset_id: str
    model_id: str
    preset: str = "quick"
    base_model_override: str | None = None
    selected_speaker: str | None = None
    resume_from_checkpoint: str | None = None
    advanced_config: dict[str, Any] = Field(default_factory=dict)


class PushHFRequest(BaseModel):
    repo_id: str = Field(..., min_length=3, max_length=200)
    hf_token: str = Field(..., min_length=5)
    private: bool = True


@router.post("/jobs/train", status_code=202)
async def start_train(payload: TrainRequest, request: Request) -> dict:
    store = request.app.state.store
    reg = request.app.state.registry
    jm = request.app.state.job_manager
    settings = request.app.state.settings

    ds = store.get_dataset(payload.dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail=f"Dataset '{payload.dataset_id}' not found.")
    try:
        adapter = reg.get_adapter(payload.model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    ds_dir = settings.data_dir / "datasets" / ds.id
    manifest_path = ds_dir / "manifest.jsonl"
    if not manifest_path.exists():
        raise HTTPException(status_code=400, detail="Dataset has not been preprocessed yet (missing manifest.jsonl).")

    adv = payload.advanced_config or {}
    preset_defaults = adapter.spec.presets.get(payload.preset, {})
    merged_cfg = {**preset_defaults, **adv}

    prep_cfg = PrepareConfig(
        dataset_id=ds.id,
        bilingual_balance=bool(merged_cfg.get("bilingual_balance", True)),
        max_oversample=int(merged_cfg.get("max_oversample", 2)),
        selected_speaker=payload.selected_speaker,
        target_languages=ds.target_languages,
    )

    # Validate upfront inside a temporary directory (catches zero-clip and piper_vits multi-speaker mismatch with 422)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            prep_meta = await asyncio.to_thread(adapter.prepare_dataset, manifest_path, Path(tmp), prep_cfg)
    except ValueError as exc:
        speakers = sorted({c.speaker for c in store.list_clips(ds.id) if c.enabled})
        raise HTTPException(
            status_code=422,
            detail={"message": str(exc), "available_speakers": speakers},
        ) from exc

    async def _run(ctx) -> None:
        prepared_dir = ctx.job_dir / "prepared"
        info = await asyncio.to_thread(adapter.prepare_dataset, manifest_path, prepared_dir, prep_cfg)
        tcfg = TrainConfig(
            dataset_id=ds.id,
            model_id=payload.model_id,
            job_dir=ctx.job_dir,
            base_model_override=payload.base_model_override,
            preset=payload.preset,
            total_steps=int(merged_cfg.get("total_steps", 200)),
            save_every=int(merged_cfg.get("save_every", 50)),
            learning_rate=float(merged_cfg.get("learning_rate", 1e-4)),
            lora_rank=int(merged_cfg.get("lora_rank", 16)),
            lora_alpha=int(merged_cfg.get("lora_alpha", 32)),
            batch_size=int(merged_cfg.get("batch_size", 2)),
            grad_accum=int(merged_cfg.get("grad_accum", 4)),
            quantization=str(merged_cfg.get("quantization", "auto")),
            selected_speaker=payload.selected_speaker,
            resume_from_checkpoint=payload.resume_from_checkpoint,
            bilingual_balance=prep_cfg.bilingual_balance,
        )
        (ctx.job_dir / "config.json").write_text(
            json.dumps(tcfg.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if payload.model_id == "dry_run":
            venv_py = Path(sys.executable)
        elif is_env_ready(settings.envs_dir, payload.model_id):
            venv_py = resolve_venv_python(settings.envs_dir / payload.model_id)
        else:
            raise RuntimeError(
                f"Isolated environment for '{payload.model_id}' is not installed yet. "
                "Click 'Prepare Environment' first."
            )
        cmd = adapter.build_train_command(venv_py, ctx.job_dir, tcfg)
        await jm.run_subprocess_job(
            ctx,
            cmd,
            model_id=payload.model_id,
            languages=info.get("languages") or ds.target_languages,
            speakers=info.get("speakers") or [],
            license_name=adapter.spec.license,
        )

    job = await jm.submit_gpu_job("train", payload.model_dump(), _run)
    return {"job_id": job.id, "status": job.status, "clip_count": prep_meta.get("clip_count", 0)}


@router.get("/jobs")
async def list_jobs(request: Request) -> dict:
    return {"jobs": [j.model_dump() for j in request.app.state.store.list_jobs()]}


@router.get("/jobs/{job_id}")
async def get_job(job_id: str, request: Request) -> dict:
    job = request.app.state.store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job.model_dump()


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str, request: Request) -> dict:
    try:
        job = await request.app.state.job_manager.cancel_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return job.model_dump()


@router.get("/jobs/{job_id}/events")
async def job_events(job_id: str, request: Request):
    if not request.app.state.store.get_job(job_id):
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    async def event_gen():
        async for ev in request.app.state.job_manager.stream_events(job_id):
            yield {"event": ev.get("type", "log"), "data": json.dumps(ev, ensure_ascii=False)}

    return EventSourceResponse(event_gen())


@router.get("/checkpoints")
async def list_checkpoints(request: Request) -> dict:
    return {"checkpoints": [c.model_dump() for c in request.app.state.store.list_checkpoints()]}


@router.get("/checkpoints/{checkpoint_id}/download")
async def download_checkpoint(checkpoint_id: str, request: Request) -> FileResponse:
    try:
        zpath = await asyncio.to_thread(request.app.state.job_manager.export_checkpoint_zip, checkpoint_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(str(zpath), media_type="application/zip", filename=zpath.name)


@router.post("/checkpoints/import", status_code=201)
async def import_checkpoint(
    request: Request,
    file: UploadFile = File(...),
    model_id: str = Form("dry_run"),
    name: str = Form("imported-checkpoint"),
) -> dict:
    content = await file.read()
    try:
        ckpt = await asyncio.to_thread(request.app.state.job_manager.import_checkpoint_zip, content, model_id, name)
    except (ValueError, zipfile.BadZipFile) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ckpt.model_dump()


@router.post("/checkpoints/{checkpoint_id}/push-hf")
async def push_checkpoint_hf(checkpoint_id: str, payload: PushHFRequest, request: Request) -> dict:
    try:
        url = await asyncio.to_thread(
            request.app.state.job_manager.push_checkpoint_to_hf,
            checkpoint_id,
            payload.repo_id,
            payload.hf_token,
            payload.private,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Hugging Face upload failed: {exc}") from exc
    return {"repo_url": url, "private": payload.private}


@router.post("/inference/synthesize")
async def synthesize(payload: InferRequest, request: Request) -> dict:
    store = request.app.state.store
    reg = request.app.state.registry
    jm = request.app.state.job_manager
    datasets_root = request.app.state.settings.data_dir / "datasets"
    try:
        adapter = reg.get_adapter(payload.model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    ckpt_dir: Path | None = None
    if payload.checkpoint_id:
        ckpt = store.get_checkpoint(payload.checkpoint_id)
        if not ckpt:
            raise HTTPException(status_code=404, detail=f"Checkpoint '{payload.checkpoint_id}' not found.")
        if ckpt.model_id != payload.model_id:
            raise HTTPException(
                status_code=400,
                detail=f"Checkpoint '{payload.checkpoint_id}' belongs to model '{ckpt.model_id}', not '{payload.model_id}'.",
            )
        ckpt_dir = Path(ckpt.path)

    # Resolve reference clip path safely within data_dir/datasets
    ref_audio_path: str | None = None
    if payload.ref_clip_id:
        for ds in store.list_datasets():
            clip = store.get_clip(ds.id, payload.ref_clip_id)
            if clip:
                cand = (datasets_root / ds.id / clip.audio_path).resolve()
                if _is_within(datasets_root, cand) and cand.is_file():
                    ref_audio_path = str(cand)
                break
    elif payload.ref_audio_path:
        cand = Path(payload.ref_audio_path).resolve()
        if not _is_within(datasets_root, cand):
            raise HTTPException(status_code=400, detail="ref_audio_path must point inside VocaTuner datasets directory.")
        ref_audio_path = str(cand)

    infer_req = payload.model_copy(update={"ref_audio_path": ref_audio_path})

    try:
        sample = await jm.run_sync_synthesize(
            model_id=payload.model_id,
            checkpoint_dir=ckpt_dir,
            request=infer_req,
            uses_gpu=adapter.uses_gpu(),
        )
    except GPUConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "sample_id": sample.id,
        "audio_url": f"/api/v1/samples/{sample.id}/audio",
        "latency_ms": sample.latency_ms,
        "model_id": sample.model_id,
        "checkpoint_id": sample.checkpoint_id,
    }


@router.get("/samples/{sample_id}/audio")
async def sample_audio(sample_id: str, request: Request) -> FileResponse:
    sample = request.app.state.store.get_sample(sample_id)
    if not sample:
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")
    path = Path(sample.audio_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample audio file not found.")
    return FileResponse(str(path), media_type="audio/wav")
