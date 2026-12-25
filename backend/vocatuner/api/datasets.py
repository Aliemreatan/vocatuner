"""Dataset CRUD, 4-source ingestion, preprocessing, clip editing, and guided prompt routes."""

from __future__ import annotations

import asyncio
import mimetypes
import shutil
import zipfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from vocatuner.datasets.ingest_hf import (
    HF_PRESETS,
    import_hf_dataset,
    inspect_hf_dataset,
)
from vocatuner.datasets.ingest_upload import (
    import_ready_archive,
    save_raw_audio,
    save_recorded_clip,
)
from vocatuner.datasets.ingest_url import _is_within, import_from_url, validate_public_url
from vocatuner.datasets.preprocess import (
    compute_diagnostics,
    preprocess_dataset,
    write_manifest,
)
from vocatuner.datasets.prompts import get_prompt_decks
from vocatuner.datasets.schemas import (
    ClipUpdate,
    DatasetCreate,
    DatasetUpdate,
    HFImportRequest,
    HFInspectRequest,
    URLImportRequest,
)

router = APIRouter()


class PreprocessRequest(BaseModel):
    skip_whisper: bool = False
    whisper_model: str | None = None


def _dataset_dir(request: Request, dataset_id: str) -> Path:
    return request.app.state.settings.data_dir / "datasets" / dataset_id


def _require_dataset(request: Request, dataset_id: str):
    ds = request.app.state.store.get_dataset(dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    return ds


@router.get("/prompts")
async def list_prompt_decks() -> dict:
    return get_prompt_decks()


@router.get("/datasets/hf/presets")
async def list_hf_presets() -> dict:
    return {"presets": HF_PRESETS}


@router.post("/datasets/hf/inspect")
async def hf_inspect(req: HFInspectRequest) -> dict:
    try:
        return await asyncio.to_thread(inspect_hf_dataset, req)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/datasets")
async def list_datasets(request: Request) -> dict:
    return {"datasets": [d.model_dump() for d in request.app.state.store.list_datasets()]}


@router.post("/datasets", status_code=201)
async def create_dataset(payload: DatasetCreate, request: Request) -> dict:
    ds = request.app.state.store.create_dataset(payload)
    ds_dir = _dataset_dir(request, ds.id)
    (ds_dir / "raw").mkdir(parents=True, exist_ok=True)
    (ds_dir / "clips").mkdir(parents=True, exist_ok=True)
    return ds.model_dump()


@router.patch("/datasets/{dataset_id}")
async def update_dataset(dataset_id: str, payload: DatasetUpdate, request: Request) -> dict:
    _require_dataset(request, dataset_id)
    updated = request.app.state.store.update_dataset(dataset_id, payload.model_dump(exclude_none=True))
    return updated.model_dump()


@router.delete("/datasets/{dataset_id}")
async def delete_dataset(dataset_id: str, request: Request) -> dict:
    _require_dataset(request, dataset_id)
    request.app.state.store.delete_dataset(dataset_id)
    ds_dir = _dataset_dir(request, dataset_id)
    if ds_dir.exists():
        shutil.rmtree(ds_dir, ignore_errors=True)
    return {"deleted": True, "id": dataset_id}


@router.post("/datasets/{dataset_id}/upload")
async def upload_files(
    dataset_id: str,
    request: Request,
    files: list[UploadFile] = File(...),
) -> dict:
    ds = _require_dataset(request, dataset_id)
    ds_dir = _dataset_dir(request, dataset_id)
    saved_raw: list[str] = []
    imported_clips = 0

    for up in files:
        content = await up.read()
        fname = up.filename or "audio.wav"
        if fname.lower().endswith(".zip"):
            try:
                clips = await asyncio.to_thread(
                    import_ready_archive,
                    ds_dir,
                    content,
                    ds.target_languages[0],
                    ds.default_speaker,
                    dataset_id,
                )
            except (ValueError, zipfile.BadZipFile) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            for c in clips:
                request.app.state.store.upsert_clip(c)
                imported_clips += 1
            if clips:
                write_manifest(request.app.state.store.list_clips(dataset_id), ds_dir / "manifest.jsonl")
        else:
            p = await asyncio.to_thread(save_raw_audio, ds_dir, fname, content)
            saved_raw.append(p.name)

    return {"saved_raw": saved_raw, "imported_clips": imported_clips}


@router.post("/datasets/{dataset_id}/record-clip", status_code=201)
async def record_clip(
    dataset_id: str,
    request: Request,
    file: UploadFile = File(...),
    text: str = Form(""),
    language: str = Form("tr"),
    emotion: str = Form("neutral"),
    speaker: str = Form("speaker_1"),
) -> dict:
    ds = _require_dataset(request, dataset_id)
    ds_dir = _dataset_dir(request, dataset_id)
    content = await file.read()
    try:
        clip = await asyncio.to_thread(
            save_recorded_clip,
            ds_dir,
            dataset_id,
            file.filename or "mic.webm",
            content,
            text,
            language or ds.target_languages[0],
            emotion,
            speaker or ds.default_speaker,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    request.app.state.store.upsert_clip(clip)
    write_manifest(request.app.state.store.list_clips(dataset_id), ds_dir / "manifest.jsonl")
    return clip.model_dump()


@router.post("/datasets/{dataset_id}/import-hf", status_code=202)
async def import_hf(dataset_id: str, payload: HFImportRequest, request: Request) -> dict:
    ds = _require_dataset(request, dataset_id)
    ds_dir = _dataset_dir(request, dataset_id)
    store = request.app.state.store
    jm = request.app.state.job_manager

    # Apply dataset defaults when request omitted explicit values
    eff_payload = payload.model_copy(
        update={
            "default_language": payload.default_language or ds.target_languages[0],
            "default_speaker": payload.default_speaker or ds.default_speaker,
        }
    )

    # Do not store hf_token inside job payload
    safe_payload = eff_payload.model_dump(exclude={"hf_token"})
    safe_payload["dataset_id"] = dataset_id

    async def _run(ctx) -> None:
        loop = asyncio.get_running_loop()

        def _prog(val: float, msg: str) -> None:
            ctx.update_progress(val)
            asyncio.run_coroutine_threadsafe(
                ctx.emit({"type": "log", "level": "info", "message": msg}),
                loop,
            ).result(timeout=5.0)

        clips = await asyncio.to_thread(
            import_hf_dataset,
            ds_dir,
            dataset_id,
            eff_payload,
            None,
            _prog,
            ctx.cancel_flag,
        )
        for c in clips:
            store.upsert_clip(c)
        write_manifest(store.list_clips(dataset_id), ds_dir / "manifest.jsonl")

    job = await jm.submit_io_job("import_hf", safe_payload, _run)
    return {"job_id": job.id, "status": job.status}


@router.post("/datasets/{dataset_id}/import-url", status_code=202)
async def import_url(dataset_id: str, payload: URLImportRequest, request: Request) -> dict:
    _require_dataset(request, dataset_id)
    ds_dir = _dataset_dir(request, dataset_id)
    settings = request.app.state.settings
    jm = request.app.state.job_manager

    # Validate upfront so SSRF/scheme errors fail fast with HTTP 400 instead of 202
    try:
        await asyncio.to_thread(validate_public_url, payload.url, settings.allow_private_urls)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def _run(ctx) -> None:
        loop = asyncio.get_running_loop()

        def _prog(val: float, msg: str) -> None:
            ctx.update_progress(val)
            asyncio.run_coroutine_threadsafe(
                ctx.emit({"type": "log", "level": "info", "message": msg}),
                loop,
            ).result(timeout=5.0)

        await asyncio.to_thread(
            import_from_url,
            ds_dir,
            dataset_id,
            payload,
            settings.allow_private_urls,
            settings.max_download_bytes,
            None,
            _prog,
            ctx.cancel_flag,
        )

    job = await jm.submit_io_job("import_url", {**payload.model_dump(), "dataset_id": dataset_id}, _run)
    return {"job_id": job.id, "status": job.status}


@router.post("/datasets/{dataset_id}/preprocess", status_code=202)
async def run_preprocess(dataset_id: str, payload: PreprocessRequest, request: Request) -> dict:
    ds = _require_dataset(request, dataset_id)
    ds_dir = _dataset_dir(request, dataset_id)
    store = request.app.state.store
    jm = request.app.state.job_manager

    async def _run(ctx) -> None:
        loop = asyncio.get_running_loop()

        def _prog(val: float, msg: str) -> None:
            ctx.update_progress(val)
            asyncio.run_coroutine_threadsafe(
                ctx.emit({"type": "log", "level": "info", "message": msg}),
                loop,
            ).result(timeout=5.0)

        existing = store.list_clips(dataset_id)
        clips = await asyncio.to_thread(
            preprocess_dataset,
            ds_dir,
            dataset_id,
            ds.target_languages,
            ds.default_speaker,
            None,
            existing,
            payload.skip_whisper,
            payload.whisper_model,
            _prog,
            ctx.cancel_flag,
        )
        store.replace_clips(dataset_id, clips)

    job = await jm.submit_gpu_job("preprocess", {"dataset_id": dataset_id, **payload.model_dump()}, _run)
    return {"job_id": job.id, "status": job.status}


@router.get("/datasets/{dataset_id}/clips")
async def list_clips(dataset_id: str, request: Request) -> dict:
    ds = _require_dataset(request, dataset_id)
    clips = request.app.state.store.list_clips(dataset_id)
    diag = compute_diagnostics(clips, ds.target_languages)
    return {
        "clips": [c.model_dump() for c in clips],
        "diagnostics": diag,
    }


@router.patch("/datasets/{dataset_id}/clips/{clip_id}")
async def patch_clip(dataset_id: str, clip_id: str, payload: ClipUpdate, request: Request) -> dict:
    _require_dataset(request, dataset_id)
    updated = request.app.state.store.update_clip(dataset_id, clip_id, payload.model_dump(exclude_none=True))
    if not updated:
        raise HTTPException(status_code=404, detail=f"Clip '{clip_id}' not found.")
    ds_dir = _dataset_dir(request, dataset_id)
    write_manifest(request.app.state.store.list_clips(dataset_id), ds_dir / "manifest.jsonl")
    return updated.model_dump()


@router.get("/datasets/{dataset_id}/clips/{clip_id}/audio")
async def clip_audio(dataset_id: str, clip_id: str, request: Request) -> FileResponse:
    _require_dataset(request, dataset_id)
    clip = request.app.state.store.get_clip(dataset_id, clip_id)
    if not clip:
        raise HTTPException(status_code=404, detail=f"Clip '{clip_id}' not found.")
    ds_dir = _dataset_dir(request, dataset_id)
    audio_file = (ds_dir / clip.audio_path).resolve()
    if not _is_within(ds_dir, audio_file) or not audio_file.is_file():
        raise HTTPException(status_code=404, detail="Audio file not found on disk.")
    mime, _ = mimetypes.guess_type(str(audio_file))
    return FileResponse(str(audio_file), media_type=mime or "audio/wav")
