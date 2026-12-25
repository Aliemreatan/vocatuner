"""System status, model catalog, lazy environment installation, and custom model routes."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, HTTPException, Request

from vocatuner.datasets.schemas import CustomModelCreate
from vocatuner.hardware import probe_hardware
from vocatuner.models.env_manager import install_model_env

router = APIRouter()


@router.get("/system/status")
async def system_status(request: Request) -> dict:
    settings = request.app.state.settings
    hw = await asyncio.to_thread(probe_hardware, settings.data_dir, runtime_env=settings.runtime_env)
    jm = request.app.state.job_manager
    return {
        **hw.model_dump(),
        "auth_enabled": settings.auth_enabled,
        "gpu_queue": jm.active_gpu_summary(),
        "data_dir": str(settings.data_dir),
        "envs_dir": str(settings.envs_dir),
    }


@router.get("/models")
async def list_models(request: Request) -> dict:
    settings = request.app.state.settings
    hw = await asyncio.to_thread(probe_hardware, settings.data_dir, runtime_env=settings.runtime_env)
    reg = request.app.state.registry
    return {
        "models": reg.list_models(os_name=hw.os_name, vram_tier=hw.tier, envs_dir=settings.envs_dir),
        "hardware_tier": hw.tier,
        "os_name": hw.os_name,
    }


@router.post("/models/{model_id}/install", status_code=202)
async def install_model(model_id: str, request: Request) -> dict:
    reg = request.app.state.registry
    jm = request.app.state.job_manager
    settings = request.app.state.settings
    try:
        adapter = reg.get_adapter(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    async def _run(ctx) -> None:
        loop = asyncio.get_running_loop()

        def _log(msg: str) -> None:
            asyncio.run_coroutine_threadsafe(
                ctx.emit({"type": "log", "level": "info", "message": msg}),
                loop,
            ).result(timeout=5.0)

        await asyncio.to_thread(
            install_model_env,
            settings.envs_dir,
            adapter,
            on_log=_log,
            cancel_flag=ctx.cancel_flag,
        )

    try:
        job = await jm.submit_io_job("model_install", {"model_id": model_id}, _run)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"job_id": job.id, "status": job.status}


@router.post("/models/custom", status_code=201)
async def create_custom_model(payload: CustomModelCreate, request: Request) -> dict:
    store = request.app.state.store
    reg = request.app.state.registry
    if payload.id in reg.builtin_ids():
        raise HTTPException(status_code=400, detail=f"Model ID '{payload.id}' conflicts with a built-in adapter.")
    record = store.create_custom_model(payload.model_dump())
    return {"model": record}


@router.delete("/models/custom/{model_id}")
async def delete_custom_model(model_id: str, request: Request) -> dict:
    store = request.app.state.store
    if not store.delete_custom_model(model_id):
        raise HTTPException(status_code=404, detail=f"Custom model '{model_id}' not found.")
    return {"deleted": True, "id": model_id}
