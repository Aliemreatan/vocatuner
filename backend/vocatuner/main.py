"""FastAPI application factory for VocaTuner."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from vocatuner.api.router import api_router
from vocatuner.auth import create_auth_middleware
from vocatuner.config import AppSettings
from vocatuner.jobs.manager import JobManager
from vocatuner.models.registry import ModelRegistry
from vocatuner.storage import StudioStore


def create_app(settings: AppSettings) -> FastAPI:
    store = StudioStore(settings.data_dir / "studio.db")
    registry = ModelRegistry(store)
    job_manager = JobManager(store, registry, settings.data_dir, settings.envs_dir)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store.init_schema()
        yield
        await job_manager.shutdown()

    app = FastAPI(title="VocaTuner", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.store = store
    app.state.registry = registry
    app.state.job_manager = job_manager
    app.middleware("http")(create_auth_middleware(settings.access_token, settings.auth_enabled))
    app.include_router(api_router)

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "app": "vocatuner"}

    static_dir = Path(__file__).parent / "static"
    assets_dir = static_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            return HTMLResponse(status_code=404, content="Not found")
        candidate = (static_dir / full_path).resolve()
        if full_path and candidate.is_file():
            try:
                candidate.relative_to(static_dir.resolve())
                return FileResponse(str(candidate))
            except ValueError:
                pass
        index_html = static_dir / "index.html"
        if index_html.is_file():
            return FileResponse(str(index_html))
        return HTMLResponse(
            content=(
                "<html><body style='background:#0b1020;color:#e2e8f0;font-family:sans-serif;padding:2rem'>"
                "<h1>VocaTuner API is running</h1>"
                "<p>Frontend bundle not found in backend/vocatuner/static/. Build with npm run build inside frontend/.</p>"
                "</body></html>"
            )
        )

    return app
