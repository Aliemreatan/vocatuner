"""Combined /api/v1 router."""

from fastapi import APIRouter

from vocatuner.api import datasets, system, training

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(system.router)
api_router.include_router(datasets.router)
api_router.include_router(training.router)
