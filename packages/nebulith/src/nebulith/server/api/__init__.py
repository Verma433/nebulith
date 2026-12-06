from fastapi import APIRouter

from nebulith.server.api import health, runs, specs, targets

API_PREFIX = "/api/v1"


def public_router() -> APIRouter:
    router = APIRouter(prefix=API_PREFIX)
    router.include_router(health.router)
    return router


def protected_router() -> APIRouter:
    router = APIRouter(prefix=API_PREFIX)
    for module in (specs, targets, runs):
        router.include_router(module.router)
    return router


def stream_router() -> APIRouter:
    router = APIRouter(prefix=API_PREFIX)
    router.include_router(runs.streams)
    return router
