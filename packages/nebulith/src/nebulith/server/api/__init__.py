from fastapi import APIRouter, Depends

from nebulith.server.api import (
    audit,
    auth,
    health,
    models,
    presets,
    projects,
    quotas,
    runs,
    specs,
    sweeps,
    targets,
    users,
)
from nebulith.server.api.caller import caller

API_PREFIX = "/api/v1"


def public_router() -> APIRouter:
    router = APIRouter(prefix=API_PREFIX)
    router.include_router(health.router)
    router.include_router(auth.public)
    return router


def protected_router() -> APIRouter:
    router = APIRouter(prefix=API_PREFIX, dependencies=[Depends(caller)])
    for module_router in (
        auth.router,
        specs.router,
        targets.router,
        runs.router,
        sweeps.router,
        projects.router,
        presets.router,
        models.router,
        users.users,
        users.groups,
        quotas.quotas,
        quotas.usage,
        audit.router,
    ):
        router.include_router(module_router)
    return router


def stream_router() -> APIRouter:
    router = APIRouter(prefix=API_PREFIX)
    router.include_router(runs.streams)
    return router
