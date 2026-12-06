from fastapi import APIRouter

from nebulith import __version__
from nebulith.server.schemas import Health

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> Health:
    return Health(status="ok", version=__version__)
