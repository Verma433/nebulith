import asyncio

from fastapi import APIRouter, HTTPException, status

from nebulith.data import DataError
from nebulith.inspection import (
    BrowseError,
    InspectionError,
    Inspector,
    inspect_dataset,
    inspect_model,
    list_directory,
)
from nebulith.protocol import (
    DatasetInspection,
    DatasetReport,
    DirectoryListing,
    ModelInspection,
    ModelReport,
)


def inspection_router(inspector: Inspector) -> APIRouter:
    router = APIRouter()

    @router.get("/files")
    async def files(path: str | None = None) -> DirectoryListing:
        try:
            return await asyncio.to_thread(list_directory, path)
        except BrowseError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc

    @router.post("/datasets/inspect")
    async def inspect_data(request: DatasetInspection) -> DatasetReport:
        try:
            return await inspector.run(inspect_dataset, request)
        except DataError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        except ImportError as exc:
            package = exc.name or "a required package"
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                f"{package} is not installed on this target; install nebulith[engine]",
            ) from exc
        except InspectionError as exc:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc

    @router.post("/models/inspect")
    async def inspect_weights(request: ModelInspection) -> ModelReport:
        return await asyncio.to_thread(inspect_model, request)

    return router
