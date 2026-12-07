import asyncio
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, status
from fastapi.responses import StreamingResponse

from nebulith.agent.registry import RunRegistry
from nebulith.playground import Playground
from nebulith.protocol import RUN_ID_PATTERN, GenerationChunk, GenerationRequest
from nebulith.spec import SpecValidationError, load_spec
from nebulith.spec.model import ConfigModel

NDJSON = "application/x-ndjson"

RunId = Annotated[str, Path(pattern=RUN_ID_PATTERN)]


def playground_router(registry: RunRegistry, playground: Playground) -> APIRouter:
    router = APIRouter()

    @router.post("/runs/{run_id}/generate", response_class=StreamingResponse)
    async def generate(run_id: RunId, request: GenerationRequest) -> StreamingResponse:
        directory = registry.directory(run_id)
        try:
            job = await asyncio.to_thread(load_spec, directory.spec)
        except (OSError, SpecValidationError) as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        weights, adapter = None, False
        if request.checkpoint is not None:
            listed = await asyncio.to_thread(registry.checkpoints, run_id)
            found = next((item for item in listed if item.path == request.checkpoint), None)
            if found is None:
                raise HTTPException(
                    status.HTTP_404_NOT_FOUND,
                    f"{request.checkpoint} is not a retained checkpoint of run {run_id}",
                )
            weights, adapter = found.path, found.weights == "adapter"
        elif isinstance(job.model, ConfigModel):
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                "this run trained a model from a config, so it has no base weights to compare",
            )
        chunks = playground.generate(
            job.model_dump(mode="json", by_alias=True), weights, adapter=adapter, request=request
        )
        return StreamingResponse(_lines(chunks), media_type=NDJSON)

    @router.post("/playground/unload", status_code=status.HTTP_204_NO_CONTENT)
    async def unload() -> None:
        await asyncio.to_thread(playground.close)

    return router


async def _lines(chunks: AsyncIterator[GenerationChunk]) -> AsyncIterator[str]:
    async for chunk in chunks:
        yield chunk.model_dump_json(exclude_none=True) + "\n"
