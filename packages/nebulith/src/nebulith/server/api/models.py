from typing import Annotated

from fastapi import APIRouter, Path, Query, status

from nebulith.protocol import RUN_ID_PATTERN
from nebulith.server.api.caller import CallerDep
from nebulith.server.schemas import TAG_PATTERN, ModelDetail, ModelOut, ModelUpdate
from nebulith.spec import NAME_PATTERN

router = APIRouter(prefix="/models", tags=["models"])
ModelId = Annotated[str, Path(pattern=RUN_ID_PATTERN)]


@router.get("")
async def list_models(
    caller: CallerDep,
    name: Annotated[str | None, Query(pattern=NAME_PATTERN)] = None,
    tag: Annotated[str | None, Query(pattern=TAG_PATTERN)] = None,
    project: Annotated[str | None, Query(pattern=NAME_PATTERN)] = None,
) -> list[ModelOut]:
    return await caller.services.models.list_models(name, tag, project, caller.visibility)


@router.get("/{model_id}")
async def get_model(model_id: ModelId, caller: CallerDep) -> ModelDetail:
    return await caller.model(model_id)


@router.patch("/{model_id}")
async def update_model(model_id: ModelId, payload: ModelUpdate, caller: CallerDep) -> ModelOut:
    await caller.model(model_id, change=True)
    model = await caller.services.models.update(model_id, payload)
    await caller.audit(
        "model.updated", f"model:{model_id}", **payload.model_dump(exclude_none=True)
    )
    return model


@router.delete("/{model_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_model(model_id: ModelId, caller: CallerDep) -> None:
    model = await caller.model(model_id, change=True)
    await caller.services.models.delete(model_id)
    await caller.audit("model.deleted", f"model:{model_id}", name=model.name, version=model.version)
