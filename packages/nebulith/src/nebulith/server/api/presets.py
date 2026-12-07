from typing import Annotated

from fastapi import APIRouter, Path, Query, status

from nebulith.protocol import RUN_ID_PATTERN
from nebulith.server.api.caller import CallerDep
from nebulith.server.schemas import PresetIn, PresetOut
from nebulith.spec import NAME_PATTERN

router = APIRouter(prefix="/presets", tags=["presets"])
PresetId = Annotated[str, Path(pattern=RUN_ID_PATTERN)]


@router.get("")
async def list_presets(
    caller: CallerDep, project: Annotated[str | None, Query(pattern=NAME_PATTERN)] = None
) -> list[PresetOut]:
    return await caller.services.presets.list_presets(project, caller.visibility)


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_preset(payload: PresetIn, caller: CallerDep) -> PresetOut:
    await caller.contribute(payload.project)
    preset = await caller.services.presets.create(payload, owner=caller.owner)
    await caller.audit("preset.created", f"preset:{preset.id}", name=preset.name)
    return preset


@router.get("/{preset_id}")
async def get_preset(preset_id: PresetId, caller: CallerDep) -> PresetOut:
    return await caller.preset(preset_id)


@router.put("/{preset_id}")
async def update_preset(preset_id: PresetId, payload: PresetIn, caller: CallerDep) -> PresetOut:
    current = await caller.preset(preset_id, change=True)
    if payload.project != current.project:
        await caller.contribute(payload.project)
    preset = await caller.services.presets.update(preset_id, payload)
    await caller.audit("preset.updated", f"preset:{preset_id}", name=preset.name)
    return preset


@router.delete("/{preset_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_preset(preset_id: PresetId, caller: CallerDep) -> None:
    preset = await caller.preset(preset_id, change=True)
    await caller.services.presets.delete(preset_id)
    await caller.audit("preset.deleted", f"preset:{preset_id}", name=preset.name)
