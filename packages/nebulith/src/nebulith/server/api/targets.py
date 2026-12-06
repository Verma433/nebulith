from typing import Annotated

from fastapi import APIRouter, Depends

from nebulith.protocol import EstimateReport, HardwareSnapshot
from nebulith.server.schemas import SpecPayload, TargetOut
from nebulith.server.services import Services, services
from nebulith.server.specs import accepted_job

router = APIRouter(prefix="/targets", tags=["targets"])
Context = Annotated[Services, Depends(services)]


@router.get("")
async def list_targets(context: Context) -> list[TargetOut]:
    return context.targets.describe()


@router.get("/{name}/hardware")
async def hardware(name: str, context: Context) -> HardwareSnapshot:
    return await context.targets.client(name).hardware()


@router.post("/{name}/estimate")
async def estimate(name: str, payload: SpecPayload, context: Context) -> EstimateReport:
    job = accepted_job(payload.spec)
    client = context.targets.client(name)
    return await client.estimate(job.model_dump(mode="json", by_alias=True))
