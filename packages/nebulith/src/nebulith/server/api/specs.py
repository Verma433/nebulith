from typing import Any

from fastapi import APIRouter

from nebulith.server.schemas import SpecPayload, ValidationReport
from nebulith.server.specs import validation_report
from nebulith.spec import job_spec_schema

router = APIRouter(prefix="/specs", tags=["specs"])


@router.get("/schema")
async def schema() -> dict[str, Any]:
    return job_spec_schema()


@router.post("/validate")
async def validate(payload: SpecPayload) -> ValidationReport:
    return validation_report(payload.spec)
