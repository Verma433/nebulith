from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Query

from nebulith.server.api.caller import CallerDep
from nebulith.server.schemas import AuditEventOut, AuditVerification

router = APIRouter(prefix="/audit", tags=["audit"])


@router.get("")
async def list_audit_events(  # noqa: PLR0917 - query parameters
    caller: CallerDep,
    actor: Annotated[str | None, Query(max_length=64)] = None,
    action: Annotated[str | None, Query(max_length=64, pattern=r"^[a-z_.]+$")] = None,
    since: datetime | None = None,
    until: datetime | None = None,
    before_seq: Annotated[int | None, Query(ge=1)] = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 200,
) -> list[AuditEventOut]:
    caller.require_admin()
    return await caller.services.audit.entries(
        actor=actor, action=action, since=since, until=until, before_seq=before_seq, limit=limit
    )


@router.get("/verify")
async def verify_audit_log(caller: CallerDep) -> AuditVerification:
    caller.require_admin()
    return await caller.services.audit.verify()
