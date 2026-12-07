from fastapi import APIRouter, status

from nebulith.server.api.caller import CallerDep
from nebulith.server.schemas import SweepOut, SweepPreview, SweepRequest, SweepTrialOut
from nebulith.server.specs import accepted_job
from nebulith.spec.sweep import Trial, expand

router = APIRouter(prefix="/sweeps", tags=["sweeps"])


@router.post("/preview")
async def preview(payload: SweepRequest, caller: CallerDep) -> SweepPreview:
    _name, trials = _trials(payload)
    await caller.submission(trials[0].job)
    return SweepPreview(size=len(trials), trials=[_out(trial) for trial in trials])


@router.post("", status_code=status.HTTP_201_CREATED)
async def submit(payload: SweepRequest, caller: CallerDep) -> SweepOut:
    """Expands the sweep and queues one run per trial (ADR-0023)."""
    name, trials = _trials(payload)
    for trial in trials:
        await caller.submission(trial.job)
    runs = [
        await caller.services.runs.submit(
            trial.job.model_dump(mode="json", by_alias=True),
            None,
            None,
            payload.priority,
            owner=caller.owner,
        )
        for trial in trials
    ]
    await caller.audit(
        "sweep.submitted", f"sweep:{name}", runs=len(runs), method=payload.plan.method
    )
    return SweepOut(name=name, runs=runs)


def _trials(payload: SweepRequest) -> tuple[str, list[Trial]]:
    job = accepted_job(payload.spec, payload.target)
    name = payload.name or job.metadata.name
    return name, expand(job, payload.plan, name=name)


def _out(trial: Trial) -> SweepTrialOut:
    return SweepTrialOut(index=trial.index, name=trial.job.metadata.name, values=trial.values)
