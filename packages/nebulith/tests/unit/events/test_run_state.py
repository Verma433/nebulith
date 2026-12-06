from datetime import UTC, datetime
from typing import Any

from nebulith.events import Event, EventType, RunState, RunStatus


def _event(
    seq: int, event_type: EventType, data: dict[str, Any] | None = None, **extra: Any
) -> Event:
    return Event(seq=seq, ts=datetime.now(UTC), type=event_type, data=data or {}, **extra)


def test_state_follows_the_run_lifecycle() -> None:
    events = [
        _event(1, EventType.RUN_STARTED),
        _event(2, EventType.TRAIN_STARTED, {"max_steps": 30}),
        _event(3, EventType.METRIC, {"loss": 1.0}, step=10),
        _event(4, EventType.RUN_FINISHED),
    ]

    states = [RunState().apply_all(events[:count]) for count in range(5)]

    assert [state.status for state in states] == [
        RunStatus.PROVISIONING,
        RunStatus.RUNNING,
        RunStatus.RUNNING,
        RunStatus.RUNNING,
        RunStatus.SUCCEEDED,
    ]
    final = states[-1]
    assert (final.last_seq, final.step, final.max_steps) == (4, 10, 30)
    assert final.started_at == events[0].ts
    assert final.finished_at == events[3].ts
    assert final.terminal


def test_failure_keeps_the_error_message() -> None:
    state = RunState().apply(_event(1, EventType.RUN_FAILED, {"message": "boom"}))

    assert (state.status, state.error) == (RunStatus.FAILED, "boom")


def test_terminal_status_and_replayed_events_are_stable() -> None:
    cancelled = RunState().apply(_event(1, EventType.RUN_CANCELLED))

    later = cancelled.apply(_event(2, EventType.RUN_STARTED))
    replayed = later.apply(_event(1, EventType.RUN_FINISHED))

    assert later.status is RunStatus.CANCELLED
    assert later.last_seq == 2
    assert replayed is later
