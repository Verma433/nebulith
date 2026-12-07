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


def test_pause_and_resume_keep_the_first_start_time() -> None:
    first = _event(1, EventType.RUN_STARTED)
    events = [
        first,
        _event(2, EventType.METRIC, step=4),
        _event(3, EventType.RUN_PAUSED, {"checkpoint": "c"}, step=4),
        _event(4, EventType.SYSTEM, {"gpus": []}),
        _event(5, EventType.RUN_RESUMED, {"checkpoint": "c"}),
        _event(6, EventType.RUN_STARTED),
    ]

    states = [RunState().apply_all(events[:count]) for count in range(3, 7)]

    assert [state.status for state in states] == [
        RunStatus.PAUSED,
        RunStatus.PAUSED,
        RunStatus.RUNNING,
        RunStatus.RUNNING,
    ]
    assert not states[0].terminal
    assert states[-1].started_at == first.ts
    assert states[-1].step == 4


def test_a_restart_queues_the_run_again_and_counts() -> None:
    started = _event(1, EventType.RUN_STARTED)
    events = [
        started,
        _event(2, EventType.RUN_RESTARTING, {"attempt": 1, "reason": "preempted"}),
        _event(3, EventType.RUN_STARTED),
        _event(4, EventType.RUN_RESTARTING, {"attempt": 2, "reason": "node failure"}),
    ]

    restarting = RunState().apply_all(events[:2])
    running = RunState().apply_all(events[:3])
    final = RunState().apply_all(events)

    assert (restarting.status, restarting.restarts) == (RunStatus.QUEUED, 1)
    assert running.status is RunStatus.RUNNING
    assert running.started_at == started.ts
    assert (final.status, final.restarts) == (RunStatus.QUEUED, 2)
    assert not final.terminal
