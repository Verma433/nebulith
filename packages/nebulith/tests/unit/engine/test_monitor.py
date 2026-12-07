import time
from collections.abc import Mapping
from typing import Any

from nebulith.engine.monitor import SystemMonitor
from nebulith.events import EventType
from nebulith.protocol import SystemSample


class RecordingSink:
    def __init__(self) -> None:
        self.events: list[tuple[EventType, dict[str, Any]]] = []

    def emit(
        self,
        event_type: EventType,
        data: Mapping[str, Any] | None = None,
        *,
        step: int | None = None,
    ) -> None:
        self.events.append((event_type, dict(data or {})))

    def close(self) -> None:
        pass


def test_monitor_emits_system_samples_until_stopped() -> None:
    sink = RecordingSink()

    with SystemMonitor(sink, interval=0.05):
        deadline = time.monotonic() + 10
        while len(sink.events) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
    emitted = len(sink.events)
    time.sleep(0.15)

    assert emitted >= 2
    assert len(sink.events) == emitted
    assert {event_type for event_type, _ in sink.events} == {EventType.SYSTEM}
    sample = SystemSample.model_validate(sink.events[0][1])
    assert sample.memory_total_bytes
    assert sample.cpu_percent is not None


def test_a_zero_interval_turns_sampling_off() -> None:
    sink = RecordingSink()

    with SystemMonitor(sink, interval=0):
        time.sleep(0.1)

    assert sink.events == []
