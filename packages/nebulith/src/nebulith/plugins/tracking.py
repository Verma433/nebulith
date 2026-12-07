from collections.abc import Mapping
from typing import Any

from nebulith.events import TERMINAL_EVENTS, EventSink, EventType
from nebulith.plugins.api import Group, Tracker
from nebulith.plugins.registry import load
from nebulith.spec.job import TrainingJob


class TrackerSink:
    """Writes events on, and hands every metric to the run's tracker plugins."""

    def __init__(self, events: EventSink, job: TrainingJob, run_id: str) -> None:
        self._events = events
        self._trackers: list[tuple[str, Tracker]] = []
        for reference in job.tracking.plugins:
            tracker = load(Group.TRACKERS, reference.plugin)
            if not isinstance(tracker, Tracker):
                continue
            tracker.start(job, tracker.parse_options(reference.options), run_id)
            self._trackers.append((reference.plugin, tracker))

    def emit(
        self,
        event_type: EventType,
        data: Mapping[str, Any] | None = None,
        *,
        step: int | None = None,
    ) -> None:
        self._events.emit(event_type, data, step=step)
        if event_type is EventType.METRIC and data:
            numbers = {
                key: float(value)
                for key, value in data.items()
                if isinstance(value, int | float) and not isinstance(value, bool)
            }
            self._each(lambda tracker: tracker.log(numbers, step))
        elif event_type in TERMINAL_EVENTS:
            outcome = event_type.value.removeprefix("run.")
            self._each(lambda tracker: tracker.finish(outcome))

    def close(self) -> None:
        self._events.close()

    def _each(self, call: Any) -> None:
        for name, tracker in list(self._trackers):
            try:
                call(tracker)
            except Exception as exc:
                self._trackers.remove((name, tracker))
                self._events.emit(
                    EventType.DIAGNOSIS,
                    {
                        "code": "tracker_failed",
                        "message": f"Tracker plugin {name} failed and was turned off: {exc}",
                        "suggestion": "Check the plugin's options and its service.",
                    },
                )
