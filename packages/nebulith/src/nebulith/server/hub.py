import asyncio
from collections import defaultdict
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

from nebulith.events import Event
from nebulith.server.schemas import RunOut


@dataclass(frozen=True, slots=True)
class RunUpdate:
    run: RunOut
    events: list[Event]


class EventHub:
    def __init__(self) -> None:
        self._subscribers: defaultdict[str, set[asyncio.Queue[RunUpdate]]] = defaultdict(set)

    @contextmanager
    def subscribe(self, run_id: str) -> Generator[asyncio.Queue[RunUpdate]]:
        queue: asyncio.Queue[RunUpdate] = asyncio.Queue()
        self._subscribers[run_id].add(queue)
        try:
            yield queue
        finally:
            subscribers = self._subscribers[run_id]
            subscribers.discard(queue)
            if not subscribers:
                del self._subscribers[run_id]

    def publish(self, update: RunUpdate) -> None:
        for queue in self._subscribers.get(update.run.id, ()):
            queue.put_nowait(update)
