import logging
from collections.abc import Mapping

from nebulith.server.agents import AgentClient, AgentError
from nebulith.server.connectors import AgentConnector
from nebulith.server.schemas import TargetOut

logger = logging.getLogger(__name__)


class TargetNotFoundError(LookupError):
    pass


class TargetUnavailableError(RuntimeError):
    pass


class Targets:
    def __init__(self, connectors: Mapping[str, AgentConnector]) -> None:
        self._connectors = dict(connectors)
        self._clients: dict[str, AgentClient] = {}
        self._errors: dict[str, str] = {}

    async def connect_all(self) -> None:
        for name, connector in self._connectors.items():
            try:
                self._clients[name] = await connector.connect()
            except AgentError as exc:
                self._errors[name] = str(exc)
                logger.error("target %s is unavailable: %s", name, exc)

    def client(self, name: str) -> AgentClient:
        if name not in self._connectors:
            raise TargetNotFoundError(name)
        client = self._clients.get(name)
        if client is None:
            raise TargetUnavailableError(self._errors.get(name, f"target {name} is not connected"))
        return client

    def describe(self) -> list[TargetOut]:
        return [
            TargetOut(
                name=name,
                kind=connector.kind,
                connected=name in self._clients,
                error=self._errors.get(name),
            )
            for name, connector in self._connectors.items()
        ]

    async def close(self) -> None:
        for connector in self._connectors.values():
            await connector.close()
        self._clients.clear()
