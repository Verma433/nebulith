from typing import Protocol

from nebulith.server.agents import AgentClient
from nebulith.server.connectors.local import LocalAgentConnector


class AgentConnector(Protocol):
    @property
    def kind(self) -> str: ...

    async def connect(self) -> AgentClient: ...

    async def close(self) -> None: ...


__all__ = ["AgentConnector", "LocalAgentConnector"]
