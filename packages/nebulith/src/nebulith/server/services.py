from dataclasses import dataclass
from typing import cast

from fastapi.requests import HTTPConnection

from nebulith.server.auth import TokenGuard
from nebulith.server.hub import EventHub
from nebulith.server.runs import RunService
from nebulith.server.targets import Targets


@dataclass(frozen=True, slots=True)
class Services:
    guard: TokenGuard
    targets: Targets
    runs: RunService
    hub: EventHub


def services(connection: HTTPConnection) -> Services:
    return cast(Services, connection.app.state.services)
