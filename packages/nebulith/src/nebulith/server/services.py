from dataclasses import dataclass
from typing import cast

from fastapi.requests import HTTPConnection

from nebulith.server.accounts import Accounts
from nebulith.server.audit import AuditLog
from nebulith.server.auth import Authenticator
from nebulith.server.bundles import ProjectBundles
from nebulith.server.hub import EventHub
from nebulith.server.presets import PresetService
from nebulith.server.projects import ProjectService
from nebulith.server.quotas import QuotaService
from nebulith.server.registry import ModelRegistry
from nebulith.server.runs import RunService
from nebulith.server.sessions import LoginThrottle
from nebulith.server.sso.service import SingleSignOn
from nebulith.server.targets import Targets


@dataclass(frozen=True, slots=True)
class Services:
    auth: Authenticator
    accounts: Accounts
    audit: AuditLog
    throttle: LoginThrottle
    targets: Targets
    runs: RunService
    hub: EventHub
    projects: ProjectService
    presets: PresetService
    models: ModelRegistry
    bundles: ProjectBundles
    sso: SingleSignOn
    quotas: QuotaService


def services(connection: HTTPConnection) -> Services:
    return cast(Services, connection.app.state.services)
