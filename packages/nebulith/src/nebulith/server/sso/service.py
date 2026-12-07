import asyncio
import secrets
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import httpx
from sqlalchemy import delete

from nebulith.server.db import Database, SsoRequestRecord
from nebulith.server.errors import ConflictError, NotFoundError
from nebulith.server.schemas import ProviderKind, ProviderOut
from nebulith.server.sessions import token_hash
from nebulith.server.sso.config import (
    AuthConfig,
    LdapProvider,
    OidcProvider,
    SamlProvider,
)
from nebulith.server.sso.config import Mapping as GroupMapping
from nebulith.server.sso.identity import ExternalIdentity, SsoError

if TYPE_CHECKING:
    from nebulith.server.sso.ldap import Connect, LdapClient
    from nebulith.server.sso.oidc import OidcClient
    from nebulith.server.sso.saml import SamlClient

BINDING_COOKIE = "__Host-nebulith_sso"
REQUEST_SECONDS = 600
API_PREFIX = "/api/v1/auth"
EXPIRED = "this sign-in has expired or was already used; start again"


@dataclass(frozen=True, slots=True)
class Started:
    redirect: str
    binding: str


@dataclass(frozen=True, slots=True)
class Finished:
    identity: ExternalIdentity
    next_path: str


def safe_next(path: str | None) -> str:
    """Only paths on this server, so a sign-in link cannot send users elsewhere."""
    if not path or not path.startswith("/") or path.startswith(("//", "/\\")):
        return "/"
    return path[:512]


class SingleSignOn:
    """Sign-in through OIDC, SAML and LDAP providers (ADR-0020)."""

    def __init__(
        self,
        config: AuthConfig | None,
        db: Database,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        ldap_connect: "Connect | None" = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.config = config or AuthConfig()
        self._db = db
        self._clock = clock
        self._clients: dict[str, Any] = {}
        try:
            for provider in self.config.providers:
                self._clients[provider.id] = self._client(provider, transport, ldap_connect)
        except ModuleNotFoundError as exc:
            raise RuntimeError(f"single sign-on needs {exc.name}; install nebulith[sso]") from exc

    @property
    def password_login(self) -> bool:
        return self.config.password_login

    def providers(self) -> list[ProviderOut]:
        return [
            ProviderOut(id=item.id, kind=ProviderKind(item.kind), label=item.label)
            for item in self.config.providers
        ]

    async def start(self, provider_id: str, next_path: str | None) -> Started:
        provider = self._provider(provider_id)
        binding = secrets.token_urlsafe(32)
        nonce = verifier = ""
        if isinstance(provider, OidcProvider):
            state, nonce, verifier = (secrets.token_urlsafe(n) for n in (32, 32, 48))
            redirect = (await self._oidc(provider_id).begin(state, nonce, verifier)).url
        elif isinstance(provider, SamlProvider):
            state = f"_{secrets.token_hex(20)}"
            redirect = self._saml(provider_id).begin(state, relay_state=provider_id)
        else:
            raise ConflictError(f"{provider.label} signs in with a username and password")
        expires = datetime.fromtimestamp(self._clock(), UTC) + timedelta(seconds=REQUEST_SECONDS)
        async with self._db.session() as session:
            session.add(
                SsoRequestRecord(
                    binding_hash=token_hash(binding),
                    provider=provider_id,
                    state=state,
                    nonce=nonce,
                    verifier=verifier,
                    next_path=safe_next(next_path),
                    expires_at=expires,
                )
            )
            await session.commit()
        return Started(redirect, binding)

    async def finish_oidc(
        self, provider_id: str, binding: str | None, params: Mapping[str, str]
    ) -> Finished:
        self._provider(provider_id)
        request = await self._claim(provider_id, binding)
        if error := params.get("error"):
            reason = params.get("error_description") or error
            raise SsoError(f"the identity provider refused the sign-in: {reason[:200]}")
        if not secrets.compare_digest(params.get("state", ""), request.state):
            raise SsoError("the sign-in response does not match this browser; start again")
        code = params.get("code")
        if not code:
            raise SsoError("the identity provider sent no authorization code")
        identity = await self._oidc(provider_id).complete(code, request.nonce, request.verifier)
        return Finished(identity, request.next_path)

    async def finish_saml(
        self, provider_id: str, binding: str | None, saml_response: str
    ) -> Finished:
        self._provider(provider_id)
        request = await self._claim(provider_id, binding)
        client = self._saml(provider_id)
        identity = await asyncio.to_thread(client.complete, saml_response, request.state)
        return Finished(identity, request.next_path)

    async def ldap(self, provider_id: str, username: str, password: str) -> ExternalIdentity:
        provider = self._provider(provider_id)
        if not isinstance(provider, LdapProvider):
            raise ConflictError(f"{provider.label} signs in through its own page")
        client: LdapClient = self._clients[provider_id]
        return await client.authenticate(username, password)

    def metadata(self, provider_id: str) -> str:
        return self._saml(provider_id).metadata()

    def mapping_of(self, provider_id: str) -> GroupMapping:
        return self._provider(provider_id).mapping

    async def purge(self) -> None:
        now = datetime.fromtimestamp(self._clock(), UTC)
        async with self._db.session() as session:
            await session.execute(delete(SsoRequestRecord).where(SsoRequestRecord.expires_at < now))
            await session.commit()

    async def _claim(self, provider_id: str, binding: str | None) -> SsoRequestRecord:
        if not binding:
            raise SsoError(EXPIRED)
        async with self._db.session() as session:
            request = await session.get(SsoRequestRecord, token_hash(binding))
            if request is not None:
                await session.delete(request)
                await session.commit()
        now = datetime.fromtimestamp(self._clock(), UTC)
        if request is None or request.provider != provider_id or request.expires_at < now:
            raise SsoError(EXPIRED)
        return request

    def _provider(self, provider_id: str) -> OidcProvider | LdapProvider | SamlProvider:
        provider = self.config.provider(provider_id)
        if provider is None:
            raise NotFoundError("sign-in provider", provider_id)
        return provider

    def _oidc(self, provider_id: str) -> "OidcClient":
        if not isinstance(self._provider(provider_id), OidcProvider):
            raise NotFoundError("OIDC provider", provider_id)
        return self._clients[provider_id]

    def _saml(self, provider_id: str) -> "SamlClient":
        if not isinstance(self._provider(provider_id), SamlProvider):
            raise NotFoundError("SAML provider", provider_id)
        return self._clients[provider_id]

    def _client(
        self,
        provider: OidcProvider | LdapProvider | SamlProvider,
        transport: httpx.AsyncBaseTransport | None,
        ldap_connect: "Connect | None",
    ) -> Any:
        base = f"{self.config.public_url}{API_PREFIX}"
        if isinstance(provider, OidcProvider):
            from nebulith.server.sso.oidc import OidcClient  # noqa: PLC0415

            return OidcClient(
                provider,
                f"{base}/oidc/{provider.id}/callback",
                transport=transport,
                clock=self._clock,
            )
        if isinstance(provider, SamlProvider):
            from nebulith.server.sso.saml import SamlClient  # noqa: PLC0415

            return SamlClient(
                provider,
                acs_url=f"{base}/saml/{provider.id}/acs",
                metadata_url=f"{base}/saml/{provider.id}/metadata",
                clock=self._clock,
            )
        from nebulith.server.sso.ldap import LdapClient  # noqa: PLC0415

        return LdapClient(provider, connect=ldap_connect)
