import base64
import hashlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast
from urllib.parse import urlencode

import httpx
import jwt

from nebulith.server.sso.config import OidcProvider
from nebulith.server.sso.identity import ExternalIdentity, SsoError, group_names

ASYMMETRIC_ALGORITHMS = ("RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384")
DISCOVERY_SECONDS = 3600
LEEWAY_SECONDS = 60
TIMEOUT_SECONDS = 15
OK = 200


@dataclass(frozen=True, slots=True)
class OidcRequest:
    url: str
    state: str
    nonce: str
    verifier: str


def challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


class OidcClient:
    """Authorization code flow with PKCE against one OpenID Connect provider."""

    def __init__(
        self,
        provider: OidcProvider,
        redirect_uri: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._provider = provider
        self._redirect_uri = redirect_uri
        self._transport = transport
        self._clock = clock
        self._discovery: dict[str, Any] | None = None
        self._discovered_at = 0.0
        self._keys: dict[str, Any] = {}

    @property
    def redirect_uri(self) -> str:
        return self._redirect_uri

    async def begin(self, state: str, nonce: str, verifier: str) -> OidcRequest:
        discovery = await self._discover()
        query = urlencode(
            {
                "response_type": "code",
                "client_id": self._provider.client_id,
                "redirect_uri": self._redirect_uri,
                "scope": " ".join(self._provider.scopes),
                "state": state,
                "nonce": nonce,
                "code_challenge": challenge(verifier),
                "code_challenge_method": "S256",
            }
        )
        endpoint = str(discovery["authorization_endpoint"])
        separator = "&" if "?" in endpoint else "?"
        return OidcRequest(f"{endpoint}{separator}{query}", state, nonce, verifier)

    async def complete(self, code: str, nonce: str, verifier: str) -> ExternalIdentity:
        discovery = await self._discover()
        tokens = await self._exchange(str(discovery["token_endpoint"]), code, verifier)
        id_token = tokens.get("id_token")
        if not isinstance(id_token, str):
            raise SsoError("the identity provider returned no ID token")
        claims = await self._verify(id_token, nonce, discovery)
        if self._needs_userinfo(claims) and "userinfo_endpoint" in discovery:
            access_token = tokens.get("access_token")
            if isinstance(access_token, str):
                info = await self._userinfo(str(discovery["userinfo_endpoint"]), access_token)
                if info.get("sub") != claims["sub"]:
                    raise SsoError("the user information belongs to another subject")
                claims = {**info, **claims}
        return self._identity(claims)

    def _needs_userinfo(self, claims: dict[str, Any]) -> bool:
        wanted = [self._provider.username_claim, self._provider.display_name_claim]
        if self._provider.groups_claim:
            wanted.append(self._provider.groups_claim)
        return any(claim not in claims for claim in wanted)

    def _identity(self, claims: dict[str, Any]) -> ExternalIdentity:
        username = claims.get(self._provider.username_claim)
        if not isinstance(username, str) or not username:
            raise SsoError(f"the identity provider sent no {self._provider.username_claim} claim")
        return ExternalIdentity(
            provider=self._provider.id,
            subject=str(claims["sub"]),
            username=username,
            display_name=str(claims.get(self._provider.display_name_claim) or ""),
            groups=group_names(_strings(claims.get(self._provider.groups_claim or ""))),
        )

    async def _discover(self) -> dict[str, Any]:
        if self._discovery and self._clock() - self._discovered_at < DISCOVERY_SECONDS:
            return self._discovery
        url = f"{self._provider.issuer}/.well-known/openid-configuration"
        document = await self._get_json(url)
        if str(document.get("issuer", "")).rstrip("/") != self._provider.issuer:
            raise SsoError("the identity provider's discovery document names another issuer")
        for key in ("authorization_endpoint", "token_endpoint", "jwks_uri"):
            if not isinstance(document.get(key), str):
                raise SsoError(f"the identity provider's discovery document has no {key}")
        self._discovery, self._discovered_at = document, self._clock()
        self._keys = {}
        return document

    async def _exchange(self, endpoint: str, code: str, verifier: str) -> dict[str, Any]:
        form = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self._redirect_uri,
            "code_verifier": verifier,
        }
        secret = os.environ.get(self._provider.client_secret_env or "")
        async with self._client() as client:
            if secret:
                response = await client.post(
                    endpoint, data=form, auth=(self._provider.client_id, secret)
                )
            else:
                response = await client.post(
                    endpoint, data={**form, "client_id": self._provider.client_id}
                )
        if response.status_code != OK:
            raise SsoError(f"the identity provider refused the sign-in ({response.status_code})")
        return _json_object(response)

    async def _userinfo(self, endpoint: str, access_token: str) -> dict[str, Any]:
        async with self._client() as client:
            response = await client.get(
                endpoint, headers={"Authorization": f"Bearer {access_token}"}
            )
        if response.status_code != OK:
            raise SsoError(f"the user information request failed ({response.status_code})")
        return _json_object(response)

    async def _verify(self, id_token: str, nonce: str, discovery: dict[str, Any]) -> dict[str, Any]:
        try:
            header = jwt.get_unverified_header(id_token)
        except jwt.PyJWTError as exc:
            raise SsoError("the ID token is malformed") from exc
        offered = discovery.get("id_token_signing_alg_values_supported") or ["RS256"]
        algorithms = [item for item in ASYMMETRIC_ALGORITHMS if item in offered]
        if header.get("alg") not in algorithms:
            raise SsoError("the ID token is signed with an algorithm Nebulith does not accept")
        key = await self._key(str(header.get("kid", "")), str(discovery["jwks_uri"]))
        try:
            claims: dict[str, Any] = jwt.decode(
                id_token,
                key=key,
                algorithms=algorithms,
                audience=self._provider.client_id,
                issuer=discovery["issuer"],
                leeway=LEEWAY_SECONDS,
                options={"require": ["iss", "sub", "aud", "exp", "iat"]},
            )
        except jwt.PyJWTError as exc:
            raise SsoError(f"the ID token was rejected: {exc}") from exc
        audiences = _strings(claims["aud"])
        if len(audiences) > 1 and claims.get("azp") != self._provider.client_id:
            raise SsoError("the ID token was issued to another client")
        if claims.get("nonce") != nonce:
            raise SsoError("the ID token does not belong to this sign-in")
        return claims

    async def _key(self, kid: str, jwks_uri: str) -> Any:
        if kid not in self._keys:
            document = await self._get_json(jwks_uri)
            self._keys = {
                str(item.get("kid", "")): jwt.PyJWK.from_dict(item).key
                for item in _objects(document.get("keys"))
                if item.get("use", "sig") == "sig"
            }
        if kid not in self._keys:
            if kid == "" and len(self._keys) == 1:
                return next(iter(self._keys.values()))
            raise SsoError("the ID token is signed with an unknown key")
        return self._keys[kid]

    async def _get_json(self, url: str) -> dict[str, Any]:
        try:
            async with self._client() as client:
                response = await client.get(url)
        except httpx.HTTPError as exc:
            raise SsoError(f"the identity provider could not be reached: {exc}") from exc
        if response.status_code != OK:
            raise SsoError(f"the identity provider answered {response.status_code} for {url}")
        return _json_object(response)

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=self._transport, timeout=TIMEOUT_SECONDS, follow_redirects=False
        )


def _strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in cast(list[object], value) if isinstance(item, str | int)]
    return []


def _objects(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    items = cast(list[object], value)
    return [cast(dict[str, Any], item) for item in items if isinstance(item, dict)]


def _json_object(response: httpx.Response) -> dict[str, Any]:
    try:
        value = response.json()
    except json.JSONDecodeError as exc:
        raise SsoError("the identity provider sent an invalid response") from exc
    if not isinstance(value, dict):
        raise SsoError("the identity provider sent an invalid response")
    return cast(dict[str, Any], value)
