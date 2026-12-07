import secrets
from collections.abc import Iterable
from urllib.parse import urlsplit

from fastapi import Request, WebSocket
from fastapi.requests import HTTPConnection

from nebulith.server.access import LOCAL, ForbiddenError, Principal
from nebulith.server.accounts import Accounts
from nebulith.server.sessions import (
    CSRF_HEADER,
    SESSION_COOKIE,
    TOKEN_PREFIX,
    ActiveSession,
    Sessions,
)

SUBPROTOCOL = "nebulith.v1"
BEARER_SUBPROTOCOL_PREFIX = "bearer."
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


class UnauthenticatedError(Exception):
    pass


class Authenticator:
    """Resolves the caller: the session token in single-user mode, accounts in multi-user mode."""

    def __init__(
        self,
        *,
        accounts: Accounts,
        sessions: Sessions,
        token: str | None = None,
        multi_user: bool = False,
        allowed_origins: Iterable[str] = (),
    ) -> None:
        if not multi_user and not token:
            raise ValueError("single-user mode needs a session token")
        self.multi_user = multi_user
        self.accounts = accounts
        self.sessions = sessions
        self._token = (token or "").encode()
        self._origins = frozenset(allowed_origins)

    async def authenticate(self, request: Request) -> Principal:
        bearer = _bearer(request.headers.get("authorization"))
        if bearer is not None:
            principal = await self._from_bearer(bearer)
            if principal is None:
                raise UnauthenticatedError("invalid or expired token")
            return principal
        active = await self.session(request)
        if active is not None:
            if request.method not in SAFE_METHODS and not _matches(
                request.headers.get(CSRF_HEADER), active.csrf_token
            ):
                raise ForbiddenError("missing or invalid CSRF token")
            principal = await self.accounts.principal(active.username)
            if principal is not None:
                return principal
        raise UnauthenticatedError(
            "sign in to continue" if self.multi_user else "invalid or missing token"
        )

    async def websocket(self, websocket: WebSocket) -> Principal | None:
        offered: list[str] = websocket.scope.get("subprotocols", [])
        tokens = [
            value.removeprefix(BEARER_SUBPROTOCOL_PREFIX)
            for value in offered
            if value.startswith(BEARER_SUBPROTOCOL_PREFIX)
        ]
        if header := _bearer(websocket.headers.get("authorization")):
            tokens.append(header)
        for token in tokens:
            if principal := await self._from_bearer(token):
                return principal
        active = await self.session(websocket)
        if active is None or not self._origin_allowed(websocket):
            return None
        return await self.accounts.principal(active.username)

    async def session(self, connection: HTTPConnection) -> ActiveSession | None:
        if not self.multi_user:
            return None
        cookie = connection.cookies.get(SESSION_COOKIE)
        return await self.sessions.resolve(cookie) if cookie else None

    async def _from_bearer(self, token: str) -> Principal | None:
        if not self.multi_user:
            return LOCAL if secrets.compare_digest(token.encode(), self._token) else None
        if not token.startswith(TOKEN_PREFIX):
            return None
        username = await self.sessions.token_owner(token)
        return await self.accounts.principal(username) if username else None

    def _origin_allowed(self, connection: HTTPConnection) -> bool:
        origin = connection.headers.get("origin")
        if origin is None:
            return True
        return origin in self._origins or urlsplit(origin).netloc == connection.headers.get("host")


def _matches(candidate: str | None, expected: str) -> bool:
    return candidate is not None and secrets.compare_digest(candidate.encode(), expected.encode())


def _bearer(header: str | None) -> str | None:
    if header is None:
        return None
    scheme, _, value = header.partition(" ")
    return value if scheme.lower() == "bearer" and value else None
