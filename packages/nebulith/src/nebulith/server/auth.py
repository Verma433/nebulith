import secrets
from typing import Annotated

from fastapi import Header, HTTPException, WebSocket, status

SUBPROTOCOL = "nebulith.v1"
BEARER_SUBPROTOCOL_PREFIX = "bearer."


class TokenGuard:
    def __init__(self, token: str) -> None:
        self._expected = token.encode()

    def matches(self, candidate: str | None) -> bool:
        return candidate is not None and secrets.compare_digest(candidate.encode(), self._expected)

    def http(self, authorization: Annotated[str | None, Header()] = None) -> None:
        if not self.matches(_bearer(authorization)):
            raise HTTPException(
                status.HTTP_401_UNAUTHORIZED,
                "invalid or missing token",
                headers={"WWW-Authenticate": "Bearer"},
            )

    def websocket(self, websocket: WebSocket) -> bool:
        offered: list[str] = websocket.scope.get("subprotocols", [])
        tokens = [
            value.removeprefix(BEARER_SUBPROTOCOL_PREFIX)
            for value in offered
            if value.startswith(BEARER_SUBPROTOCOL_PREFIX)
        ]
        tokens.append(_bearer(websocket.headers.get("authorization")) or "")
        return any(self.matches(token) for token in tokens if token)


def _bearer(header: str | None) -> str | None:
    if header is None:
        return None
    scheme, _, value = header.partition(" ")
    return value if scheme.lower() == "bearer" and value else None
