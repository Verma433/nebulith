from pathlib import Path, PurePath

from starlette.exceptions import HTTPException
from starlette.responses import Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope

INDEX = "index.html"
API_ROOT = "api"
SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; connect-src 'self' ws: wss:; img-src 'self' data:; "
        "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


class WebApp(StaticFiles):
    """Serves the built web UI, answering unknown client routes with index.html."""

    def __init__(self, directory: Path) -> None:
        if not (directory / INDEX).is_file():
            raise FileNotFoundError(f"{directory} has no {INDEX}; build the web UI first")
        super().__init__(directory=directory, html=True)

    async def get_response(self, path: str, scope: Scope) -> Response:
        try:
            response = await super().get_response(path, scope)
        except HTTPException as exc:
            if exc.status_code != 404 or PurePath(path).parts[:1] == (API_ROOT,):
                raise
            response = await super().get_response(INDEX, scope)
        response.headers.update(SECURITY_HEADERS)
        return response
