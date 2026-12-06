from pathlib import Path
from typing import Any

from nebulith.server.app import create_app
from nebulith.server.settings import ServerSettings


def openapi_document() -> dict[str, Any]:
    settings = ServerSettings(token="", data_dir=Path(), runs_root=Path())
    return create_app(settings, connectors={}).openapi()
