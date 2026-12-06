from dataclasses import dataclass
from pathlib import Path

from nebulith.common.runs import default_runs_root, nebulith_home

TOKEN_ENV = "NEBULITH_TOKEN"  # noqa: S105


@dataclass(frozen=True, slots=True, kw_only=True)
class ServerSettings:
    token: str
    data_dir: Path
    runs_root: Path
    database_url: str | None = None
    web_dir: Path | None = None
    allowed_origins: tuple[str, ...] = ()

    @classmethod
    def defaults(
        cls,
        token: str,
        *,
        data_dir: Path | None = None,
        runs_root: Path | None = None,
        web_dir: Path | None = None,
        allowed_origins: tuple[str, ...] = (),
    ) -> "ServerSettings":
        return cls(
            token=token,
            data_dir=data_dir or nebulith_home() / "server",
            runs_root=runs_root or default_runs_root(),
            web_dir=web_dir,
            allowed_origins=allowed_origins,
        )

    @property
    def database(self) -> str:
        return self.database_url or f"sqlite+aiosqlite:///{self.data_dir / 'nebulith.db'}"
