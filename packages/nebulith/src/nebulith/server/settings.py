from dataclasses import dataclass
from pathlib import Path

from nebulith.common.runs import default_runs_root, nebulith_home
from nebulith.server.notifications import SmtpSettings
from nebulith.server.sso.config import AuthConfig

TOKEN_ENV = "NEBULITH_TOKEN"  # noqa: S105
DATABASE_URL_ENV = "NEBULITH_DATABASE_URL"


@dataclass(frozen=True, slots=True, kw_only=True)
class ServerSettings:
    token: str = ""
    data_dir: Path
    runs_root: Path
    database_url: str | None = None
    web_dir: Path | None = None
    allowed_origins: tuple[str, ...] = ()
    max_concurrent_runs: int = 1
    multi_user: bool = False
    session_idle_minutes: int = 30
    session_hours: int = 12
    password_blocklist: Path | None = None
    auth: AuthConfig | None = None
    smtp: SmtpSettings | None = None

    @classmethod
    def defaults(
        cls,
        token: str = "",
        *,
        data_dir: Path | None = None,
        runs_root: Path | None = None,
        database_url: str | None = None,
        web_dir: Path | None = None,
        allowed_origins: tuple[str, ...] = (),
        max_concurrent_runs: int = 1,
        multi_user: bool = False,
        session_idle_minutes: int = 30,
        session_hours: int = 12,
        password_blocklist: Path | None = None,
        auth: AuthConfig | None = None,
        smtp: SmtpSettings | None = None,
    ) -> "ServerSettings":
        return cls(
            token=token,
            data_dir=data_dir or nebulith_home() / "server",
            runs_root=runs_root or default_runs_root(),
            database_url=database_url,
            web_dir=web_dir,
            allowed_origins=allowed_origins,
            max_concurrent_runs=max_concurrent_runs,
            multi_user=multi_user,
            session_idle_minutes=session_idle_minutes,
            session_hours=session_hours,
            password_blocklist=password_blocklist,
            auth=auth,
            smtp=smtp,
        )

    @property
    def database(self) -> str:
        return self.database_url or f"sqlite+aiosqlite:///{self.data_dir / 'nebulith.db'}"
