import asyncio
import getpass
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

if TYPE_CHECKING:
    from nebulith.server.accounts import Accounts
    from nebulith.server.audit import AuditLog

users_app = typer.Typer(
    name="users",
    help="Manage the accounts of a multi-user server, on the server machine.",
    no_args_is_help=True,
)
console = Console()
errors = Console(stderr=True)

ROLES = ("admin", "maintainer", "user", "viewer")

DataDir = Annotated[
    Path | None,
    typer.Option("--data-dir", help="The server's data folder. Default: ~/.nebulith/server."),
]
DatabaseUrl = Annotated[
    str | None,
    typer.Option(
        "--database-url",
        envvar="NEBULITH_DATABASE_URL",
        help="The server's database, when it is not SQLite in the data folder.",
    ),
]
PasswordStdin = Annotated[
    bool, typer.Option("--password-stdin", help="Read the password from standard input.")
]
Username = Annotated[str, typer.Argument(help="Lower-case login name.")]


@users_app.command("add")
def add(  # noqa: PLR0917
    username: Username,
    role: Annotated[str, typer.Option(help=f"One of {', '.join(ROLES)}.")] = "user",
    display_name: Annotated[str, typer.Option("--display-name")] = "",
    password_stdin: PasswordStdin = False,
    data_dir: DataDir = None,
    database_url: DatabaseUrl = None,
) -> None:
    """Create an account; the first one should be an administrator."""
    from nebulith.server.access import Role  # noqa: PLC0415
    from nebulith.server.schemas import UserIn  # noqa: PLC0415

    password = _password(password_stdin, confirm=True)
    payload = _valid(
        lambda: UserIn(
            username=username, display_name=display_name, role=Role(_role(role)), password=password
        )
    )

    async def create(accounts: "Accounts", audit: "AuditLog") -> None:
        await accounts.create_user(payload)
        await audit.record(_actor(), "user.created", f"user:{username}", details={"role": role})

    _run(create, data_dir, database_url)
    console.print(f"Created {role} [bold]{username}[/].", highlight=False)


@users_app.command("list")
def list_users(data_dir: DataDir = None, database_url: DatabaseUrl = None) -> None:
    """Show the accounts."""

    async def show(accounts: "Accounts", _audit: "AuditLog") -> None:
        table = Table("User", "Name", "Role", "Active", "Sign-in", "Groups", box=None)
        for user in await accounts.list_users():
            table.add_row(
                user.username,
                user.display_name,
                user.role,
                "yes" if user.active else "no",
                user.source,
                ", ".join(user.groups),
            )
        console.print(table)

    _run(show, data_dir, database_url)


@users_app.command("set-password")
def set_password(
    username: Username,
    password_stdin: PasswordStdin = False,
    data_dir: DataDir = None,
    database_url: DatabaseUrl = None,
) -> None:
    """Set a new password and end the account's sessions."""
    from nebulith.server.schemas import UserUpdate  # noqa: PLC0415

    password = _password(password_stdin, confirm=True)
    payload = _valid(lambda: UserUpdate(password=password))

    async def update(accounts: "Accounts", audit: "AuditLog") -> None:
        await accounts.update_user(username, payload)
        await audit.record(
            _actor(), "user.updated", f"user:{username}", details={"password": "reset"}
        )

    _run(update, data_dir, database_url)
    console.print(f"Password of [bold]{username}[/] changed.", highlight=False)


@users_app.command("update")
def update(  # noqa: PLR0917
    username: Username,
    role: Annotated[str | None, typer.Option(help=f"One of {', '.join(ROLES)}.")] = None,
    active: Annotated[
        bool | None, typer.Option("--active/--inactive", help="Allow or stop signing in.")
    ] = None,
    display_name: Annotated[str | None, typer.Option("--display-name")] = None,
    data_dir: DataDir = None,
    database_url: DatabaseUrl = None,
) -> None:
    """Change an account's role, name or whether it may sign in."""
    from nebulith.server.access import Role  # noqa: PLC0415
    from nebulith.server.schemas import UserUpdate  # noqa: PLC0415

    payload = _valid(
        lambda: UserUpdate(
            role=Role(_role(role)) if role else None, active=active, display_name=display_name
        )
    )

    async def change(accounts: "Accounts", audit: "AuditLog") -> None:
        await accounts.update_user(username, payload)
        await audit.record(
            _actor(),
            "user.updated",
            f"user:{username}",
            details=payload.model_dump(mode="json", exclude_none=True),
        )

    _run(change, data_dir, database_url)
    console.print(f"Updated [bold]{username}[/].", highlight=False)


@users_app.command("link")
def link(
    username: Username,
    provider: Annotated[str, typer.Option("--provider", help="The sign-in provider's id.")],
    subject: Annotated[
        str,
        typer.Option(
            "--subject",
            help="The user's id at the provider: OIDC sub, SAML NameID or LDAP subject.",
        ),
    ],
    data_dir: DataDir = None,
    database_url: DatabaseUrl = None,
) -> None:
    """Let an existing account sign in through a single sign-on provider."""

    async def connect(accounts: "Accounts", audit: "AuditLog") -> None:
        await accounts.link_identity(username, provider, subject)
        await audit.record(
            _actor(),
            "user.linked",
            f"user:{username}",
            details={"provider": provider, "subject": subject},
        )

    _run(connect, data_dir, database_url)
    console.print(f"[bold]{username}[/] can now sign in through {provider}.", highlight=False)


Work = Callable[["Accounts", "AuditLog"], Awaitable[None]]


def _run(work: Work, data_dir: Path | None, database_url: str | None) -> None:
    try:
        from nebulith.server.errors import ConflictError, NotFoundError  # noqa: PLC0415
        from nebulith.server.passwords import PasswordRejectedError  # noqa: PLC0415
    except ModuleNotFoundError as exc:
        errors.print(f"[bold red]error[/] {exc.name} is missing; install nebulith[server]")
        raise typer.Exit(2) from exc

    async def main() -> None:
        async with _services(data_dir, database_url) as (accounts, audit):
            await work(accounts, audit)

    try:
        asyncio.run(main())
    except (ConflictError, NotFoundError, PasswordRejectedError) as exc:
        errors.print(f"[bold red]error[/] {exc}", highlight=False)
        raise typer.Exit(1) from exc


@asynccontextmanager
async def _services(
    data_dir: Path | None, database_url: str | None
) -> AsyncGenerator[tuple["Accounts", "AuditLog"]]:
    from nebulith.server.accounts import Accounts  # noqa: PLC0415
    from nebulith.server.audit import AuditLog  # noqa: PLC0415
    from nebulith.server.db import Database  # noqa: PLC0415
    from nebulith.server.settings import ServerSettings  # noqa: PLC0415

    settings = ServerSettings.defaults(data_dir=data_dir, database_url=database_url)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    database = Database(settings.database)
    try:
        await database.migrate()
        yield Accounts(database), AuditLog(database)
    finally:
        await database.dispose()


def _valid[T](build: Callable[[], T]) -> T:
    try:
        return build()
    except ValidationError as exc:
        problem = exc.errors()[0]
        where = ".".join(str(part) for part in problem["loc"])
        errors.print(f"[bold red]error[/] {where}: {problem['msg']}", highlight=False)
        raise typer.Exit(2) from exc


def _role(value: str) -> str:
    if value not in ROLES:
        errors.print(f"[bold red]error[/] the role must be one of {', '.join(ROLES)}")
        raise typer.Exit(2)
    return value


def _password(from_stdin: bool, *, confirm: bool) -> str:
    if from_stdin:
        return sys.stdin.readline().rstrip("\r\n")
    return typer.prompt("Password", hide_input=True, confirmation_prompt=confirm)


def _actor() -> str:
    try:
        return f"cli:{getpass.getuser()}"[:64]
    except OSError:
        return "cli"
