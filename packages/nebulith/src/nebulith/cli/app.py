import json
import os
import secrets
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from nebulith import __version__
from nebulith.agent.launchers import RUNNER_MODULE, LaunchError, LocalLauncher, LocalRun
from nebulith.cli import render
from nebulith.common.locks import LockHeldError
from nebulith.events import EventType
from nebulith.hardware import (
    ProfileError,
    advise,
    estimate_memory,
    estimate_report,
    load_profile,
    probe,
)
from nebulith.spec import (
    SpecValidationError,
    TrainingJob,
    ValidationResult,
    job_spec_schema,
    read_yaml,
    resolve_paths,
    validate_spec,
)

app = typer.Typer(
    name="nebulith",
    help="Train and fine-tune LLMs on your own data and infrastructure.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
errors = Console(stderr=True)

SpecFile = Annotated[
    Path, typer.Argument(exists=True, dir_okay=False, readable=True, help="Job spec YAML file.")
]
JsonFlag = Annotated[bool, typer.Option("--json", help="Print machine-readable JSON.")]
RunsDir = Annotated[
    Path | None,
    typer.Option("--runs-dir", help="Where run directories live. Default: ~/.nebulith/runs."),
]
Host = Annotated[
    str, typer.Option(help="Interface to bind. Keep loopback unless a tunnel needs otherwise.")
]
ReadyFile = Annotated[
    Path | None,
    typer.Option("--ready-file", help="Write the bound host, port and PID here once listening."),
]
DEFAULT_SERVER_PORT = 8470


def _show_version(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_show_version, is_eager=True, help="Show version."),
    ] = False,
) -> None:
    pass


@app.command()
def validate(spec: SpecFile) -> None:
    """Check a job spec for errors and warnings."""
    result = _validate_file(spec)
    render.issues(console, result.issues)
    if not result.ok:
        raise typer.Exit(1)
    console.print(f"[green]{spec} is valid.[/]", highlight=False)


@app.command()
def schema(
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write to a file instead of stdout.")
    ] = None,
) -> None:
    """Print the job spec JSON Schema."""
    text = json.dumps(job_spec_schema(), indent=2)
    if output is None:
        typer.echo(text)
    else:
        output.write_text(f"{text}\n", encoding="utf-8")


@app.command()
def hw(json_output: JsonFlag = False) -> None:
    """Show the hardware detected on this machine."""
    snapshot = probe()
    if json_output:
        typer.echo(snapshot.model_dump_json(indent=2))
    else:
        render.hardware(console, snapshot)


@app.command()
def estimate(
    spec: SpecFile,
    model_config: Annotated[
        Path | None,
        typer.Option(
            "--model-config",
            exists=True,
            dir_okay=False,
            help="Model config.json to use instead of the one the spec points to.",
        ),
    ] = None,
    json_output: JsonFlag = False,
) -> None:
    """Estimate peak memory for a job spec and suggest changes for this machine."""
    job = _require_valid(spec)
    try:
        profile = load_profile(job.model, model_config)
    except ProfileError as exc:
        errors.print(f"[bold red]error[/] {exc}", highlight=False)
        raise typer.Exit(2) from exc

    hardware = probe()
    if json_output:
        typer.echo(estimate_report(job, profile, hardware).model_dump_json(indent=2))
        return
    render.estimate(console, estimate_memory(job, profile), profile)
    render.advice(console, advise(job, profile, hardware))


@app.command()
def run(
    spec: SpecFile,
    runs_dir: RunsDir = None,
    detach: Annotated[
        bool, typer.Option("--detach", help="Start the run and return without following it.")
    ] = False,
) -> None:
    """Train a model from a job spec on this machine."""
    job = resolve_paths(_require_valid(spec), spec.resolve().parent)
    if job.resources.target != "local":
        errors.print(
            f"[bold red]error[/] target {job.resources.target!r} needs the agent; "
            "the CLI runs only on the local target",
            highlight=False,
        )
        raise typer.Exit(2)
    try:
        local_run = LocalLauncher(runs_dir).submit(job)
    except LaunchError as exc:
        errors.print(f"[bold red]error[/] {exc}", highlight=False)
        raise typer.Exit(2) from exc

    directory = local_run.directory
    console.print(f"Run [bold]{directory.run_id}[/]\n  {directory.root}", highlight=False)
    if detach:
        console.print(f"Runner PID {local_run.process.pid}; logs in {directory.log_file}")
        return
    outcome = _follow(local_run)
    if outcome is not EventType.RUN_FINISHED:
        console.print(f"Logs: {directory.log_file}", highlight=False)
        raise typer.Exit(1)


@app.command()
def serve(  # noqa: PLR0917
    host: Host = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to bind; 0 picks a free one.")] = (
        DEFAULT_SERVER_PORT
    ),
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Database and state. Default: ~/.nebulith/server."),
    ] = None,
    runs_dir: RunsDir = None,
    web_dir: Annotated[
        Path | None,
        typer.Option(
            "--web-dir", file_okay=False, exists=True, help="Serve this web UI build at /."
        ),
    ] = None,
    allow_origin: Annotated[
        list[str] | None,
        typer.Option("--allow-origin", help="Browser origin allowed to call the API (repeatable)."),
    ] = None,
    ready_file: ReadyFile = None,
    parent_pid: Annotated[int | None, typer.Option("--parent-pid", hidden=True)] = None,
) -> None:
    """Run the control plane API with an agent for this machine."""
    with _extra("server"):
        from nebulith.server.service import serve as serve_control_plane  # noqa: PLC0415
        from nebulith.server.settings import TOKEN_ENV, ServerSettings  # noqa: PLC0415

    token = os.environ.get(TOKEN_ENV) or _generated_token(TOKEN_ENV)
    settings = ServerSettings.defaults(
        token,
        data_dir=data_dir,
        runs_root=runs_dir,
        web_dir=web_dir,
        allowed_origins=tuple(allow_origin or ()),
    )

    def started(url: str) -> None:
        where = f"Nebulith UI on {url}" if web_dir else f"Nebulith API on {url}/api/v1"
        errors.print(where, highlight=False)

    serve_control_plane(
        settings,
        host=host,
        port=port,
        ready_file=ready_file,
        parent_pid=parent_pid,
        started=started,
    )


@app.command()
def agent(  # noqa: PLR0917
    runs_dir: RunsDir = None,
    host: Host = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to bind; 0 picks a free one.")] = 0,
    ready_file: ReadyFile = None,
    parent_pid: Annotated[int | None, typer.Option("--parent-pid", hidden=True)] = None,
    runner: Annotated[str, typer.Option("--runner", hidden=True)] = RUNNER_MODULE,
) -> None:
    """Run the agent that launches and tracks training runs on this machine."""
    with _extra("agent"):
        from nebulith.agent.service import serve as serve_agent  # noqa: PLC0415
        from nebulith.common.runs import default_runs_root  # noqa: PLC0415
        from nebulith.protocol import TOKEN_ENV  # noqa: PLC0415

    token = os.environ.get(TOKEN_ENV) or _generated_token(TOKEN_ENV)
    try:
        serve_agent(
            runs_root=runs_dir or default_runs_root(),
            token=token,
            host=host,
            port=port,
            ready_file=ready_file,
            parent_pid=parent_pid,
            runner=runner,
        )
    except LockHeldError as exc:
        errors.print(f"[bold red]error[/] another agent manages these runs: {exc}")
        raise typer.Exit(2) from exc


@contextmanager
def _extra(name: str) -> Generator[None]:
    try:
        yield
    except ModuleNotFoundError as exc:
        errors.print(
            f"[bold red]error[/] {exc.name} is missing; install nebulith[{name}]", highlight=False
        )
        raise typer.Exit(2) from exc


def _generated_token(variable: str) -> str:
    token = secrets.token_urlsafe(32)
    errors.print(f"Access token: {token} (set {variable} to choose one)", highlight=False)
    return token


def _follow(local_run: LocalRun) -> EventType:
    renderer = render.RunRenderer(console)
    outcome = EventType.RUN_FAILED
    try:
        for event in local_run.follow():
            renderer(event)
            outcome = event.type if event.terminal else outcome
    except KeyboardInterrupt:
        console.print("Cancelling...")
        local_run.cancel()
        for event in local_run.follow():
            renderer(event)
            outcome = event.type if event.terminal else outcome
    return outcome


def _validate_file(path: Path) -> ValidationResult:
    try:
        data = read_yaml(path.read_text(encoding="utf-8"))
    except SpecValidationError as exc:
        return ValidationResult(None, exc.issues)
    return validate_spec(data)


def _require_valid(path: Path) -> TrainingJob:
    result = _validate_file(path)
    if result.job is None or not result.ok:
        render.issues(errors, result.issues)
        raise typer.Exit(1)
    return result.job
