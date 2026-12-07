import ipaddress
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

API_KEY_ENV = "NEBULITH_MODEL_API_KEY"
DEFAULT_MODEL_PORT = 8000
console = Console(stderr=True)


def serve_model(  # noqa: PLR0917
    path: Annotated[
        Path,
        typer.Argument(
            exists=True, file_okay=False, help="Exported model folder, or a LoRA adapter folder."
        ),
    ],
    host: Annotated[str, typer.Option(help="Interface to bind.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to bind.")] = DEFAULT_MODEL_PORT,
    name: Annotated[
        str | None, typer.Option(help="Model id clients ask for. Default: the folder name.")
    ] = None,
    api_key: Annotated[
        str | None,
        typer.Option(
            "--api-key",
            envvar=API_KEY_ENV,
            help="Bearer key clients must send. Required off loopback.",
        ),
    ] = None,
    device: Annotated[
        str | None, typer.Option(help="cpu, cuda or cuda:N. Default: cuda when available.")
    ] = None,
) -> None:
    """Serve a trained model on an OpenAI-compatible API (/v1/chat/completions)."""
    if not api_key and not is_loopback(host):
        console.print(f"[bold red]error[/] binding {host} needs --api-key or {API_KEY_ENV}")
        raise typer.Exit(2)
    try:
        import uvicorn  # noqa: PLC0415

        from nebulith.playground.openai_api import (  # noqa: PLC0415
            ModelLoadError,
            create_openai_app,
            load_served_model,
        )
    except ModuleNotFoundError as exc:
        console.print(
            f"[bold red]error[/] {exc.name} is missing; install nebulith[engine,agent]",
            highlight=False,
        )
        raise typer.Exit(2) from exc
    console.print(f"Loading {path}", highlight=False)
    try:
        served = load_served_model(path, name=name, device=device)
    except (ModelLoadError, OSError) as exc:
        console.print(f"[bold red]error[/] {exc}", highlight=False)
        raise typer.Exit(1) from exc
    console.print(
        f"Serving {served.name} on http://{host}:{port}/v1"
        + ("" if api_key else " without an API key"),
        highlight=False,
    )
    app = create_openai_app(served, api_key=api_key or None)
    uvicorn.run(app, host=host, port=port, log_level="info", access_log=False)


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
