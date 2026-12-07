import json
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from nebulith.hardware import probe
from nebulith.protocol import TorchVariant
from nebulith.provision import (
    build_for,
    engine_status,
    find_constraints,
    find_uv,
    install_plan,
    run_install,
)

engine_app = typer.Typer(
    name="engine",
    help="Check or install the training engine (PyTorch and the training libraries).",
    no_args_is_help=True,
)
console = Console()


@engine_app.command("status")
def status(
    json_output: Annotated[
        bool, typer.Option("--json", help="Print machine-readable JSON.")
    ] = False,
) -> None:
    """Show which engine packages are installed and the recommended PyTorch build."""
    report = engine_status(probe())
    if json_output:
        typer.echo(report.model_dump_json(indent=2))
        return
    table = Table(show_header=True, header_style="bold")
    table.add_column("Package")
    table.add_column("Installed")
    for name, version in report.packages.items():
        table.add_row(name, version or "[yellow]missing[/]")
    console.print(table)
    recommended = report.recommended
    console.print(
        f"Recommended PyTorch build: [bold]{recommended.variant}[/] ({recommended.reason})",
        highlight=False,
    )
    console.print("[green]Ready to train.[/]" if report.ready else "Run `nebulith engine install`.")


@engine_app.command("install")
def install(
    torch: Annotated[
        str,
        typer.Option(
            "--torch",
            help="PyTorch build: auto, or one of " + ", ".join(v.value for v in TorchVariant) + ".",
        ),
    ] = "auto",
    wheelhouse: Annotated[
        Path | None,
        typer.Option(
            "--wheelhouse",
            exists=True,
            file_okay=False,
            help="Install offline from a folder of wheels instead of the package indexes.",
        ),
    ] = None,
    constraints: Annotated[
        Path | None,
        typer.Option(
            "--constraints",
            exists=True,
            dir_okay=False,
            help="Constraints file that pins package versions, as shipped with each release.",
        ),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the commands without running them.")
    ] = False,
) -> None:
    """Install PyTorch matched to this machine, then the training libraries."""
    recommended = engine_status(probe()).recommended
    if torch == "auto":
        build = recommended
    else:
        try:
            build = build_for(TorchVariant(torch), "chosen with --torch")
        except ValueError as exc:
            raise typer.BadParameter(f"unknown build {torch}", param_hint="--torch") from exc
    plan = install_plan(
        build,
        python=sys.executable,
        uv=find_uv(),
        wheelhouse=wheelhouse,
        constraints=constraints or find_constraints(),
    )
    if dry_run:
        typer.echo(json.dumps({"build": build.model_dump(mode="json"), "commands": plan}, indent=2))
        return
    console.print(f"Installing PyTorch [bold]{build.variant}[/]: {build.reason}", highlight=False)
    code = run_install(plan, sys.stdout)
    raise typer.Exit(code)
