from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError
from rich.console import Console

from nebulith.spec import SpecValidationError, dumps_spec, load_spec, read_yaml, resolve_paths
from nebulith.spec.sweep import SweepDocument, SweepError, expand

sweep_app = typer.Typer(
    name="sweep",
    help="Expand hyperparameter sweeps into job specs.",
    no_args_is_help=True,
)
console = Console(stderr=True)


@sweep_app.command("expand")
def expand_command(
    sweep: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Sweep YAML file.")],
    output: Annotated[
        Path, typer.Option("--output", "-o", file_okay=False, help="Folder for the job specs.")
    ],
) -> None:
    """Write one job spec per trial of a grid or random sweep."""
    try:
        document = SweepDocument.model_validate(read_yaml(sweep.read_text(encoding="utf-8")))
        base = (sweep.parent / document.base).resolve()
        job = resolve_paths(load_spec(base), base.parent)
        trials = expand(job, document, name=document.name)
    except (ValidationError, SpecValidationError, SweepError, OSError) as exc:
        console.print(f"[red]{exc}[/]", highlight=False)
        raise typer.Exit(1) from exc
    output.mkdir(parents=True, exist_ok=True)
    for trial in trials:
        path = output / f"{trial.job.metadata.name}.yaml"
        path.write_text(dumps_spec(trial.job), encoding="utf-8", newline="\n")
        values = ", ".join(f"{key}={value}" for key, value in trial.values.items())
        console.print(f"{path.name}  {values}", highlight=False)
    console.print(f"Wrote {len(trials)} specs to {output}", highlight=False)
