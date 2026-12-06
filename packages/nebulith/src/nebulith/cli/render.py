from collections.abc import Callable, Sequence

from rich.console import Console
from rich.table import Table

from nebulith.events import Event, EventType
from nebulith.hardware import (
    GIB,
    Advice,
    AdviceLevel,
    HardwareSnapshot,
    MemoryEstimate,
    ModelProfile,
)
from nebulith.spec import Severity, SpecIssue

_SEVERITY_STYLE = {Severity.ERROR: "bold red", Severity.WARNING: "yellow"}
_ADVICE_STYLE = {AdviceLevel.WARNING: "yellow", AdviceLevel.INFO: "cyan"}


def gib(value: int) -> str:
    return f"{value / GIB:.1f} GiB"


def size(value: int) -> str:
    amount = float(value)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if amount < 1024:
            return f"{amount:.1f} {unit}"
        amount /= 1024
    return f"{amount:.1f} TiB"


def count(value: int) -> str:
    for threshold, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if value >= threshold:
            return f"{value / threshold:.2f}{suffix}"
    return str(value)


def issues(console: Console, items: Sequence[SpecIssue]) -> None:
    for issue in items:
        style = _SEVERITY_STYLE[issue.severity]
        console.print(
            f"[{style}]{issue.severity}[/] [bold]{issue.path or '<root>'}[/]: {issue.message}",
            highlight=False,
        )


def hardware(console: Console, snapshot: HardwareSnapshot) -> None:
    system = Table(title="System", show_header=False, title_justify="left")
    system.add_row("Host", snapshot.hostname)
    system.add_row("OS", f"{snapshot.os} {snapshot.os_version}")
    system.add_row(
        "CPU",
        f"{snapshot.cpu.name} ({snapshot.cpu.physical_cores} cores / "
        f"{snapshot.cpu.logical_cores} threads)",
    )
    system.add_row(
        "Memory",
        f"{gib(snapshot.memory.available_bytes)} free of {gib(snapshot.memory.total_bytes)}",
    )
    for disk in snapshot.disks:
        system.add_row(
            "Disk", f"{disk.path}: {gib(disk.free_bytes)} free of {gib(disk.total_bytes)}"
        )
    if snapshot.gpu_driver_version:
        system.add_row(
            "GPU driver", f"{snapshot.gpu_driver_version} (CUDA {snapshot.cuda_driver_version})"
        )
    console.print(system)

    if not snapshot.gpus:
        console.print("No GPU detected; training runs on CPU.")
        return
    gpus = Table(title="GPUs", title_justify="left")
    for column in ("#", "Name", "Type", "Memory", "Compute"):
        gpus.add_column(column)
    for gpu in snapshot.gpus:
        cc = ".".join(map(str, gpu.compute_capability)) if gpu.compute_capability else "-"
        gpus.add_row(
            str(gpu.index), gpu.name, gpu.accelerator.upper(), gib(gpu.memory_total_bytes), cc
        )
    console.print(gpus)


def estimate(console: Console, result: MemoryEstimate, profile: ModelProfile) -> None:
    table = Table(title="Memory estimate per device", show_header=False, title_justify="left")
    table.add_row("Model", f"{profile.model_type}, {count(result.total_parameters)} parameters")
    share = result.trainable_parameters / result.total_parameters
    table.add_row("Trainable", f"{count(result.trainable_parameters)} ({share:.2%})")
    table.add_row("Weights", gib(result.weights_bytes))
    table.add_row("Gradients", gib(result.gradients_bytes))
    table.add_row("Optimizer", gib(result.optimizer_bytes))
    table.add_row("Activations", gib(result.activations_bytes))
    table.add_row("Overhead", gib(result.overhead_bytes))
    table.add_row("[bold]Peak[/]", f"[bold]{gib(result.per_device_bytes)}[/]")
    if result.cpu_offload_bytes:
        table.add_row("CPU offload", gib(result.cpu_offload_bytes))
    console.print(table)


_METRIC_FIELDS: tuple[tuple[str, str, Callable[[float], str]], ...] = (
    ("loss", "loss", "{:.4f}".format),
    ("train_loss", "train_loss", "{:.4f}".format),
    ("eval_loss", "eval_loss", "{:.4f}".format),
    ("eval_perplexity", "ppl", "{:.2f}".format),
    ("learning_rate", "lr", "{:.2e}".format),
    ("grad_norm", "grad", "{:.3f}".format),
    ("tokens_per_second", "tok/s", "{:,.0f}".format),
    ("gpu_memory_reserved_peak", "gpu", lambda value: gib(int(value))),
)


class RunRenderer:
    def __init__(self, console: Console) -> None:
        self._console = console
        self._max_steps: int | None = None

    def __call__(self, event: Event) -> None:
        data = event.data
        say = self._console.print
        match event.type:
            case EventType.RUN_STARTED:
                say(f"Started on {data.get('device')} (torch {data.get('torch')})", highlight=False)
            case EventType.TRAIN_STARTED:
                self._max_steps = data.get("max_steps")
                say(
                    f"Training {count(data.get('trainable_parameters', 0))} of "
                    f"{count(data.get('total_parameters', 0))} parameters "
                    f"for {self._max_steps} steps",
                    highlight=False,
                )
            case EventType.METRIC:
                say(self._metric_line(event), highlight=False)
            case EventType.CHECKPOINT_SAVED:
                say(f"Checkpoint saved at step {event.step}", style="dim", highlight=False)
            case EventType.ARTIFACT_CREATED:
                say(
                    f"[green]{data.get('kind')}[/] saved to {data.get('path')} "
                    f"({size(int(data.get('bytes', 0)))})",
                    highlight=False,
                )
            case EventType.DIAGNOSIS:
                say(
                    f"[yellow]{data.get('code')}[/] {data.get('message')} "
                    f"{data.get('suggestion', '')}",
                    highlight=False,
                )
            case EventType.RUN_FINISHED:
                say(
                    f"[bold green]Finished[/] at step {data.get('global_step')} "
                    f"in {data.get('runtime_seconds')} s",
                    highlight=False,
                )
            case EventType.RUN_FAILED:
                say(f"[bold red]Failed[/] {data.get('message')}", highlight=False)
            case EventType.RUN_CANCELLED:
                say("[yellow]Cancelled[/]")

    def _metric_line(self, event: Event) -> str:
        total = f"/{self._max_steps}" if self._max_steps else ""
        parts = [f"step {event.step}{total}"]
        for key, label, formatter in _METRIC_FIELDS:
            value = event.data.get(key)
            if isinstance(value, int | float):
                parts.append(f"{label} {formatter(value)}")
        return " | ".join(parts)


def advice(console: Console, items: Sequence[Advice]) -> None:
    if not items:
        console.print("[green]No issues found for this hardware.[/]")
        return
    for item in items:
        style = _ADVICE_STYLE[item.level]
        console.print(f"[{style}]{item.level}[/] {item.message}", highlight=False)
        for path, value in item.changes.items():
            console.print(f"    set {path} = {value}", style="dim", highlight=False)
