import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from nebulith.data import DataError, document_files, extract_text
from nebulith.data.pii import redact_value
from nebulith.data.sources import row_text
from nebulith.spec.data import DataFormat, DatasetSource, PiiKind
from nebulith.spec.model import TokenizerAlgorithm, TokenizerTraining

data_app = typer.Typer(
    name="data",
    help="Prepare training data.",
    no_args_is_help=True,
)
console = Console(stderr=True)


@data_app.command("extract")
def extract(
    source: Annotated[
        Path,
        typer.Argument(exists=True, help="A document, or a folder searched for documents."),
    ],
    output: Annotated[
        Path, typer.Option("--output", "-o", dir_okay=False, help="JSONL file to write.")
    ],
) -> None:
    """Extract text from PDF, DOCX, HTML, Markdown and text files into a JSONL corpus."""
    root = source if source.is_dir() else source.parent
    written = skipped = 0
    try:
        files = document_files(source)
    except DataError as exc:
        console.print(f"[red]{exc}[/]", highlight=False)
        raise typer.Exit(1) from exc
    with output.open("w", encoding="utf-8", newline="\n") as corpus:
        for file in files:
            try:
                text = extract_text(file)
            except DataError as exc:
                console.print(f"[yellow]skipped[/] {exc}", highlight=False)
                skipped += 1
                continue
            if not text:
                skipped += 1
                continue
            record = {"text": text, "source": file.relative_to(root).as_posix()}
            corpus.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    console.print(
        f"Wrote {written} documents to {output}" + (f", skipped {skipped}" if skipped else ""),
        highlight=False,
    )
    if written == 0:
        raise typer.Exit(1)


@data_app.command("train-tokenizer")
def train_tokenizer_command(  # noqa: PLR0917
    sources: Annotated[
        list[str],
        typer.Argument(help="Files, globs, or https:// and hf:// URLs to learn from."),
    ],
    output: Annotated[
        Path, typer.Option("--output", "-o", file_okay=False, help="Folder to write.")
    ],
    data_format: Annotated[
        DataFormat, typer.Option("--format", help="File format of the sources.")
    ] = DataFormat.JSONL,
    algorithm: Annotated[TokenizerAlgorithm, typer.Option(help="Tokenizer model.")] = (
        TokenizerAlgorithm.BPE
    ),
    vocab_size: Annotated[int, typer.Option(min=256, help="Vocabulary size to learn.")] = 32_000,
    min_frequency: Annotated[int, typer.Option(min=1, help="Fewest occurrences to learn.")] = 2,
    max_samples: Annotated[
        int | None, typer.Option(min=1, help="Read at most this many samples.")
    ] = None,
) -> None:
    """Learn a tokenizer from text and save it as a Transformers tokenizer folder."""
    if data_format in {DataFormat.HF, DataFormat.DOCUMENTS}:
        console.print("[red]--format must be a file format such as jsonl or parquet[/]")
        raise typer.Exit(2)
    try:
        from nebulith.engine.data import raw_rows  # noqa: PLC0415
        from nebulith.engine.tokenizer_training import train_tokenizer  # noqa: PLC0415
    except ImportError as exc:
        console.print("[red]training a tokenizer needs the engine: nebulith engine install[/]")
        raise typer.Exit(1) from exc
    settings = TokenizerTraining(
        algorithm=algorithm,
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        max_samples=max_samples,
    )
    try:
        texts = (
            row_text(row)
            for source in sources
            for row in raw_rows(DatasetSource(path=source, format=data_format))
        )
        tokenizer = train_tokenizer(texts, settings, output)
    except (DataError, OSError, ValueError) as exc:
        console.print(f"[red]{exc}[/]", highlight=False)
        raise typer.Exit(1) from exc
    console.print(f"Wrote a {len(tokenizer):,}-token {algorithm} tokenizer to {output}")


@data_app.command("pii")
def pii_command(
    source: Annotated[str, typer.Argument(help="File, glob, or https:// or hf:// URL to scan.")],
    data_format: Annotated[
        DataFormat, typer.Option("--format", help="File format of the source.")
    ] = DataFormat.JSONL,
    redact: Annotated[
        Path | None,
        typer.Option("--redact", dir_okay=False, help="Write a redacted copy here, as JSON Lines."),
    ] = None,
    kinds: Annotated[
        list[PiiKind] | None, typer.Option("--kind", help="Kind to look for (repeatable).")
    ] = None,
    placeholder: Annotated[str, typer.Option(help="Replacement; {kind} is the kind.")] = "[{kind}]",
) -> None:
    """Count personal data in a dataset, and optionally write a redacted copy."""
    if data_format in {DataFormat.HF, DataFormat.DOCUMENTS}:
        console.print("[red]--format must be a file format such as jsonl or parquet[/]")
        raise typer.Exit(2)
    try:
        from nebulith.engine.data import raw_rows  # noqa: PLC0415
    except ImportError as exc:
        console.print("[red]reading datasets needs the engine: nebulith engine install[/]")
        raise typer.Exit(1) from exc
    wanted = kinds or list(PiiKind)
    rows = affected = 0
    totals: dict[str, int] = {}
    output = redact.open("w", encoding="utf-8", newline="\n") if redact else None
    try:
        for row in raw_rows(DatasetSource(path=source, format=data_format)):
            cleaned, found = redact_value(row, wanted, placeholder)
            rows += 1
            affected += bool(found)
            for kind, count in found.items():
                totals[kind] = totals.get(kind, 0) + count
            if output is not None:
                output.write(json.dumps(cleaned, ensure_ascii=False, default=str) + "\n")
    except (DataError, OSError, ValueError) as exc:
        console.print(f"[red]{exc}[/]", highlight=False)
        raise typer.Exit(1) from exc
    finally:
        if output is not None:
            output.close()
    for kind, count in sorted(totals.items()):
        console.print(f"{kind:<12} {count:>8,}", highlight=False)
    console.print(f"{affected:,} of {rows:,} samples contain personal data", highlight=False)
    if redact is not None:
        console.print(f"Wrote the redacted samples to {redact}", highlight=False)
