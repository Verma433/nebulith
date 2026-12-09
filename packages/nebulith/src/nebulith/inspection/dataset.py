import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from nebulith.data import (
    DataError,
    Row,
    detect_schema,
    plan_columns,
    required_fields,
    suggest_columns,
    to_trainer_row,
)
from nebulith.data.pii import count_pii
from nebulith.data.tokenizer import load_tokenizer
from nebulith.inspection.readers import read_sample
from nebulith.protocol.inspection import (
    ColumnProfile,
    DatasetInspection,
    DatasetReport,
    DatasetSample,
    Finding,
    HistogramBin,
    SampleView,
    Segment,
    Severity,
    TokenStats,
)
from nebulith.spec.data import (
    MEDIA_FIELDS,
    SCHEMA_FIELDS,
    DataSchema,
    PiiAction,
    PiiFilter,
    PiiKind,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

EXAMPLE_ROWS = 5
EXAMPLES_PER_COLUMN = 3
EXAMPLE_CHARS = 160
RAW_CHARS = 4000
PREVIEW_CHARS = 20_000
HISTOGRAM_BINS = 24
MAX_SPECIAL_TOKENS = 300
KNOWN_ROLES = frozenset({"system", "user", "assistant", "tool", "developer"})


@dataclass(slots=True)
class _Findings:
    items: dict[str, Finding] = field(default_factory=dict)

    def add(self, severity: Severity, code: str, message: str, row: int | None = None) -> None:
        found = self.items.get(code)
        if found is None:
            found = self.items[code] = Finding(
                severity=severity, code=code, message=message, count=0
            )
        found.count += 1
        if row is not None and len(found.rows) < EXAMPLE_ROWS:
            found.rows.append(row)

    def extend(self, findings: Iterable[Finding]) -> None:
        for finding in findings:
            self.items[finding.code] = finding

    def ordered(self) -> list[Finding]:
        rank = {Severity.ERROR: 0, Severity.WARNING: 1, Severity.INFO: 2}
        return sorted(self.items.values(), key=lambda item: rank[item.severity])


@dataclass(frozen=True, slots=True)
class _Rendered:
    views: list[SampleView]
    texts: list[tuple[str, bool]]


def inspect_dataset(request: DatasetInspection) -> DatasetReport:
    source = request.source
    sample = read_sample(source, request.sample_rows)
    findings = _Findings()
    findings.extend(sample.problems)
    columns = _profile(sample.rows)
    names = [column.name for column in columns]

    schema = request.dataset_schema or detect_schema(names)
    plan = plan_columns(names, source.columns, schema) if schema else None
    suggested: dict[str, str] = {}
    if schema and plan:
        for column in plan.unknown:
            findings.add(
                Severity.ERROR,
                f"unknown_column:{column}",
                f"The mapped column {column} does not exist. "
                f"Available columns: {', '.join(names) or 'none'}.",
            )
        mapped = {column for field, column in source.columns.items() if column in names}
        free = [name for name in names if name not in mapped]
        suggested = {
            field: column
            for field, column in suggest_columns(schema, free).items()
            if field in plan.missing
        }
        for missing in plan.missing:
            hint = suggested.get(missing)
            message = f"The {schema} schema needs a {missing} column. " + (
                f"{hint} looks right: apply the suggested mapping." if hint else "Map one."
            )
            findings.add(Severity.ERROR, f"missing:{missing}", message)
    elif not names:
        findings.add(Severity.ERROR, "empty", "No records were read from this source.")
    else:
        findings.add(
            Severity.ERROR,
            "schema_unknown",
            "The columns do not match a known schema. Choose the schema and map the columns.",
        )

    _personal_data(sample.rows, request.preprocessing.pii, findings)
    tokenizer, tokenizer_error = _tokenizer(request)
    conversational = bool(tokenizer.chat_template) if tokenizer else None
    renamed = _renamed_rows(sample.rows, schema, source.columns, suggested, names)

    samples: list[DatasetSample] = []
    lengths: list[int] = []
    if schema and renamed is not None:
        if schema is DataSchema.CHAT and tokenizer is not None and not tokenizer.chat_template:
            findings.add(
                Severity.ERROR,
                "no_chat_template",
                "The tokenizer has no chat template, so conversations cannot be formatted. "
                "Set tokenizer.chat_template.",
            )
            tokenizer = None
        lengths, samples = _render_rows(
            request,
            schema,
            rows=renamed,
            raw_rows=sample.rows,
            tokenizer=tokenizer,
            findings=findings,
            conversational=bool(conversational),
        )
        _duplicates(renamed, findings, deduplicate=request.preprocessing.deduplicate)
    else:
        samples = [
            DatasetSample(row=index, raw=_display(row), views=[])
            for index, row in enumerate(sample.rows[: request.preview_rows], start=1)
        ]

    tokens = (
        _token_stats(lengths, request.preprocessing.max_seq_length, _tokenizer_name(request))
        if tokenizer is not None and lengths
        else None
    )
    if tokens and tokens.truncated:
        share = tokens.truncated / tokens.count
        findings.add(
            Severity.WARNING,
            "truncated",
            f"{tokens.truncated} of {tokens.count} records ({share:.0%}) are longer than "
            f"max_seq_length {tokens.max_seq_length} and will be cut.",
        )
        findings.items["truncated"].count = tokens.truncated

    return DatasetReport(
        path=source.path,
        format=source.format,
        files=sample.files,
        size_bytes=sample.size_bytes,
        rows_scanned=len(sample.rows),
        complete=sample.complete,
        total_rows=sample.total_rows,
        estimated_rows=sample.estimated_rows,
        columns=columns,
        schema=schema,
        schema_detected=request.dataset_schema is None and schema is not None,
        columns_used=_columns_used(schema, source.columns, names),
        suggested_columns=suggested,
        conversational=conversational,
        tokens=tokens,
        tokenizer_error=tokenizer_error,
        special_tokens=_special_tokens(tokenizer),
        samples=samples,
        findings=findings.ordered(),
    )


def _profile(rows: Sequence[Row]) -> list[ColumnProfile]:
    names: dict[str, None] = {}
    for row in rows:
        names.update(dict.fromkeys(row))
    profiles = []
    for name in names:
        types: Counter[str] = Counter()
        empty = 0
        examples: list[str] = []
        for row in rows:
            value = row.get(name)
            types[_type_name(value)] += 1
            if _is_empty(value):
                empty += 1
            elif len(examples) < EXAMPLES_PER_COLUMN:
                examples.append(
                    _clip(value if isinstance(value, str) else _json(value), EXAMPLE_CHARS)
                )
        profiles.append(
            ColumnProfile(
                name=name,
                types=[kind for kind, _ in types.most_common()],
                empty=empty,
                examples=examples,
            )
        )
    return profiles


def _renamed_rows(
    rows: Sequence[Row],
    schema: DataSchema | None,
    explicit: dict[str, str],
    suggested: dict[str, str],
    names: Sequence[str],
) -> list[Row] | None:
    if schema is None:
        return None
    mapping = {field: column for field, column in explicit.items() if column in names} | suggested
    plan = plan_columns(names, mapping, schema)
    if plan.missing:
        return None
    wanted = SCHEMA_FIELDS[schema]
    renamed = []
    for row in rows:
        moved = {plan.renames.get(key, key): value for key, value in row.items()}
        renamed.append({key: value for key, value in moved.items() if key in wanted})
    return renamed


def _columns_used(
    schema: DataSchema | None, explicit: dict[str, str], names: Sequence[str]
) -> dict[str, str]:
    if schema is None:
        return {}
    used = {field: column for field, column in explicit.items() if column in names}
    for key in SCHEMA_FIELDS[schema]:
        if key not in used and key in names:
            used[key] = key
    return used


def _tokenizer(request: DatasetInspection) -> tuple["PreTrainedTokenizerBase | None", str | None]:
    if request.model is None and not request.tokenizer.path:
        return None, "Choose a model to see token counts and the formatted samples."
    try:
        tokenizer = load_tokenizer(
            request.model,
            request.tokenizer,
            truncation_side=request.preprocessing.truncation_side,
        )
    except DataError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"The tokenizer could not be loaded: {exc}"
    return tokenizer, None


def _tokenizer_name(request: DatasetInspection) -> str:
    if request.tokenizer.path:
        return request.tokenizer.path
    model = request.model
    return getattr(model, "id", None) or getattr(model, "path", None) or "tokenizer"


def _render_rows(
    request: DatasetInspection,
    schema: DataSchema,
    *,
    rows: Sequence[Row],
    raw_rows: Sequence[Row],
    tokenizer: "PreTrainedTokenizerBase | None",
    findings: _Findings,
    conversational: bool,
) -> tuple[list[int], list[DatasetSample]]:
    completion_only = request.preprocessing.completion_only_loss and schema is not DataSchema.TEXT
    samples: list[DatasetSample] = []
    texts: list[tuple[int, str, bool]] = []
    for index, row in enumerate(rows, start=1):
        if not _valid(row, schema, index, findings):
            continue
        try:
            prepared = to_trainer_row(
                row, schema, conversational=conversational, completion_only=completion_only
            )
            rendered = _render(prepared, schema, tokenizer, completion_only=completion_only)
        except DataError as exc:
            findings.add(Severity.ERROR, f"invalid:{exc}", f"Invalid records: {exc}", index)
            continue
        except Exception as exc:
            findings.add(
                Severity.ERROR, "template_error", f"The chat template failed: {exc}", index
            )
            continue
        texts.extend((index, text, templated) for text, templated in rendered.texts)
        if len(samples) < request.preview_rows:
            samples.append(
                DatasetSample(row=index, raw=_display(raw_rows[index - 1]), views=rendered.views)
            )

    if tokenizer is None or not texts:
        return [], samples
    per_row: dict[int, list[int]] = {}
    for (index, _, _), count in zip(texts, _count_tokens(tokenizer, texts), strict=True):
        per_row.setdefault(index, []).append(count)
    limit = request.preprocessing.max_seq_length
    for sample in samples:
        for view, count in zip(sample.views, per_row.get(sample.row, []), strict=True):
            view.tokens = count
            view.truncated = count > limit
    return [max(counts) for counts in per_row.values()], samples


def _valid(row: Row, schema: DataSchema, index: int, findings: _Findings) -> bool:
    ok = True
    for name in sorted(required_fields(schema) - {"label"}):
        value = row.get(name)
        if name == "messages" and not isinstance(value, list):
            findings.add(
                Severity.ERROR,
                "messages_type",
                "Records whose messages are not a list of turns",
                index,
            )
            ok = False
        elif name in MEDIA_FIELDS and isinstance(value, dict):
            continue
        elif name in MEDIA_FIELDS and isinstance(value, list):
            findings.add(
                Severity.ERROR,
                f"list:{name}",
                f"Records with a list of {name}; each record needs one recording",
                index,
            )
            ok = False
        elif isinstance(value, list):
            if not value:
                findings.add(
                    Severity.ERROR, f"empty:{name}", f"Records with an empty {name} list", index
                )
                ok = False
        elif not isinstance(value, str):
            findings.add(
                Severity.ERROR,
                f"type:{name}",
                f"Records whose {name} is not text ({_type_name(value)})",
                index,
            )
            ok = False
        elif not value.strip():
            findings.add(
                Severity.WARNING,
                f"empty:{name}",
                f"Records with an empty {name}; they add no training signal",
                index,
            )
    if schema is DataSchema.CHAT and isinstance(row.get("messages"), list):
        roles = [
            turn.get("role", turn.get("from")) for turn in row["messages"] if isinstance(turn, dict)
        ]
        unknown = {str(role) for role in roles} - KNOWN_ROLES - {"human", "gpt"}
        if unknown:
            findings.add(
                Severity.WARNING,
                "unknown_role",
                f"Turns with roles the chat template may not handle: {', '.join(sorted(unknown))}",
                index,
            )
    if schema is DataSchema.PREFERENCE and row.get("chosen") == row.get("rejected"):
        findings.add(
            Severity.WARNING,
            "identical_pair",
            "Records whose chosen and rejected are identical",
            index,
        )
    return ok


def _render(
    row: Row,
    schema: DataSchema,
    tokenizer: "PreTrainedTokenizerBase | None",
    *,
    completion_only: bool,
) -> _Rendered:
    eos_token = tokenizer.eos_token if tokenizer else None
    eos = eos_token if isinstance(eos_token, str) else ""

    def template(messages: list[dict[str, Any]], *, generation: bool = False) -> str:
        if tokenizer is None:
            raise DataError("a tokenizer is needed to format conversations")
        return str(
            tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=generation
            )
        )

    def with_eos(text: str) -> str:
        return text if not eos or text.endswith(eos) else text + eos

    def continuation(prompt: Any, completion: Any, *, sft: bool) -> tuple[str, str, bool]:
        if isinstance(prompt, list):
            head = template(prompt, generation=True)
            full = template([*prompt, *completion])
            templated = True
        else:
            head, full, templated = str(prompt), str(prompt) + str(completion), False
            if sft:
                full = with_eos(full)
        return head, full, templated

    def split(head: str, full: str, *, prompt_trained: bool) -> list[Segment]:
        if full.startswith(head) and head:
            return [
                Segment(text=head, trained=prompt_trained),
                Segment(text=full[len(head) :], trained=True),
            ]
        return [Segment(text=full, trained=True)]

    if "messages" in row:
        text = template(row["messages"])
        return _Rendered(
            [_view("Training sequence", [Segment(text=text, trained=True)])], [(text, True)]
        )
    if "text" in row:
        text = with_eos(str(row["text"]))
        return _Rendered(
            [_view("Training sequence", [Segment(text=text, trained=True)])], [(text, False)]
        )
    if schema is DataSchema.PROMPT:
        prompt = row["prompt"]
        head = template(prompt, generation=True) if isinstance(prompt, list) else str(prompt)
        return _Rendered(
            [_view("Prompt", [Segment(text=head, trained=False)])],
            [(head, isinstance(prompt, list))],
        )
    if "chosen" in row:
        views, texts = [], []
        for label, key in (("Chosen", "chosen"), ("Rejected", "rejected")):
            head, full, templated = continuation(row["prompt"], row[key], sft=False)
            views.append(_view(label, split(head, full, prompt_trained=False)))
            texts.append((full, templated))
        return _Rendered(views, texts)
    head, full, templated = continuation(
        row["prompt"], row["completion"], sft=schema is not DataSchema.UNPAIRED_PREFERENCE
    )
    if schema is DataSchema.UNPAIRED_PREFERENCE:
        label = "Desirable completion" if row["label"] else "Undesirable completion"
        return _Rendered(
            [_view(label, split(head, full, prompt_trained=False))], [(full, templated)]
        )
    return _Rendered(
        [_view("Training sequence", split(head, full, prompt_trained=not completion_only))],
        [(full, templated)],
    )


def _view(label: str, segments: list[Segment]) -> SampleView:
    clipped = False
    budget = PREVIEW_CHARS
    kept: list[Segment] = []
    for segment in segments:
        if budget <= 0:
            clipped = True
            break
        if len(segment.text) > budget:
            kept.append(segment.model_copy(update={"text": segment.text[:budget]}))
            clipped = True
            budget = 0
            continue
        kept.append(segment)
        budget -= len(segment.text)
    return SampleView(label=label, segments=kept, clipped=clipped)


def _count_tokens(
    tokenizer: "PreTrainedTokenizerBase", texts: Sequence[tuple[int, str, bool]]
) -> list[int]:
    counts = [0] * len(texts)
    for templated in (True, False):
        positions = [i for i, (_, _, flag) in enumerate(texts) if flag is templated]
        if not positions:
            continue
        encoded = tokenizer([texts[i][1] for i in positions], add_special_tokens=not templated)[
            "input_ids"
        ]
        for position, ids in zip(positions, encoded, strict=True):
            counts[position] = len(ids)
    return counts


def _token_stats(lengths: list[int], max_seq_length: int, name: str) -> TokenStats:
    ordered = sorted(lengths)

    def percentile(fraction: float) -> int:
        return ordered[min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1)]

    lower, span = ordered[0], ordered[-1] - ordered[0] + 1
    width = max(1, math.ceil(span / HISTOGRAM_BINS))
    bins = [0] * math.ceil(span / width)
    for length in ordered:
        bins[(length - lower) // width] += 1
    return TokenStats(
        tokenizer=name,
        max_seq_length=max_seq_length,
        count=len(ordered),
        total=sum(ordered),
        min=ordered[0],
        max=ordered[-1],
        mean=sum(ordered) / len(ordered),
        p50=percentile(0.5),
        p90=percentile(0.9),
        p99=percentile(0.99),
        truncated=sum(1 for length in ordered if length > max_seq_length),
        histogram=[
            HistogramBin(start=lower + i * width, end=lower + (i + 1) * width, count=count)
            for i, count in enumerate(bins)
        ],
    )


def _duplicates(rows: Sequence[Row], findings: _Findings, *, deduplicate: bool) -> None:
    seen: set[str] = set()
    for index, row in enumerate(rows, start=1):
        key = hashlib.sha256(_json(row).encode()).hexdigest()
        if key in seen:
            findings.add(
                Severity.INFO if deduplicate else Severity.WARNING,
                "duplicate",
                "Exact duplicate records"
                + (
                    ", removed by deduplicate"
                    if deduplicate
                    else "; enable deduplicate to drop them"
                ),
                index,
            )
        seen.add(key)


def _personal_data(rows: Sequence[Row], settings: PiiFilter | None, findings: _Findings) -> None:
    affected, totals = count_pii(rows, settings.kinds if settings else list(PiiKind))
    if not affected:
        return
    found = ", ".join(f"{count} {kind}" for kind, count in sorted(totals.items()))
    message = f"Records contain personal data ({found} in this sample)"
    if settings is not None and settings.action is PiiAction.REDACT:
        findings.add(Severity.INFO, "pii", f"{message}; it is redacted before training.")
    else:
        findings.add(
            Severity.WARNING,
            "pii",
            f"{message}. Set data.preprocessing.pii to redact it before training.",
        )
    findings.items["pii"].count = affected


def _special_tokens(tokenizer: "PreTrainedTokenizerBase | None") -> list[str]:
    if tokenizer is None:
        return []
    tokens = set(tokenizer.all_special_tokens)
    tokens.update(str(token) for token in tokenizer.added_tokens_decoder.values() if token.special)
    return sorted(token for token in tokens if token)[:MAX_SPECIAL_TOKENS]


def _type_name(value: object) -> str:
    match value:
        case None:
            return "null"
        case bool():
            return "boolean"
        case int():
            return "integer"
        case float():
            return "number"
        case str():
            return "string"
        case list() | tuple():
            return "list"
        case dict():
            return "object"
        case _:
            return type(value).__name__


def _is_empty(value: object) -> bool:
    return value is None or (isinstance(value, str | list | dict) and not value)


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _display(value: Any) -> Any:
    match value:
        case str():
            return _clip(value, RAW_CHARS)
        case bytes():
            return f"<{len(value)} bytes>"
        case None | bool() | int():
            return value
        case float():
            return value if math.isfinite(value) else str(value)
        case dict():
            return {str(key): _display(item) for key, item in value.items()}
        case list() | tuple():
            return [_display(item) for item in value]
        case _:
            return str(value)
