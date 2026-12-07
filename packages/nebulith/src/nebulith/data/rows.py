from collections.abc import Mapping, Sequence
from typing import Any

from nebulith.data.errors import DataError
from nebulith.spec.data import DataSchema

Row = dict[str, Any]
Message = dict[str, Any]

ROLE_ALIASES = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "bot": "assistant",
    "model": "assistant",
    "assistant": "assistant",
    "system": "system",
    "tool": "tool",
}
TRUE_LABELS = frozenset({"true", "1", "yes", "y", "desirable", "good"})
FALSE_LABELS = frozenset({"false", "0", "no", "n", "undesirable", "bad"})


def is_sharegpt(messages: object) -> bool:
    return isinstance(messages, Sequence) and any(
        isinstance(turn, Mapping) and ("from" in turn or "value" in turn) for turn in messages
    )


def normalize_messages(messages: object) -> list[Message]:
    if isinstance(messages, str) or not isinstance(messages, Sequence):
        raise DataError("messages must be a list of turns")
    sharegpt = is_sharegpt(messages)
    turns: list[Message] = []
    for turn in messages:
        if not isinstance(turn, Mapping):
            raise DataError("each turn must be an object with role and content")
        role = turn.get("from" if sharegpt else "role")
        content = turn.get("value" if sharegpt else "content")
        if role is None or (content is None and "tool_calls" not in turn):
            names = "from and value" if sharegpt else "role and content"
            raise DataError(f"each turn needs {names}")
        if not sharegpt:
            turns.append(dict(turn))
            continue
        rest = {key: value for key, value in turn.items() if key not in {"from", "value"}}
        name = str(role)
        turns.append(rest | {"role": ROLE_ALIASES.get(name.lower(), name), "content": content})
    return turns


def instruction_row(row: Row, *, conversational: bool) -> Row:
    prompt = str(row["instruction"])
    if row.get("input"):
        prompt = f"{prompt}\n\n{row['input']}"
    output = str(row["output"])
    if conversational:
        return {
            "prompt": [{"role": "user", "content": prompt}],
            "completion": [{"role": "assistant", "content": output}],
        }
    return {"prompt": prompt, "completion": output}


def prompt_row(row: Row) -> Row:
    """A text prompt as a user turn, so a chat model generates with its template."""
    prompt = row["prompt"]
    if isinstance(prompt, str):
        return {"prompt": [{"role": "user", "content": prompt}]}
    return {"prompt": normalize_messages(prompt)}


def split_last_turn(row: Row) -> Row:
    messages: list[Message] = row["messages"]
    if not messages or messages[-1].get("role") != "assistant":
        raise DataError(
            "completion_only_loss needs each conversation to end with an assistant turn"
        )
    return {"prompt": messages[:-1], "completion": messages[-1:]}


def parse_label(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in TRUE_LABELS:
            return True
        if lowered in FALSE_LABELS:
            return False
    raise DataError(f"label must be true or false, got {value!r}")


def to_trainer_row(
    row: Row, schema: DataSchema, *, conversational: bool, completion_only: bool
) -> Row:
    match schema:
        case DataSchema.INSTRUCTION:
            return instruction_row(row, conversational=conversational)
        case DataSchema.CHAT:
            chat = {"messages": normalize_messages(row["messages"])}
            return split_last_turn(chat) if completion_only else chat
        case DataSchema.UNPAIRED_PREFERENCE:
            return row | {"label": parse_label(row["label"])}
        case DataSchema.PROMPT if conversational:
            return row | prompt_row(row)
        case _:
            return row
