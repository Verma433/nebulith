import importlib.util
import re
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, cast

from nebulith.data import DataError
from nebulith.engine.errors import EngineError
from nebulith.spec.training import (
    FormatReward,
    LengthReward,
    MatchReward,
    ModelReward,
    PythonReward,
    RewardSpec,
)

RewardFunction = Callable[..., Iterable[float | None]]


def reward_functions(rewards: Sequence[RewardSpec]) -> list[Callable[..., Any] | str]:
    """Reward callables for TRL, or the path of a reward model, in the order of the spec."""
    functions: list[Callable[..., Any] | str] = []
    for index, reward in enumerate(rewards):
        match reward:
            case ModelReward(path=path):
                functions.append(path)
            case PythonReward():
                functions.append(_named(_load_python(reward), f"{index}_{reward.function}"))
            case _:
                functions.append(_named(_builtin(reward), f"{index}_{reward.type}"))
    return functions


def reward_weights(rewards: Sequence[RewardSpec]) -> list[float]:
    return [reward.weight for reward in rewards]


def completion_text(completion: Any) -> str:
    """The generated text, whether the completion is a string or a list of chat messages."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        return "".join(
            str(message.get("content", ""))
            for message in completion  # pyright: ignore[reportUnknownVariableType]
            if isinstance(message, dict)
        )
    return str(completion)


def length_score(text: str, target: int) -> float:
    return -min(abs(len(text.split()) - target) / target, 1.0)


def match_score(text: str, reference: Any, mode: str) -> float:
    expected = completion_text(reference).strip().casefold()
    actual = text.strip().casefold()
    if mode == "exact":
        return float(actual == expected)
    return float(bool(expected) and expected in actual)


def _builtin(reward: RewardSpec) -> RewardFunction:
    match reward:
        case LengthReward(target=target):

            def length(completions: list[Any], **_: Any) -> list[float]:
                return [length_score(completion_text(c), target) for c in completions]

            return length
        case FormatReward(pattern=pattern):
            expression = re.compile(pattern, re.DOTALL)

            def format_(completions: list[Any], **_: Any) -> list[float]:
                return [float(bool(expression.search(completion_text(c)))) for c in completions]

            return format_
        case MatchReward(column=column, mode=mode):

            def match(completions: list[Any], **columns: Any) -> list[float]:
                if column not in columns:
                    raise DataError(
                        f"the match reward reads the {column!r} column, which the dataset lacks"
                    )
                return [
                    match_score(completion_text(c), reference, mode)
                    for c, reference in zip(completions, columns[column], strict=True)
                ]

            return match
        case ModelReward() | PythonReward():
            raise EngineError(f"{reward.type} rewards are not built in")


def _load_python(reward: PythonReward) -> RewardFunction:
    path = Path(reward.path).expanduser()
    if not path.is_file():
        raise EngineError(f"reward file {path} does not exist")
    spec = importlib.util.spec_from_file_location(f"nebulith_reward_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise EngineError(f"cannot load {path} as a Python module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    function = getattr(module, reward.function, None)
    if not callable(function):
        raise EngineError(f"{path} has no function named {reward.function}")
    return cast("RewardFunction", function)


def _named(function: RewardFunction, name: str) -> Callable[..., list[float | None]]:
    def reward(*args: Any, **kwargs: Any) -> list[float | None]:
        return [None if value is None else float(value) for value in function(*args, **kwargs)]

    reward.__name__ = name
    return reward
