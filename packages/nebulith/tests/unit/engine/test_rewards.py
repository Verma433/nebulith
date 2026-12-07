from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from nebulith.data import DataError
from nebulith.engine.errors import EngineError
from nebulith.engine.rewards import (
    completion_text,
    length_score,
    match_score,
    reward_functions,
    reward_weights,
)
from nebulith.spec.training import RewardSpec

REWARDS = TypeAdapter(list[RewardSpec])
CHAT_COMPLETIONS = [[{"role": "assistant", "content": "The answer is 4."}]]


def _rewards(*items: dict[str, object]) -> list[RewardSpec]:
    return REWARDS.validate_python(list(items))


def test_completions_are_read_as_text_or_chat_turns() -> None:
    assert completion_text("plain") == "plain"
    assert completion_text(CHAT_COMPLETIONS[0]) == "The answer is 4."


def test_length_rewards_peak_at_the_target_and_bottom_out_at_minus_one() -> None:
    assert length_score("one two three four", 4) == 0
    assert length_score("one two", 4) == -0.5
    assert length_score(" ".join(["word"] * 50), 4) == -1


def test_match_ignores_case_and_spaces() -> None:
    assert match_score("  The answer is FOUR ", "four", "contains") == 1
    assert match_score("four", " Four ", "exact") == 1
    assert match_score("four apples", "four", "exact") == 0
    assert match_score("anything", "", "contains") == 0


def test_built_in_rewards_are_named_and_weighted() -> None:
    specs = _rewards(
        {"type": "length", "target": 4},
        {"type": "format", "pattern": r"answer is \d", "weight": 0.5},
        {"type": "match", "column": "answer", "weight": 2},
        {"type": "model", "path": "/models/reward"},
    )
    length, format_, match, model = reward_functions(specs)

    assert reward_weights(specs) == [1.0, 0.5, 2.0, 1.0]
    assert model == "/models/reward"
    assert callable(length)
    assert callable(format_)
    assert callable(match)
    assert [length.__name__, format_.__name__, match.__name__] == [
        "0_length",
        "1_format",
        "2_match",
    ]
    assert length(completions=CHAT_COMPLETIONS) == [0.0]
    assert format_(completions=CHAT_COMPLETIONS) == [1.0]
    assert match(completions=CHAT_COMPLETIONS, answer=["4."]) == [1.0]


def test_a_match_on_a_missing_column_is_a_data_error() -> None:
    (match,) = reward_functions(_rewards({"type": "match", "column": "solution"}))
    assert callable(match)
    with pytest.raises(DataError, match="solution"):
        match(completions=["4"], answer=["4"])


def test_python_rewards_load_a_function_from_a_file(tmp_path: Path) -> None:
    script = tmp_path / "score.py"
    script.write_text(
        "def shout(completions, **kwargs):\n"
        "    return [1 if c.isupper() else None for c in completions]\n",
        encoding="utf-8",
    )
    (shout,) = reward_functions(
        _rewards({"type": "python", "path": str(script), "function": "shout"})
    )

    assert callable(shout)
    assert shout.__name__ == "0_shout"
    assert shout(completions=["YES", "no"]) == [1.0, None]


def test_python_rewards_report_missing_files_and_functions(tmp_path: Path) -> None:
    with pytest.raises(EngineError, match="does not exist"):
        reward_functions(
            _rewards({"type": "python", "path": str(tmp_path / "x.py"), "function": "f"})
        )
    script = tmp_path / "empty.py"
    script.write_text("VALUE = 1\n", encoding="utf-8")
    with pytest.raises(EngineError, match="no function named f"):
        reward_functions(_rewards({"type": "python", "path": str(script), "function": "f"}))


def test_format_patterns_must_compile() -> None:
    with pytest.raises(ValidationError, match="regular expression"):
        _rewards({"type": "format", "pattern": "(unclosed"})
