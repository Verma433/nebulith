"""Reward functions for the arithmetic examples, used by grpo-math-local.yaml."""

import re

NUMBER = re.compile(r"-?\d+")


def _text(completion):
    if isinstance(completion, str):
        return completion
    return "".join(message.get("content", "") for message in completion)


def final_answer(completions, answer, **_):
    """1 when the last number in the completion is the expected answer, 0 otherwise."""
    rewards = []
    for completion, expected in zip(completions, answer):
        numbers = NUMBER.findall(_text(completion))
        rewards.append(1.0 if numbers and numbers[-1] == str(expected) else 0.0)
    return rewards
