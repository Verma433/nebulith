import json
from pathlib import Path
from typing import Any, cast

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from nebulith.engine.errors import DataError
from nebulith.engine.scoring import example_scores, set_scores
from nebulith.events import EventSink, EventType
from nebulith.spec.evaluation import EvaluationSet
from nebulith.spec.job import TrainingJob
from nebulith.spec.resources import Distribution

SHARDED = frozenset({Distribution.FSDP, Distribution.DEEPSPEED})


def run_evaluation_sets(
    job: TrainingJob,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    directory: Path,
    events: EventSink,
    *,
    step: int,
) -> dict[str, float]:
    """Answer each evaluation set with the trained model and report its scores (ADR-0017)."""
    if not job.evaluation.sets:
        return {}
    if job.resources.effective_distribution in SHARDED:
        events.emit(
            EventType.DIAGNOSIS,
            {
                "code": "evaluation_skipped",
                "message": "Evaluation sets do not run with sharded (FSDP or DeepSpeed) training.",
                "suggestion": "Evaluate the exported model in a single-GPU run.",
            },
        )
        return {}
    directory.mkdir(parents=True, exist_ok=True)
    results: dict[str, float] = {}
    for item in job.evaluation.sets:
        examples = read_examples(item)
        prompts = [prompt for prompt, _reference in examples]
        references = [reference for _prompt, reference in examples]
        answers = generate(model, tokenizer, prompts, item)
        _write_answers(directory / f"{item.name}.jsonl", item, examples, answers)
        scores = {
            f"eval_{item.name}_{metric}": round(value, 4)
            for metric, value in set_scores(answers, references, item.metrics, item.regex).items()
        }
        events.emit(
            EventType.METRIC, scores | {f"eval_{item.name}_examples": len(examples)}, step=step
        )
        results.update(scores)
    size = sum(file.stat().st_size for file in directory.glob("*.jsonl"))
    events.emit(
        EventType.ARTIFACT_CREATED, {"kind": "evaluation", "path": str(directory), "bytes": size}
    )
    return results


def read_examples(item: EvaluationSet) -> list[tuple[str, str]]:
    path = Path(item.path)
    if not path.is_file():
        raise DataError(f"evaluation set {item.name}: {path} does not exist")
    examples: list[tuple[str, str]] = []
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            examples.append(_example(item, line, number))
            if item.limit is not None and len(examples) >= item.limit:
                break
    if not examples:
        raise DataError(f"evaluation set {item.name}: {path} has no examples")
    return examples


def generate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    item: EvaluationSet,
) -> list[str]:
    side, tokenizer.padding_side = tokenizer.padding_side, "left"
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    was_training = model.training
    model.eval()
    answers: list[str] = []
    try:
        for start in range(0, len(prompts), item.batch_size):
            texts = [
                _render(tokenizer, prompt) for prompt in prompts[start : start + item.batch_size]
            ]
            batch = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=not tokenizer.chat_template,
            ).to(model.device)
            with torch.inference_mode():
                output = cast("Any", model).generate(
                    **batch,
                    max_new_tokens=item.max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad,
                    use_cache=True,
                )
            encoder_decoder = bool(getattr(model.config, "is_encoder_decoder", False))
            new = output if encoder_decoder else output[:, batch["input_ids"].shape[1] :]
            answers.extend(tokenizer.batch_decode(new, skip_special_tokens=True))
    finally:
        tokenizer.padding_side = side
        model.train(was_training)
    return [answer.strip() for answer in answers]


def _example(item: EvaluationSet, line: str, number: int) -> tuple[str, str]:
    try:
        row: Any = json.loads(line)
    except json.JSONDecodeError as exc:
        raise DataError(f"evaluation set {item.name}, line {number}: invalid JSON") from exc
    if not isinstance(row, dict):
        raise DataError(f"evaluation set {item.name}, line {number}: expected an object")
    values: dict[str, Any] = row  # pyright: ignore[reportUnknownVariableType]
    prompt, reference = values.get(item.prompt_field), values.get(item.reference_field)
    if not isinstance(prompt, str) or not isinstance(reference, str):
        raise DataError(
            f"evaluation set {item.name}, line {number}: needs text fields "
            f"{item.prompt_field} and {item.reference_field}"
        )
    return prompt, reference


def _render(tokenizer: PreTrainedTokenizerBase, prompt: str) -> str:
    if not tokenizer.chat_template:
        return prompt
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    return str(rendered)


def _write_answers(
    path: Path, item: EvaluationSet, examples: list[tuple[str, str]], answers: list[str]
) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for (prompt, reference), answer in zip(examples, answers, strict=True):
            scores = example_scores(answer, reference, item.metrics, item.regex)
            record = {"prompt": prompt, "reference": reference, "answer": answer, "scores": scores}
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
