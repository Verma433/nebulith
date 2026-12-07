import math
import re
from collections import Counter
from collections.abc import Sequence

from nebulith.spec.evaluation import ScoreMetric

BLEU_ORDER = 4
_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _SPACE.sub(" ", text.strip().lower())


def tokens(text: str) -> list[str]:
    return normalize(text).split()


def exact_match(answer: str, reference: str) -> float:
    return float(normalize(answer) == normalize(reference))


def rouge_l(answer: str, reference: str) -> float:
    candidate, target = tokens(answer), tokens(reference)
    if not candidate or not target:
        return float(candidate == target)
    common = _lcs(candidate, target)
    if common == 0:
        return 0.0
    precision, recall = common / len(candidate), common / len(target)
    return 2 * precision * recall / (precision + recall)


def regex_match(answer: str, pattern: str) -> float:
    return float(re.search(pattern, answer) is not None)


def corpus_bleu(answers: Sequence[str], references: Sequence[str]) -> float:
    """BLEU-4 over the whole set, with add-one smoothing for orders above one."""
    matches = [0] * BLEU_ORDER
    totals = [0] * BLEU_ORDER
    candidate_length = reference_length = 0
    for answer, reference in zip(answers, references, strict=True):
        candidate, target = tokens(answer), tokens(reference)
        candidate_length += len(candidate)
        reference_length += len(target)
        for order in range(1, BLEU_ORDER + 1):
            produced = _ngrams(candidate, order)
            expected = _ngrams(target, order)
            matches[order - 1] += sum((produced & expected).values())
            totals[order - 1] += max(len(candidate) - order + 1, 0)
    if candidate_length == 0 or matches[0] == 0:
        return 0.0
    log_precision = 0.0
    for order in range(BLEU_ORDER):
        smoothing = 1 if order else 0
        log_precision += math.log((matches[order] + smoothing) / (totals[order] + smoothing))
    brevity = (
        1.0
        if candidate_length > reference_length
        else math.exp(1 - reference_length / candidate_length)
    )
    return brevity * math.exp(log_precision / BLEU_ORDER)


def example_scores(
    answer: str, reference: str, metrics: Sequence[ScoreMetric], pattern: str | None
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for metric in metrics:
        match metric:
            case ScoreMetric.EXACT_MATCH:
                scores[metric] = exact_match(answer, reference)
            case ScoreMetric.ROUGE_L:
                scores[metric] = rouge_l(answer, reference)
            case ScoreMetric.REGEX if pattern is not None:
                scores[metric] = regex_match(answer, pattern)
            case _:
                pass
    return scores


def set_scores(
    answers: Sequence[str],
    references: Sequence[str],
    metrics: Sequence[ScoreMetric],
    pattern: str | None,
) -> dict[str, float]:
    if not answers:
        return {}
    per_example = [
        example_scores(answer, reference, metrics, pattern)
        for answer, reference in zip(answers, references, strict=True)
    ]
    scores = {
        metric: sum(scores[metric] for scores in per_example) / len(per_example)
        for metric in per_example[0]
    }
    if ScoreMetric.BLEU in metrics:
        scores[ScoreMetric.BLEU] = corpus_bleu(answers, references)
    return scores


def _ngrams(words: list[str], order: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(words[i : i + order]) for i in range(len(words) - order + 1))


def _lcs(a: list[str], b: list[str]) -> int:
    previous = [0] * (len(b) + 1)
    for word in a:
        current = [0]
        for position, other in enumerate(b, start=1):
            current.append(
                previous[position - 1] + 1
                if word == other
                else max(previous[position], current[position - 1])
            )
        previous = current
    return previous[-1]
