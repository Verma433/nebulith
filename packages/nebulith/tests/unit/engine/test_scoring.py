import pytest

from nebulith.engine.scoring import corpus_bleu, exact_match, rouge_l, set_scores
from nebulith.spec.evaluation import ScoreMetric


def test_exact_match_ignores_case_and_spacing() -> None:
    assert exact_match("  Paris\n", "paris") == 1.0
    assert exact_match("Paris, France", "Paris") == 0.0


def test_rouge_l_is_the_f1_of_the_longest_common_subsequence() -> None:
    assert rouge_l("the cat sat on the mat", "the cat sat on the mat") == 1.0
    assert rouge_l("the cat on mat", "the cat sat on the mat") == pytest.approx(0.8)
    assert rouge_l("dog", "cat") == 0.0
    assert rouge_l("", "") == 1.0


def test_bleu_rewards_overlap_and_penalizes_short_answers() -> None:
    reference = ["the quick brown fox jumps over the lazy dog"]
    assert corpus_bleu(reference, reference) == pytest.approx(1.0)
    partial = corpus_bleu(["the quick brown fox jumps over a dog"], reference)
    short = corpus_bleu(["the quick brown"], reference)
    assert 0 < short < partial < 1
    assert corpus_bleu(["nothing alike here"], reference) == 0.0


def test_set_scores_average_per_example_metrics() -> None:
    scores = set_scores(
        ["42", "The answer is 7", "no idea"],
        ["42", "7", "13"],
        [ScoreMetric.EXACT_MATCH, ScoreMetric.REGEX, ScoreMetric.BLEU],
        r"\d+",
    )

    assert scores[ScoreMetric.EXACT_MATCH] == pytest.approx(1 / 3)
    assert scores[ScoreMetric.REGEX] == pytest.approx(2 / 3)
    assert ScoreMetric.BLEU in scores
    assert set_scores([], [], [ScoreMetric.EXACT_MATCH], None) == {}
