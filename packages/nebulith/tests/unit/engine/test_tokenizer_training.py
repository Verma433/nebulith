import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from nebulith.engine.errors import EngineError
from nebulith.engine.tokenizer_training import special_tokens, train_tokenizer, trained_tokenizer
from nebulith.spec.model import TokenizerAlgorithm, TokenizerTraining

EXAMPLES = Path(__file__).parents[5] / "examples" / "datasets"


def corpus() -> list[str]:
    lines = (EXAMPLES / "tiny-text.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["text"] for line in lines] * 5


@pytest.mark.parametrize("algorithm", list(TokenizerAlgorithm))
def test_every_algorithm_learns_a_loadable_tokenizer(
    tmp_path: Path, algorithm: TokenizerAlgorithm
) -> None:
    settings = TokenizerTraining(algorithm=algorithm, vocab_size=300, min_frequency=1)

    train_tokenizer(corpus(), settings, tmp_path / "tok")
    loaded = AutoTokenizer.from_pretrained(tmp_path / "tok")

    assert 4 < len(loaded) <= 300
    assert (loaded.bos_token, loaded.eos_token, loaded.pad_token) == ("<s>", "</s>", "<pad>")
    text = "the model learns"
    assert loaded.decode(loaded(text)["input_ids"], skip_special_tokens=True).strip() == text
    assert not list(tmp_path.glob("tok.partial-*"))


def test_special_tokens_come_first_and_are_never_split(tmp_path: Path) -> None:
    settings = TokenizerTraining(vocab_size=300, special_tokens=["<|user|>", "<s>"])
    tokenizer = train_tokenizer(corpus(), settings, tmp_path / "tok")

    assert special_tokens(settings) == ["<s>", "</s>", "<pad>", "<unk>", "<|user|>"]
    assert tokenizer.convert_tokens_to_ids(["<s>", "</s>"]) == [0, 1]
    assert tokenizer.tokenize("<|user|>") == ["<|user|>"]


def test_max_samples_limits_what_is_read(tmp_path: Path) -> None:
    read: list[str] = []

    def texts():
        for text in corpus():
            read.append(text)
            yield text

    train_tokenizer(texts(), TokenizerTraining(vocab_size=300, max_samples=3), tmp_path / "t")
    assert len(read) == 3


def test_empty_data_is_refused(tmp_path: Path) -> None:
    with pytest.raises(EngineError, match="too small"):
        train_tokenizer(["", ""], TokenizerTraining(vocab_size=300), tmp_path / "t")


def test_a_trained_tokenizer_is_reused(tmp_path: Path) -> None:
    rows = [{"text": text} for text in corpus()]
    destination = tmp_path / "tok"
    first = trained_tokenizer(rows, TokenizerTraining(vocab_size=300), destination, primary=True)
    stamp = (destination / "tokenizer.json").stat().st_mtime_ns

    again = trained_tokenizer([], TokenizerTraining(vocab_size=300), destination, primary=False)

    assert first == again == destination
    assert (destination / "tokenizer.json").stat().st_mtime_ns == stamp


def test_the_cli_trains_a_tokenizer_from_files(tmp_path: Path) -> None:
    from typer.testing import CliRunner  # noqa: PLC0415

    from nebulith.cli.app import app  # noqa: PLC0415

    source = str(EXAMPLES / "tiny-text.jsonl")
    arguments = ["data", "train-tokenizer", source, "-o", str(tmp_path / "tok")]
    result = CliRunner().invoke(app, [*arguments, "--vocab-size", "300", "--algorithm", "unigram"])

    assert result.exit_code == 0, result.output
    assert AutoTokenizer.from_pretrained(tmp_path / "tok").unk_token == "<unk>"


def test_the_cli_refuses_formats_it_cannot_stream(tmp_path: Path) -> None:
    from typer.testing import CliRunner  # noqa: PLC0415

    from nebulith.cli.app import app  # noqa: PLC0415

    arguments = ["data", "train-tokenizer", "x", "-o", str(tmp_path), "--format", "documents"]
    assert CliRunner().invoke(app, arguments).exit_code == 2
