import os
import shutil
import time
from collections.abc import Iterable, Iterator, Mapping
from itertools import islice
from pathlib import Path

from tokenizers import (
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
)
from transformers import PreTrainedTokenizerFast

from nebulith.data.sources import row_text
from nebulith.engine.errors import EngineError
from nebulith.spec.model import TokenizerAlgorithm, TokenizerTraining

TOKENIZER_FILE = "tokenizer.json"
WAIT_SECONDS = 6 * 3600


def special_tokens(settings: TokenizerTraining) -> list[str]:
    named = [settings.bos_token, settings.eos_token, settings.pad_token, settings.unk_token]
    return list(dict.fromkeys([*named, *settings.special_tokens]))


def train_tokenizer(
    texts: Iterable[str], settings: TokenizerTraining, destination: Path
) -> PreTrainedTokenizerFast:
    """Learns a vocabulary from texts and saves it as a Transformers tokenizer folder."""
    tokenizer = _untrained(settings)
    read = 0

    def counted() -> Iterator[str]:
        nonlocal read
        for text in islice((text for text in texts if text), settings.max_samples):
            read += 1
            yield text

    tokenizer.train_from_iterator(_batches(counted()), trainer=_trainer(settings))
    if read == 0 or tokenizer.get_vocab_size() <= len(special_tokens(settings)):
        raise EngineError("the training data is too small to learn a tokenizer")
    wrapped = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token=settings.bos_token,
        eos_token=settings.eos_token,
        pad_token=settings.pad_token,
        unk_token=settings.unk_token,
        additional_special_tokens=settings.special_tokens,
    )
    staging = destination.with_name(f"{destination.name}.partial-{os.getpid()}")
    shutil.rmtree(staging, ignore_errors=True)
    wrapped.save_pretrained(staging)
    shutil.rmtree(destination, ignore_errors=True)
    staging.rename(destination)
    return wrapped


def trained_tokenizer(
    rows: Iterable[Mapping[str, object]],
    settings: TokenizerTraining,
    destination: Path,
    *,
    primary: bool,
) -> Path:
    """Trains once per run: the primary process trains, the others wait for its result."""
    if (destination / TOKENIZER_FILE).is_file():
        return destination
    if primary:
        train_tokenizer((row_text(row) for row in rows), settings, destination)
        return destination
    deadline = time.monotonic() + WAIT_SECONDS
    while not (destination / TOKENIZER_FILE).is_file():
        if time.monotonic() > deadline:
            raise EngineError("timed out waiting for the primary process to train the tokenizer")
        time.sleep(2)
    return destination


def _untrained(settings: TokenizerTraining) -> Tokenizer:
    match settings.algorithm:
        case TokenizerAlgorithm.BPE:
            tokenizer = Tokenizer(models.BPE())
            tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tokenizer.decoder = decoders.ByteLevel()
            tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
        case TokenizerAlgorithm.UNIGRAM:
            tokenizer = Tokenizer(models.Unigram())
            tokenizer.normalizer = normalizers.NFKC()
            tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
            tokenizer.decoder = decoders.Metaspace()
        case TokenizerAlgorithm.WORDPIECE:
            tokenizer = Tokenizer(models.WordPiece(unk_token=settings.unk_token))
            tokenizer.normalizer = normalizers.BertNormalizer(lowercase=False)
            tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
            tokenizer.decoder = decoders.WordPiece()
    return tokenizer


def _trainer(settings: TokenizerTraining) -> trainers.Trainer:
    tokens = special_tokens(settings)
    match settings.algorithm:
        case TokenizerAlgorithm.BPE:
            return trainers.BpeTrainer(
                vocab_size=settings.vocab_size,
                min_frequency=settings.min_frequency,
                special_tokens=tokens,
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                show_progress=False,
            )
        case TokenizerAlgorithm.UNIGRAM:
            return trainers.UnigramTrainer(
                vocab_size=settings.vocab_size,
                special_tokens=tokens,
                unk_token=settings.unk_token,
                show_progress=False,
            )
        case TokenizerAlgorithm.WORDPIECE:
            return trainers.WordPieceTrainer(
                vocab_size=settings.vocab_size,
                min_frequency=settings.min_frequency,
                special_tokens=tokens,
                show_progress=False,
            )


def _batches(texts: Iterable[str], size: int = 1000) -> Iterator[list[str]]:
    iterator = iter(texts)
    while batch := list(islice(iterator, size)):
        yield batch
