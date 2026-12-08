"""Tiny speech, audio and video models with processors, built offline for tests."""

from pathlib import Path
from typing import Any

EXAMPLE_DATASETS = Path(__file__).parents[4] / "examples" / "datasets"

TEMPLATE = (
    "{% for message in messages %}{{ message['role'] }}: "
    "{% if message['content'] is string %}{{ message['content'] }}{% else %}"
    "{% for part in message['content'] %}"
    "{% if part['type'] == 'audio' %}<|audio_bos|><|AUDIO|><|audio_eos|>"
    "{% elif part['type'] == 'video' %}<|vision_start|><|video_pad|><|vision_end|>"
    "{% elif part['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
    "{% else %}{{ part['text'] }}{% endif %}{% endfor %}{% endif %}\n{% endfor %}"
    "{% if add_generation_prompt %}assistant: {% endif %}"
)
SPECIAL_TOKENS = [
    "[UNK]",
    "[PAD]",
    "</s>",
    "<|startoftranscript|>",
    "<|AUDIO|>",
    "<|audio_bos|>",
    "<|audio_eos|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|video_pad|>",
    "<|image_pad|>",
]
WORDS = (
    "user assistant system : what do you hear i a low high middle tone rising chirp "
    "happens in this clip the screen fades to red blue ."
)


def media_tokenizer() -> Any:
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers  # noqa: PLC0415
    from transformers import PreTrainedTokenizerFast  # noqa: PLC0415

    words = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    words.train_from_iterator([WORDS], trainers.WordLevelTrainer(special_tokens=SPECIAL_TOKENS))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=words,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="</s>",
        bos_token="<|startoftranscript|>",
    )
    tokenizer.chat_template = TEMPLATE
    return tokenizer


def _text_config(vocab_size: int, **extra: Any) -> dict[str, Any]:
    return {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "vocab_size": vocab_size,
        **extra,
    }


def qwen2_audio_processor() -> Any:
    from transformers import Qwen2AudioProcessor, WhisperFeatureExtractor  # noqa: PLC0415

    return Qwen2AudioProcessor(
        feature_extractor=WhisperFeatureExtractor(feature_size=128),
        tokenizer=media_tokenizer(),
        chat_template=TEMPLATE,
    )


def tiny_qwen2_audio(directory: Path) -> Path:
    from transformers import Qwen2AudioConfig, Qwen2AudioForConditionalGeneration  # noqa: PLC0415

    processor = qwen2_audio_processor()
    tokenizer = processor.tokenizer
    config = Qwen2AudioConfig(
        audio_config={
            "d_model": 32,
            "encoder_layers": 1,
            "encoder_attention_heads": 2,
            "encoder_ffn_dim": 64,
            "num_mel_bins": 128,
        },
        text_config=_text_config(len(tokenizer), model_type="qwen2"),
        audio_token_index=tokenizer.convert_tokens_to_ids("<|AUDIO|>"),
    )
    Qwen2AudioForConditionalGeneration(config).save_pretrained(directory)
    processor.save_pretrained(directory)
    return directory


def qwen2_vl_processor() -> Any:
    from transformers import (  # noqa: PLC0415
        Qwen2VLImageProcessor,
        Qwen2VLProcessor,
        Qwen2VLVideoProcessor,
    )

    smallest, largest = 28 * 28, 56 * 56
    return Qwen2VLProcessor(
        image_processor=Qwen2VLImageProcessor(min_pixels=smallest, max_pixels=largest),
        video_processor=Qwen2VLVideoProcessor(min_pixels=smallest, max_pixels=largest),
        tokenizer=media_tokenizer(),
        chat_template=TEMPLATE,
    )


def tiny_qwen2_vl(directory: Path) -> Path:
    from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration  # noqa: PLC0415

    processor = qwen2_vl_processor()
    tokenizer = processor.tokenizer
    config = Qwen2VLConfig(
        vision_config={
            "depth": 1,
            "embed_dim": 32,
            "num_heads": 2,
            "hidden_size": 32,
            "mlp_ratio": 2,
        },
        text_config=_text_config(
            len(tokenizer), rope_scaling={"type": "mrope", "mrope_section": [4, 2, 2]}
        ),
        image_token_id=tokenizer.convert_tokens_to_ids("<|image_pad|>"),
        video_token_id=tokenizer.convert_tokens_to_ids("<|video_pad|>"),
        vision_start_token_id=tokenizer.convert_tokens_to_ids("<|vision_start|>"),
        vision_end_token_id=tokenizer.convert_tokens_to_ids("<|vision_end|>"),
    )
    Qwen2VLForConditionalGeneration(config).save_pretrained(directory)
    processor.save_pretrained(directory)
    return directory


def whisper_processor() -> Any:
    from transformers import WhisperFeatureExtractor, WhisperProcessor  # noqa: PLC0415

    return WhisperProcessor(
        feature_extractor=WhisperFeatureExtractor(feature_size=80), tokenizer=media_tokenizer()
    )


def tiny_whisper(directory: Path) -> Path:
    from transformers import WhisperConfig, WhisperForConditionalGeneration  # noqa: PLC0415

    processor = whisper_processor()
    tokenizer = processor.tokenizer
    start = tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    config = WhisperConfig(
        vocab_size=len(tokenizer),
        d_model=32,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        num_mel_bins=80,
        max_target_positions=64,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=start,
        decoder_start_token_id=start,
    )
    WhisperForConditionalGeneration(config).save_pretrained(directory)
    processor.save_pretrained(directory)
    return directory
