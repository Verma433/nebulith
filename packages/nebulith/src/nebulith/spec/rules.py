from collections.abc import Callable, Iterator

from nebulith.spec.checkpointing import ResumeMode
from nebulith.spec.data import SCHEMA_FIELDS, DataFormat, DataSchema, TranscriptionTask
from nebulith.spec.evaluation import ScoreMetric
from nebulith.spec.issues import Severity, SpecIssue
from nebulith.spec.job import TrainingJob
from nebulith.spec.model import ConfigModel, DType, ModelArchitecture
from nebulith.spec.output import (
    AdapterExport,
    ExportSpec,
    GgufExport,
    HubArtifact,
    HubExport,
    MergedExport,
    OllamaExport,
    PluginExport,
    VllmExport,
)
from nebulith.spec.resources import Distribution
from nebulith.spec.training import (
    PAIRED_PREFERENCE_OBJECTIVES,
    RAW_TEXT_OBJECTIVES,
    REINFORCEMENT_OBJECTIVES,
    AdapterType,
    Grpo,
    Precision,
    Rloo,
)

Rule = Callable[[TrainingJob], Iterator[SpecIssue]]
STREAMING_OBJECTIVES = frozenset({"pretrain", "continued_pretrain", "sft"})


def _objective_matches_schema(job: TrainingJob) -> Iterator[SpecIssue]:
    objective = job.training.objective.type
    schema = job.data.dataset_schema
    if objective in RAW_TEXT_OBJECTIVES and schema is not DataSchema.TEXT:
        yield SpecIssue("data.schema", f"{objective} requires the text schema", "schema_mismatch")
    if objective in PAIRED_PREFERENCE_OBJECTIVES and schema is not DataSchema.PREFERENCE:
        yield SpecIssue(
            "data.schema", f"{objective} requires the preference schema", "schema_mismatch"
        )
    if objective == "kto" and schema is not DataSchema.UNPAIRED_PREFERENCE:
        yield SpecIssue(
            "data.schema", "kto requires the unpaired_preference schema", "schema_mismatch"
        )
    if objective == "sft" and schema in {DataSchema.PREFERENCE, DataSchema.UNPAIRED_PREFERENCE}:
        yield SpecIssue(
            "data.schema", "preference data needs a preference objective", "schema_mismatch"
        )
    if objective in REINFORCEMENT_OBJECTIVES and schema is not DataSchema.PROMPT:
        yield SpecIssue("data.schema", f"{objective} requires the prompt schema", "schema_mismatch")
    if schema is DataSchema.PROMPT and objective not in REINFORCEMENT_OBJECTIVES:
        yield SpecIssue(
            "data.schema",
            "prompt data has no completions to learn from; use grpo or rloo",
            "schema_mismatch",
        )
    sources = [*job.data.train, *job.data.validation.sources]
    if schema is not DataSchema.TEXT and any(s.format is DataFormat.DOCUMENTS for s in sources):
        yield SpecIssue(
            "data.schema", "documents give raw text and need the text schema", "schema_mismatch"
        )


def _column_mapping_uses_schema_fields(job: TrainingJob) -> Iterator[SpecIssue]:
    if job.data.dataset_schema is DataSchema.PROMPT:
        return
    allowed = SCHEMA_FIELDS[job.data.dataset_schema]
    for index, source in enumerate(job.data.train):
        for field in sorted(source.columns.keys() - allowed):
            yield SpecIssue(
                f"data.train[{index}].columns.{field}",
                f"not a field of the {job.data.dataset_schema} schema; "
                f"expected one of {', '.join(sorted(allowed))}",
                "unknown_column_mapping",
            )


def _pins_match_source(job: TrainingJob) -> Iterator[SpecIssue]:
    groups = (
        ("data.train", job.data.train),
        ("data.validation.sources", job.data.validation.sources),
    )
    for prefix, sources in groups:
        for index, source in enumerate(sources):
            hub = source.format is DataFormat.HF
            if hub and source.sha256 is not None:
                yield SpecIssue(
                    f"{prefix}[{index}].sha256",
                    "Hub datasets are pinned with revision, not sha256",
                    "invalid_option",
                )
            if not hub and source.revision is not None:
                yield SpecIssue(
                    f"{prefix}[{index}].revision",
                    "revision applies to Hub datasets; pin local files with sha256",
                    "invalid_option",
                )


def _completion_loss_needs_prompts(job: TrainingJob) -> Iterator[SpecIssue]:
    if not job.data.preprocessing.completion_only_loss:
        return
    if job.data.dataset_schema is DataSchema.TEXT:
        yield SpecIssue(
            "data.preprocessing.completion_only_loss",
            "raw text has no completion to isolate",
            "invalid_option",
        )
    if job.data.dataset_schema is DataSchema.TRANSCRIPTION:
        yield SpecIssue(
            "data.preprocessing.completion_only_loss",
            "a transcript is all completion; there is no prompt to leave out",
            "invalid_option",
        )


def _pretraining_starts_from_config(job: TrainingJob) -> Iterator[SpecIssue]:
    from_config = isinstance(job.model, ConfigModel)
    pretraining = job.training.objective.type == "pretrain"
    if pretraining and not from_config and job.training.builtin_engine:
        yield SpecIssue(
            "model.source", "pretrain initializes new weights and needs source: config", "conflict"
        )
    if from_config and not pretraining:
        yield SpecIssue(
            "training.objective",
            "a model built from config has random weights; use the pretrain objective",
            "conflict",
        )
    if from_config and job.training.adapter.enabled:
        yield SpecIssue(
            "training.adapter.type", "pretraining trains all weights; use none", "conflict"
        )
    if from_config and job.tokenizer.path is None and job.tokenizer.train is None:
        yield SpecIssue(
            "tokenizer.path",
            "a model built from config has no tokenizer of its own; set tokenizer.path or "
            "tokenizer.train",
            "missing_dependency",
        )


def _tokenizer_training_builds_a_vocabulary(job: TrainingJob) -> Iterator[SpecIssue]:
    training = job.tokenizer.train
    if training is None:
        return
    if not isinstance(job.model, ConfigModel):
        yield SpecIssue(
            "tokenizer.train",
            "a pretrained model needs the tokenizer it was trained with; train a tokenizer only "
            "for a model built from config",
            "conflict",
        )
        return
    if job.tokenizer.path is not None:
        yield SpecIssue(
            "tokenizer.path", "set either tokenizer.path or tokenizer.train", "conflict"
        )
    config = job.model.config if isinstance(job.model.config, dict) else {}
    vocab_size = (config | job.model.overrides).get("vocab_size")
    if isinstance(vocab_size, int) and vocab_size < training.vocab_size:
        yield SpecIssue(
            "tokenizer.train.vocab_size",
            f"the model config has vocab_size {vocab_size}, fewer than the tokenizer will learn",
            "conflict",
        )


def _seq2seq_trains_on_pairs(job: TrainingJob) -> Iterator[SpecIssue]:
    if job.model.architecture is not ModelArchitecture.SEQ2SEQ:
        return
    if job.training.objective.type != "sft":
        yield SpecIssue("training.objective", "seq2seq models train with sft", "conflict")
    if job.data.dataset_schema not in {DataSchema.PROMPT_COMPLETION, DataSchema.INSTRUCTION}:
        yield SpecIssue(
            "data.schema", "seq2seq models need prompt_completion or instruction data", "conflict"
        )
    if job.data.preprocessing.packing:
        yield SpecIssue(
            "data.preprocessing.packing", "packing applies to causal models only", "conflict"
        )
    for index, export in enumerate(job.output.exports):
        if isinstance(export, GgufExport | OllamaExport | VllmExport):
            yield SpecIssue(
                f"output.exports[{index}].type",
                "seq2seq models export as adapter, merged or hub",
                "conflict",
            )


MEDIA_DATA = {
    ModelArchitecture.VISION: (DataSchema.CHAT, "chat data with an images or videos column"),
    ModelArchitecture.MULTIMODAL: (
        DataSchema.CHAT,
        "chat data with images, audio or videos columns",
    ),
    ModelArchitecture.SPEECH: (DataSchema.TRANSCRIPTION, "transcription data"),
}


def _media_models_fine_tune_pretrained_weights(job: TrainingJob) -> Iterator[SpecIssue]:
    architecture = job.model.architecture
    if architecture not in MEDIA_DATA:
        return
    models = f"{architecture} models"
    if isinstance(job.model, ConfigModel):
        yield SpecIssue(
            "model.source",
            f"{models} start from pretrained weights and their processor; use hf or local",
            "conflict",
        )
    if job.tokenizer.train is not None:
        yield SpecIssue(
            "tokenizer.train", f"{models} keep the tokenizer of their processor", "conflict"
        )
    if job.training.objective.type != "sft":
        yield SpecIssue("training.objective", f"{models} train with sft", "conflict")
    schema, data = MEDIA_DATA[architecture]
    if job.data.dataset_schema is not schema:
        yield SpecIssue("data.schema", f"{models} train on {data}", "conflict")
    if job.data.preprocessing.packing:
        yield SpecIssue(
            "data.preprocessing.packing", f"packing does not apply to {models}", "conflict"
        )
    if job.evaluation.sets or job.evaluation.benchmarks is not None:
        yield SpecIssue(
            "evaluation",
            f"evaluation sets and benchmarks score text-only models; {models} report "
            "validation loss",
            "conflict",
        )
    for index, export in enumerate(job.output.exports):
        if isinstance(export, GgufExport | OllamaExport | VllmExport):
            yield SpecIssue(
                f"output.exports[{index}].type",
                f"{models} export as adapter, merged or hub",
                "conflict",
            )


def _transcripts_train_speech_models(job: TrainingJob) -> Iterator[SpecIssue]:
    speech = job.model.architecture is ModelArchitecture.SPEECH
    if job.data.dataset_schema is DataSchema.TRANSCRIPTION and not speech:
        yield SpecIssue(
            "data.schema",
            "transcription data trains speech models; set model.architecture to speech",
            "conflict",
        )
    settings = job.data.transcription
    if not speech and (
        settings.language is not None or settings.task is not TranscriptionTask.TRANSCRIBE
    ):
        yield SpecIssue(
            "data.transcription", "language and task apply to speech models only", "conflict"
        )


def _reinforcement_samples_whole_groups(job: TrainingJob) -> Iterator[SpecIssue]:
    objective = job.training.objective
    if not isinstance(objective, Grpo | Rloo):
        return
    hp = job.training.hyperparameters
    batch = hp.per_device_batch_size * hp.gradient_accumulation_steps * job.resources.world_size
    if batch % objective.num_generations:
        yield SpecIssue(
            "training.objective.num_generations",
            f"each step samples {batch} completions (batch size x gradient accumulation x "
            f"GPUs), which is not a multiple of num_generations {objective.num_generations}",
            "conflict",
        )
    preprocessing = job.data.preprocessing
    if preprocessing.packing:
        yield SpecIssue(
            "data.preprocessing.packing", "packing does not apply to online RL", "conflict"
        )
    if preprocessing.completion_only_loss:
        yield SpecIssue(
            "data.preprocessing.completion_only_loss",
            "online RL always learns from the generated completions only",
            "unused_section",
        )


def _reward_models_score_sequences(job: TrainingJob) -> Iterator[SpecIssue]:
    if job.training.objective.type != "reward":
        return
    if job.model.architecture is not ModelArchitecture.CAUSAL:
        yield SpecIssue("model.architecture", "reward models are causal models", "conflict")
    if job.evaluation.sets or job.evaluation.benchmarks is not None:
        yield SpecIssue(
            "evaluation",
            "evaluation sets and benchmarks score generated text; reward models report "
            "validation accuracy",
            "conflict",
        )
    for index, export in enumerate(job.output.exports):
        if isinstance(export, GgufExport | OllamaExport | VllmExport):
            yield SpecIssue(
                f"output.exports[{index}].type",
                "reward models export as adapter, merged or hub",
                "conflict",
            )


def _streaming_reads_each_sample_once(job: TrainingJob) -> Iterator[SpecIssue]:
    data = job.data
    for prefix, sources in (
        ("data.train", data.train),
        ("data.validation.sources", data.validation.sources),
    ):
        for index, source in enumerate(sources):
            if source.remote and source.sha256 is not None:
                yield SpecIssue(
                    f"{prefix}[{index}].sha256",
                    "remote files cannot be pinned with sha256; pin an hf:// URL with @revision",
                    "invalid_option",
                )
            if source.remote and source.format is DataFormat.DOCUMENTS:
                yield SpecIssue(
                    f"{prefix}[{index}].format",
                    "documents are read from the compute target",
                    "invalid_option",
                )
            if data.streaming and source.format is DataFormat.DOCUMENTS:
                yield SpecIssue(
                    f"{prefix}[{index}].format", "documents cannot be streamed", "conflict"
                )
    if not data.streaming:
        return
    if job.training.hyperparameters.max_steps is None:
        yield SpecIssue(
            "training.hyperparameters.max_steps",
            "streamed data has no known length; set max_steps",
            "missing_dependency",
        )
    if data.validation.split_ratio is not None:
        yield SpecIssue(
            "data.validation.split_ratio",
            "streamed data cannot be split; give validation sources",
            "conflict",
        )
    if data.preprocessing.deduplicate:
        yield SpecIssue(
            "data.preprocessing.deduplicate",
            "deduplication needs the whole dataset; turn it off when streaming",
            "conflict",
        )
    if job.training.objective.type not in STREAMING_OBJECTIVES:
        yield SpecIssue(
            "data.streaming", "streaming supports pretrain, continued_pretrain and sft", "conflict"
        )


def _quantization_needs_adapter(job: TrainingJob) -> Iterator[SpecIssue]:
    if job.model.quantization.enabled and not job.training.adapter.enabled:
        yield SpecIssue(
            "model.quantization.method",
            "quantized weights cannot be trained directly; enable an adapter (QLoRA)",
            "conflict",
        )


def _precision_matches_dtype(job: TrainingJob) -> Iterator[SpecIssue]:
    if job.training.precision is Precision.FP16 and job.model.dtype is DType.BFLOAT16:
        yield SpecIssue(
            "training.precision",
            "fp16 mixed precision with bfloat16 weights is unsupported; use bf16 or float16",
            "conflict",
        )
    if job.training.precision is Precision.BF16 and job.model.dtype is DType.FLOAT16:
        yield SpecIssue(
            "training.precision",
            "bf16 mixed precision with float16 weights is unsupported; use fp16 or bfloat16",
            "conflict",
        )


def _distribution_matches_resources(job: TrainingJob) -> Iterator[SpecIssue]:
    resources = job.resources
    strategy = resources.distribution
    if strategy is Distribution.NONE and resources.world_size > 1:
        yield SpecIssue(
            "resources.distribution",
            f"{resources.world_size} GPUs requested but distribution is none",
            "conflict",
        )
    if resources.gpus_per_node == 0 and strategy in {Distribution.FSDP, Distribution.DEEPSPEED}:
        yield SpecIssue("resources.distribution", f"{strategy} requires GPUs", "conflict")
    if resources.fsdp is not None and strategy is not Distribution.FSDP:
        yield SpecIssue("resources.fsdp", "set only when distribution is fsdp", "unused_section")
    if resources.deepspeed is not None and strategy is not Distribution.DEEPSPEED:
        yield SpecIssue(
            "resources.deepspeed", "set only when distribution is deepspeed", "unused_section"
        )
    deepspeed = resources.deepspeed
    if deepspeed is not None and deepspeed.offload_parameters and deepspeed.stage != 3:
        yield SpecIssue(
            "resources.deepspeed.offload_parameters", "requires ZeRO stage 3", "conflict"
        )
    if resources.nodes > 1 and resources.target == "local":
        yield SpecIssue("resources.nodes", "the local target has a single node", "conflict")
    elif resources.nodes > 1 and resources.scheduler is None:
        yield SpecIssue(
            "resources.nodes", "more than one node needs resources.scheduler", "missing_dependency"
        )
    scheduler = resources.scheduler
    if (
        scheduler is not None
        and scheduler.type == "kubernetes"
        and resources.environment.type != "container"
    ):
        yield SpecIssue(
            "resources.environment",
            "Kubernetes runs need a container environment naming the image",
            "missing_dependency",
        )
    if job.checkpointing.sharded and resources.effective_distribution is not Distribution.FSDP:
        yield SpecIssue(
            "checkpointing.sharded", "sharded checkpoints apply to FSDP only", "unused_section"
        )


def _evaluation_needs_validation_data(job: TrainingJob) -> Iterator[SpecIssue]:
    has_validation = job.data.validation.enabled
    if job.evaluation.enabled and not has_validation:
        yield SpecIssue(
            "evaluation.strategy",
            "evaluation needs data.validation.split_ratio or data.validation.sources",
            "missing_dependency",
        )
    monitored = [
        ("checkpointing.keep_best.metric", job.checkpointing.keep_best),
        ("early_stopping.metric", job.early_stopping),
    ]
    for path, section in monitored:
        if (
            section is not None
            and section.metric.startswith("eval_")
            and not job.evaluation.enabled
        ):
            yield SpecIssue(path, f"{section.metric} requires evaluation", "missing_dependency")


def _exports_match_adapter(job: TrainingJob) -> Iterator[SpecIssue]:
    for index, export in enumerate(job.output.exports):
        needs_adapter = isinstance(export, AdapterExport | MergedExport)
        if needs_adapter and job.training.adapter.type is AdapterType.NONE:
            yield SpecIssue(
                f"output.exports[{index}].type",
                f"{export.type} export requires an adapter; full fine-tuning saves full weights",
                "conflict",
            )


def _exports_have_what_they_need(job: TrainingJob) -> Iterator[SpecIssue]:
    exports = job.output.exports
    types = [export.type for export in exports]
    keys = [_export_key(export) for export in exports]
    adapter = job.training.adapter.enabled
    for index, export in enumerate(exports):
        location = f"output.exports[{index}]"
        if keys[index] in keys[:index]:
            yield SpecIssue(f"{location}.type", f"{keys[index]} is exported twice", "conflict")
        match export:
            case OllamaExport() if "gguf" not in types:
                yield SpecIssue(
                    f"{location}.type", "ollama export needs a gguf export", "missing_dependency"
                )
            case HubExport(artifact=artifact):
                problem = _hub_artifact_problem(artifact, adapter=adapter, types=types)
                if problem:
                    yield SpecIssue(f"{location}.artifact", problem, "conflict")
            case _:
                pass


def _export_key(export: ExportSpec) -> str:
    return f"plugin {export.plugin}" if isinstance(export, PluginExport) else export.type


def _plugin_references_are_complete(job: TrainingJob) -> Iterator[SpecIssue]:
    groups = (
        ("data.train", job.data.train),
        ("data.validation.sources", job.data.validation.sources),
    )
    for prefix, sources in groups:
        for index, source in enumerate(sources):
            location = f"{prefix}[{index}]"
            plugin = source.format is DataFormat.PLUGIN
            if plugin and source.loader is None:
                yield SpecIssue(
                    f"{location}.loader", "format plugin needs a loader", "missing_dependency"
                )
            if plugin and source.sha256 is not None:
                yield SpecIssue(
                    f"{location}.sha256",
                    "a loader plugin reads its own source; sha256 pins files",
                    "invalid_option",
                )
            if not plugin and (source.loader is not None or source.options):
                yield SpecIssue(
                    f"{location}.loader", "loader and options need format plugin", "unused_section"
                )
    training = job.training
    if training.builtin_engine and training.engine_options:
        yield SpecIssue(
            "training.engine_options",
            "set only for an engine other than transformers",
            "unused_section",
        )


def _plugin_engines_bring_their_own_outputs(job: TrainingJob) -> Iterator[SpecIssue]:
    engine = job.training.engine
    if job.training.builtin_engine:
        return
    for index, export in enumerate(job.output.exports):
        if not isinstance(export, PluginExport):
            yield SpecIssue(
                f"output.exports[{index}].type",
                f"{export.type} exports need the transformers engine; {engine} runs export "
                "through exporter plugins",
                "conflict",
            )
    if job.evaluation.sets or job.evaluation.benchmarks is not None:
        yield SpecIssue(
            "evaluation",
            f"evaluation sets and benchmarks need the transformers engine, not {engine}",
            "conflict",
        )


def _hub_artifact_problem(artifact: HubArtifact, *, adapter: bool, types: list[str]) -> str | None:
    match artifact:
        case HubArtifact.ADAPTER | HubArtifact.MERGED if not adapter:
            return f"{artifact} needs an adapter; full fine-tuning uploads the model"
        case HubArtifact.MODEL if adapter:
            return "adapter runs save an adapter; upload adapter or merged"
        case HubArtifact.GGUF if "gguf" not in types:
            return "uploading gguf needs a gguf export"
        case _:
            return None


def _evaluation_sets_are_consistent(job: TrainingJob) -> Iterator[SpecIssue]:
    names = [item.name for item in job.evaluation.sets]
    for index, item in enumerate(job.evaluation.sets):
        location = f"evaluation.sets[{index}]"
        if item.name in names[:index]:
            yield SpecIssue(f"{location}.name", f"{item.name} is used twice", "conflict")
        uses_regex = ScoreMetric.REGEX in item.metrics
        if uses_regex and item.regex is None:
            yield SpecIssue(
                f"{location}.regex", "the regex metric needs a pattern", "missing_dependency"
            )
        if item.regex is not None and not uses_regex:
            yield SpecIssue(
                f"{location}.regex",
                "the pattern is unused without the regex metric",
                "unused_section",
                Severity.WARNING,
            )


def _benchmark_limit_is_a_count_or_fraction(job: TrainingJob) -> Iterator[SpecIssue]:
    benchmarks = job.evaluation.benchmarks
    limit = benchmarks.limit if benchmarks is not None else None
    if limit is not None and limit > 1 and not limit.is_integer():
        yield SpecIssue(
            "evaluation.benchmarks.limit",
            "a limit above 1 is a number of examples and must be whole",
            "invalid_option",
        )


def _remote_code_warning(job: TrainingJob) -> Iterator[SpecIssue]:
    if job.model.trust_remote_code:
        yield SpecIssue(
            "model.trust_remote_code",
            "the model's own Python code will run on the compute target",
            "remote_code",
            Severity.WARNING,
        )
    if job.model.hub_kernels:
        yield SpecIssue(
            "model.hub_kernels",
            "compiled kernels downloaded from the Hub will run on the compute target",
            "remote_code",
            Severity.WARNING,
        )


def _weights_resume_needs_plain_distribution(job: TrainingJob) -> Iterator[SpecIssue]:
    checkpointing = job.checkpointing
    if checkpointing.resume_mode is not ResumeMode.WEIGHTS:
        return
    if checkpointing.resume_from is None:
        yield SpecIssue(
            "checkpointing.resume_mode",
            "weights mode needs checkpointing.resume_from",
            "missing_dependency",
            Severity.WARNING,
        )
    strategy = job.resources.effective_distribution
    if strategy in {Distribution.FSDP, Distribution.DEEPSPEED}:
        yield SpecIssue(
            "checkpointing.resume_mode",
            f"weights mode is not supported with {strategy}; use full",
            "conflict",
        )


RULES: tuple[Rule, ...] = (
    _objective_matches_schema,
    _column_mapping_uses_schema_fields,
    _pins_match_source,
    _completion_loss_needs_prompts,
    _pretraining_starts_from_config,
    _tokenizer_training_builds_a_vocabulary,
    _seq2seq_trains_on_pairs,
    _media_models_fine_tune_pretrained_weights,
    _transcripts_train_speech_models,
    _reinforcement_samples_whole_groups,
    _reward_models_score_sequences,
    _streaming_reads_each_sample_once,
    _quantization_needs_adapter,
    _precision_matches_dtype,
    _distribution_matches_resources,
    _evaluation_needs_validation_data,
    _exports_match_adapter,
    _exports_have_what_they_need,
    _evaluation_sets_are_consistent,
    _benchmark_limit_is_a_count_or_fraction,
    _remote_code_warning,
    _weights_resume_needs_plain_distribution,
    _plugin_references_are_complete,
    _plugin_engines_bring_their_own_outputs,
)


def check(job: TrainingJob) -> list[SpecIssue]:
    return [issue for rule in RULES for issue in rule(job)]
