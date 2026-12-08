from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from nebulith import __version__
from nebulith.protocol import Provenance
from nebulith.spec.data import DataFormat
from nebulith.spec.job import TrainingJob
from nebulith.spec.model import HubModel, ModelArchitecture

CARD_METRICS = ("train_loss", "loss", "eval_loss", "eval_perplexity")


@dataclass(frozen=True, slots=True, kw_only=True)
class CardFacts:
    kind: str
    provenance: Provenance | None = None
    metrics: Mapping[str, float] = field(default_factory=dict[str, float])
    train_rows: int | None = None


def final_metrics(log_history: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """The last logged value of each headline metric, as the trainer recorded them."""
    latest: dict[str, float] = {}
    for entry in log_history:
        for key in CARD_METRICS:
            value = entry.get(key)
            if isinstance(value, int | float):
                latest[key] = round(float(value), 4)
    return latest


def model_card(job: TrainingJob, facts: CardFacts) -> str:
    sections = [
        _front_matter(job, facts),
        f"# {job.metadata.name}\n\n{_origin(job, facts)}",
        _data(job, facts),
        _configuration(job),
        _results(facts.metrics),
        _usage(job, facts.kind),
        _license(job),
    ]
    return "\n\n".join(section for section in sections if section) + "\n"


def _front_matter(job: TrainingJob, facts: CardFacts) -> str:
    lines = ["---"]
    if isinstance(job.model, HubModel):
        lines.append(f"base_model: {job.model.id}")
    lines.append(f"library_name: {'peft' if facts.kind == 'adapter' else 'transformers'}")
    if job.output.license:
        lines.append(f"license: {job.output.license}")
    hub_data = [source.path for source in job.data.train if source.format is DataFormat.HF]
    if hub_data:
        lines.append("datasets:")
        lines.extend(f"  - {name}" for name in hub_data)
    tags = ["nebulith", str(job.training.objective.type), *job.metadata.tags]
    if job.training.adapter.enabled:
        tags.append(str(job.training.adapter.type))
    lines.append("tags:")
    lines.extend(f"  - {tag}" for tag in dict.fromkeys(tags))
    lines.append("---")
    return "\n".join(lines)


def _origin(job: TrainingJob, facts: CardFacts) -> str:
    model = job.model
    commit = facts.provenance.model.commit if facts.provenance else None
    match model:
        case HubModel(id=name):
            pinned = f" at revision `{commit or model.revision}`"
            base = f"[`{name}`](https://huggingface.co/{name}){pinned}"
        case _:
            base = "a local model" if model.source == "local" else "randomly initialized weights"
    what = "Adapter for" if facts.kind == "adapter" else "Trained from"
    return f"{what} {base} with Nebulith {__version__}."


def _data(job: TrainingJob, facts: CardFacts) -> str:
    digests = {
        digest.index: digest
        for digest in (facts.provenance.datasets if facts.provenance else [])
        if digest.split == "train"
    }
    rows = ["| Dataset | Format | SHA-256 or commit |", "| --- | --- | --- |"]
    for index, source in enumerate(job.data.train):
        digest = digests.get(index)
        identity = (digest.sha256 or digest.commit) if digest else None
        name = (
            source.path
            if source.format is DataFormat.HF
            else source.path.replace("\\", "/").rsplit("/", 1)[-1]
        )
        rows.append(f"| {_cell(name)} | {source.format} | {f'`{identity}`' if identity else '—'} |")
    count = f"\n\n{facts.train_rows:,} training examples." if facts.train_rows else ""
    return "## Training data\n\n" + "\n".join(rows) + count


def _configuration(job: TrainingJob) -> str:
    training = job.training
    hyper = training.hyperparameters
    settings: list[tuple[str, str]] = [("Objective", str(training.objective.type))]
    if training.adapter.enabled:
        adapter = training.adapter
        settings.append(("Adapter", f"{adapter.type}, r={adapter.r}, alpha={adapter.alpha}"))
    else:
        settings.append(("Adapter", "none (full fine-tuning)"))
    if job.model.quantization.enabled:
        settings.append(("Quantization", f"{job.model.quantization.bits}-bit"))
    length = f"{hyper.max_steps} steps" if hyper.max_steps else f"{hyper.epochs} epochs"
    settings += [
        ("Length", length),
        ("Learning rate", f"{hyper.learning_rate:g}"),
        (
            "Batch",
            f"{hyper.per_device_batch_size} per device x {hyper.gradient_accumulation_steps} "
            "accumulation steps",
        ),
        ("Sequence length", str(job.data.preprocessing.max_seq_length)),
        ("Seed", str(hyper.seed)),
    ]
    rows = ["| Setting | Value |", "| --- | --- |"]
    rows += [f"| {name} | {_cell(value)} |" for name, value in settings]
    return "## Training configuration\n\n" + "\n".join(rows)


PROCESSOR_CLASSES = {
    ModelArchitecture.VISION: "AutoModelForImageTextToText",
    ModelArchitecture.MULTIMODAL: "AutoModelForMultimodalLM",
    ModelArchitecture.SPEECH: "AutoModelForSpeechSeq2Seq",
}


def _results(metrics: Mapping[str, float]) -> str:
    if not metrics:
        return ""
    rows = ["| Metric | Value |", "| --- | --- |"]
    rows += [f"| {name} | {value:g} |" for name, value in metrics.items()]
    return "## Results\n\n" + "\n".join(rows)


def _usage(job: TrainingJob, kind: str) -> str:
    if job.model.architecture in PROCESSOR_CLASSES:
        return _processor_usage(job, kind, PROCESSOR_CLASSES[job.model.architecture])
    if job.training.objective.type == "reward":
        task = "SequenceClassification"
    elif job.model.architecture is ModelArchitecture.SEQ2SEQ:
        task = "Seq2SeqLM"
    else:
        task = "CausalLM"
    if kind == "adapter" and isinstance(job.model, HubModel):
        code = (
            f"from peft import AutoPeftModelFor{task}\n\n"
            f'model = AutoPeftModelFor{task}.from_pretrained("path/to/this/folder")'
        )
    else:
        code = (
            f"from transformers import AutoModelFor{task}, AutoTokenizer\n\n"
            f'model = AutoModelFor{task}.from_pretrained("path/to/this/folder")\n'
            'tokenizer = AutoTokenizer.from_pretrained("path/to/this/folder")'
        )
    if job.training.objective.type == "reward" and "tokenizer =" in code:
        code += (
            '\n\ninputs = tokenizer("A prompt and its response", return_tensors="pt")\n'
            "score = model(**inputs).logits[0, 0].item()"
        )
    return f"## Usage\n\n```python\n{code}\n```"


def _processor_usage(job: TrainingJob, kind: str, auto: str) -> str:
    lines = [f"from transformers import {auto}, AutoProcessor", ""]
    if kind == "adapter" and isinstance(job.model, HubModel):
        lines = [
            "from peft import PeftModel",
            *lines[:1],
            "",
            f'base = {auto}.from_pretrained("{job.model.id}")',
            'model = PeftModel.from_pretrained(base, "path/to/this/folder")',
        ]
    else:
        lines.append(f'model = {auto}.from_pretrained("path/to/this/folder")')
    lines.append('processor = AutoProcessor.from_pretrained("path/to/this/folder")')
    code = "\n".join(lines)
    return f"## Usage\n\n```python\n{code}\n```"


def _license(job: TrainingJob) -> str:
    if job.output.license:
        return f"## License\n\nReleased under `{job.output.license}`."
    return (
        "## License\n\nNo license was set for this model. As a derivative of its base model, "
        "the base model's license applies; check it before sharing or using the model."
    )


def _cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")
