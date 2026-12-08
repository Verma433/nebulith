import gc
from dataclasses import replace
from pathlib import Path

import torch
from peft import PeftModel
from transformers import PreTrainedTokenizerBase, ProcessorMixin, Trainer

from nebulith.data.weights import torch_dtype
from nebulith.engine.card import CardFacts, model_card
from nebulith.engine.media import apply_transcription, processor_tokenizer
from nebulith.engine.models import head_arguments, model_class, pretrained_source
from nebulith.engine.packaging import (
    PackagingError,
    find_llama_cpp,
    ollama_modelfile,
    ollama_readme,
    push_to_hub,
    to_gguf,
    vllm_readme,
    vllm_script,
)
from nebulith.events import EventSink, EventType
from nebulith.plugins import ExportContext, Exporter, Group, PluginError
from nebulith.plugins import load as load_plugin
from nebulith.spec.job import TrainingJob
from nebulith.spec.model import ModelArchitecture
from nebulith.spec.output import (
    ExportSpec,
    GgufExport,
    HubArtifact,
    HubExport,
    MergedExport,
    OllamaExport,
    PluginExport,
    VllmExport,
)

FULL_WEIGHTS_EXPORTS = frozenset({"merged", "gguf", "ollama", "vllm"})


def export_artifacts(
    job: TrainingJob,
    trainer: Trainer,
    tokenizer: PreTrainedTokenizerBase,
    directory: Path,
    events: EventSink,
    *,
    facts: CardFacts | None = None,
    processor: ProcessorMixin | None = None,
) -> None:
    """Save the weights, then each export in the order they depend on each other (ADR-0017)."""
    processing = processor or tokenizer
    primary = trainer.is_world_process_zero()
    kind = "adapter" if job.training.adapter.enabled else "model"
    weights = directory / kind
    _gather_full_state(trainer)
    trainer.save_model(str(weights))
    if not primary:
        return
    processing.save_pretrained(weights)
    facts = replace(facts or CardFacts(kind=kind), kind=kind)
    _write_card(job, weights, facts)
    _announce(events, kind, weights)

    exports = {export.type: export for export in job.output.exports}
    folders = {kind: weights}
    full = weights if kind == "model" else None
    if full is None and _needs_full_weights(exports):
        merged_export = exports.get("merged")
        dtype = merged_export.dtype if isinstance(merged_export, MergedExport) else job.model.dtype
        full = directory / "merged"
        _merge(job, weights, full, torch_dtype(dtype), processing)
        _write_card(job, full, replace(facts, kind="merged"))
        _announce(events, "merged", full)
        folders["merged"] = full
    name = job.metadata.name
    gguf: Path | None = None
    for export in _ordered(exports):
        try:
            match export:
                case GgufExport() if full is not None:
                    gguf = _gguf(export, full, directory / "gguf", name)
                    folders["gguf"] = gguf.parent
                    _announce(events, "gguf", gguf.parent)
                case OllamaExport() if gguf is not None:
                    folder = _ollama(export, gguf, directory / "ollama", job, tokenizer)
                    _announce(events, "ollama", folder)
                case VllmExport() if full is not None:
                    folder = _vllm(full, directory / "vllm", job)
                    _announce(events, "vllm", folder)
                case HubExport():
                    folder = _hub_folder(export, folders)
                    url = push_to_hub(export, folder, message=f"Upload {name} from Nebulith")
                    events.emit(
                        EventType.ARTIFACT_CREATED,
                        {"kind": "hub", "path": url, "bytes": _size(folder)},
                    )
                case _:
                    pass
        except PackagingError as exc:
            events.emit(
                EventType.DIAGNOSIS,
                {"code": exc.code, "message": exc.message, "suggestion": exc.suggestion},
            )
    run_plugin_exports(job, events, directory, weights=weights, merged=folders.get("merged"))


def run_plugin_exports(
    job: TrainingJob,
    events: EventSink,
    directory: Path,
    *,
    weights: Path | None,
    merged: Path | None,
) -> None:
    """Hands the trained weights to each exporter plugin the spec names, in order."""
    for export in job.output.exports:
        if not isinstance(export, PluginExport):
            continue
        try:
            exporter = load_plugin(Group.EXPORTERS, export.plugin)
            if not isinstance(exporter, Exporter):
                raise PluginError(Group.EXPORTERS, export.plugin, "is not an exporter")
            context = ExportContext(
                job=job,
                options=exporter.parse_options(export.options),
                weights=weights,
                merged=merged,
                directory=directory / export.plugin,
            )
            made = exporter.export(context)
        except Exception as exc:
            events.emit(
                EventType.DIAGNOSIS,
                {
                    "code": "export_failed",
                    "message": f"Exporter plugin {export.plugin} failed: {exc}",
                    "suggestion": "Check the plugin's options; the trained weights are kept.",
                },
            )
            continue
        path = Path(made) if isinstance(made, Path) else None
        events.emit(
            EventType.ARTIFACT_CREATED,
            {
                "kind": export.plugin,
                "path": str(made),
                "bytes": _size(path) if path is not None and path.exists() else 0,
            },
        )


def _needs_full_weights(exports: dict[str, ExportSpec]) -> bool:
    hub = exports.get("hub")
    wants_merged = isinstance(hub, HubExport) and hub.artifact is HubArtifact.MERGED
    return wants_merged or any(name in exports for name in FULL_WEIGHTS_EXPORTS)


def _ordered(exports: dict[str, ExportSpec]) -> list[ExportSpec]:
    return [exports[name] for name in ("gguf", "ollama", "vllm", "hub") if name in exports]


def _gguf(export: GgufExport, weights: Path, folder: Path, name: str) -> Path:
    tool = find_llama_cpp(export.llama_cpp)
    return to_gguf(
        tool, weights, folder / f"{name}-{export.quantization}.gguf", export.quantization
    )


def _ollama(
    export: OllamaExport,
    gguf: Path,
    folder: Path,
    job: TrainingJob,
    tokenizer: PreTrainedTokenizerBase,
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    name = export.name or job.metadata.name
    stops = [str(tokenizer.eos_token)] if tokenizer.eos_token else []
    modelfile = ollama_modelfile(gguf, context=job.data.preprocessing.max_seq_length, stops=stops)
    (folder / "Modelfile").write_text(modelfile, encoding="utf-8", newline="\n")
    (folder / "README.md").write_text(ollama_readme(name), encoding="utf-8", newline="\n")
    return folder


def _vllm(weights: Path, folder: Path, job: TrainingJob) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    name = job.metadata.name
    script = vllm_script(weights, name=name, max_length=job.data.preprocessing.max_seq_length)
    (folder / "serve.sh").write_text(script, encoding="utf-8", newline="\n")
    (folder / "README.md").write_text(vllm_readme(name, weights), encoding="utf-8", newline="\n")
    return folder


def _hub_folder(export: HubExport, folders: dict[str, Path]) -> Path:
    if export.artifact is HubArtifact.AUTO:
        return folders.get("merged") or folders.get("adapter") or folders["model"]
    folder = folders.get(str(export.artifact))
    if folder is None:
        raise PackagingError(
            "hub_push_failed",
            f"Nothing to upload: the {export.artifact} export was not produced.",
            "Fix the earlier export, or upload another artifact.",
        )
    return folder


def _write_card(job: TrainingJob, folder: Path, facts: CardFacts) -> None:
    if job.output.model_card:
        card = model_card(job, facts)
        (folder / "README.md").write_text(card, encoding="utf-8", newline="\n")


def _gather_full_state(trainer: Trainer) -> None:
    """Exports a full model even when FSDP saved its checkpoints sharded."""
    plugin = getattr(trainer.accelerator.state, "fsdp_plugin", None)
    if plugin is not None and "SHARDED" in str(plugin.state_dict_type):
        plugin.set_state_dict_type("FULL_STATE_DICT")


def _merge(
    job: TrainingJob,
    adapter: Path,
    destination: Path,
    dtype: torch.dtype,
    processing: PreTrainedTokenizerBase | ProcessorMixin,
) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    source, kwargs = pretrained_source(job)
    base = model_class(job).from_pretrained(
        source,
        dtype=dtype,
        device_map="cpu",
        use_kernels=job.model.hub_kernels,
        **kwargs,
        **head_arguments(job),
    )
    merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    if job.model.architecture is ModelArchitecture.SPEECH:
        tokenizer = (
            processor_tokenizer(processing)
            if isinstance(processing, ProcessorMixin)
            else processing
        )
        apply_transcription(job.data.transcription, tokenizer, merged.generation_config)
    merged.save_pretrained(destination)
    processing.save_pretrained(destination)


def _announce(events: EventSink, kind: str, path: Path) -> None:
    events.emit(EventType.ARTIFACT_CREATED, {"kind": kind, "path": str(path), "bytes": _size(path)})


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())
