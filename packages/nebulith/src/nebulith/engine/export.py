import gc
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, PreTrainedTokenizerBase, Trainer

from nebulith.engine.models import TORCH_DTYPES, pretrained_source
from nebulith.events import EventSink, EventType
from nebulith.spec.job import TrainingJob
from nebulith.spec.output import AdapterExport, GgufExport, MergedExport


def export_artifacts(
    job: TrainingJob,
    trainer: Trainer,
    tokenizer: PreTrainedTokenizerBase,
    directory: Path,
    events: EventSink,
) -> None:
    primary = trainer.is_world_process_zero()
    kind = "adapter" if job.training.adapter.enabled else "model"
    weights = directory / kind
    trainer.save_model(str(weights))
    if not primary:
        return
    tokenizer.save_pretrained(weights)
    _announce(events, kind, weights)

    for export in job.output.exports:
        match export:
            case AdapterExport():
                pass
            case MergedExport(dtype=dtype):
                merged = directory / "merged"
                _merge(job, weights, merged, TORCH_DTYPES[dtype], tokenizer)
                _announce(events, "merged", merged)
            case GgufExport():
                events.emit(
                    EventType.DIAGNOSIS,
                    {
                        "code": "export_unsupported",
                        "message": "GGUF export is not available in this release.",
                        "suggestion": "Convert the merged model with llama.cpp's "
                        "convert_hf_to_gguf.py.",
                    },
                )


def _merge(
    job: TrainingJob,
    adapter: Path,
    destination: Path,
    dtype: torch.dtype,
    tokenizer: PreTrainedTokenizerBase,
) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    source, kwargs = pretrained_source(job)
    base = AutoModelForCausalLM.from_pretrained(
        source, dtype=dtype, device_map="cpu", use_kernels=job.model.hub_kernels, **kwargs
    )
    merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    merged.save_pretrained(destination)
    tokenizer.save_pretrained(destination)


def _announce(events: EventSink, kind: str, path: Path) -> None:
    size = sum(file.stat().st_size for file in path.rglob("*") if file.is_file())
    events.emit(EventType.ARTIFACT_CREATED, {"kind": kind, "path": str(path), "bytes": size})
