from nebulith.protocol import DatasetDigest, Provenance
from nebulith.spec import TrainingJob
from nebulith.spec.data import DataFormat, DatasetSource
from nebulith.spec.model import HubModel


def pinned_spec(job: TrainingJob, provenance: Provenance) -> TrainingJob:
    """The job with its model commit, Hub dataset commits and local dataset hashes pinned."""
    model = job.model
    recorded = provenance.model
    if isinstance(model, HubModel) and recorded.source == "hf" and recorded.commit:
        model = model.model_copy(update={"revision": recorded.commit})

    digests = {(digest.split, digest.index): digest for digest in provenance.datasets}
    train = [_pin(source, digests.get(("train", i))) for i, source in enumerate(job.data.train)]
    validation = job.data.validation.model_copy(
        update={
            "sources": [
                _pin(source, digests.get(("validation", i)))
                for i, source in enumerate(job.data.validation.sources)
            ]
        }
    )
    data = job.data.model_copy(update={"train": train, "validation": validation})
    return job.model_copy(update={"model": model, "data": data})


def _pin(source: DatasetSource, digest: DatasetDigest | None) -> DatasetSource:
    if digest is None or digest.path != source.path:
        return source
    if source.format is DataFormat.HF:
        return source.model_copy(update={"revision": digest.commit}) if digest.commit else source
    return source.model_copy(update={"sha256": digest.sha256}) if digest.sha256 else source
