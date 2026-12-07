import copy
from collections.abc import Mapping
from typing import Any

from nebulith.spec.job import TrainingJob


def with_changes(job: TrainingJob, changes: Mapping[str, Any]) -> TrainingJob:
    data: dict[str, Any] = job.model_dump(mode="json", by_alias=True)
    for dotted_path, value in changes.items():
        *parents, leaf = dotted_path.split(".")
        node = data
        for key in parents:
            if not isinstance(node.get(key), dict):
                node[key] = {}
            node = node[key]
        node[leaf] = copy.deepcopy(value)
    return TrainingJob.model_validate(data)
