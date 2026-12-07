import os
import shutil
from pathlib import Path

from nebulith.common.runs import RunDirectory
from nebulith.protocol import FileScope, RunUsage
from nebulith.spec import TrainingJob

CHECKPOINTS = "checkpoints"
OUTPUT_FOLDERS = (CHECKPOINTS, "artifacts", "tokenizer")


def run_usage(directory: RunDirectory, job: TrainingJob | None) -> RunUsage:
    """Bytes the run folder and a separately configured output folder take on disk."""
    output = directory.output_root(job.output.dir if job else None)
    roots = [directory.root]
    if not _inside(output, directory.root):
        roots.append(output)
    total = files = 0
    for root in roots:
        size, count = _size(root)
        total += size
        files += count
    checkpoint_bytes, _count = _size(output / CHECKPOINTS)
    return RunUsage(bytes=total, files=files, checkpoint_bytes=checkpoint_bytes)


def delete_files(directory: RunDirectory, job: TrainingJob | None, scope: FileScope) -> RunUsage:
    """Removes checkpoints, or every output; the spec, events, logs and provenance stay."""
    output = directory.output_root(job.output.dir if job else None)
    folders = (CHECKPOINTS,) if scope is FileScope.CHECKPOINTS else OUTPUT_FOLDERS
    for name in folders:
        path = output / name
        if path.is_symlink():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)
    return run_usage(directory, job)


def _size(root: Path) -> tuple[int, int]:
    total = count = 0
    if not root.is_dir():
        return total, count
    for folder, _dirs, names in os.walk(root):
        for name in names:
            path = Path(folder) / name
            try:
                if not path.is_symlink():
                    total += path.stat().st_size
                    count += 1
            except OSError:
                continue
    return total, count


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True
