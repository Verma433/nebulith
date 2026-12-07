import glob
import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from nebulith.data.errors import DataError

FINGERPRINT_CONTENT_LIMIT = 16 * 1024 * 1024


class DatasetChangedError(DataError):
    pass


@dataclass(frozen=True, slots=True)
class Digest:
    sha256: str
    bytes: int
    files: int


def dataset_digest(path: str) -> Digest | None:
    """A file's SHA-256, or the SHA-256 of a sha256sum-style manifest of a directory or glob."""
    single = Path(path).expanduser()
    if single.is_file():
        return Digest(file_sha256(single), single.stat().st_size, 1)
    root, files = _matches(path)
    if not files:
        return None
    lines = [f"{file_sha256(file)}  {_relative(file, root)}\n" for file in files]
    return _manifest(lines, files)


def directory_fingerprint(directory: Path) -> Digest:
    """Identifies a model directory from file paths and sizes plus the content of small files."""
    files = sorted(_visible_files(directory), key=lambda file: _relative(file, directory))
    lines = [f"{_content_or_size(file)}  {_relative(file, directory)}\n" for file in files]
    return _manifest(lines, files)


def verify(path: str, expected: str) -> Digest:
    digest = dataset_digest(path)
    if digest is None:
        raise DatasetChangedError(f"{path} has a pinned sha256 but no files were found")
    if digest.sha256 != expected:
        raise DatasetChangedError(
            f"{path} changed: its sha256 is {digest.sha256}, the spec pins {expected}"
        )
    return digest


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _matches(path: str) -> tuple[Path, list[Path]]:
    candidate = Path(path).expanduser()
    if candidate.is_dir():
        return candidate, sorted(_visible_files(candidate), key=lambda f: _relative(f, candidate))
    matched = [Path(item) for item in glob.glob(str(candidate), recursive=True)]  # noqa: PTH207
    files = [item for item in matched if item.is_file()]
    if not files:
        return candidate.parent, []
    root = _common_parent(files)
    return root, sorted(files, key=lambda file: _relative(file, root))


def _visible_files(directory: Path) -> Iterable[Path]:
    for item in directory.rglob("*"):
        relative = item.relative_to(directory)
        if item.is_file() and not any(part.startswith(".") for part in relative.parts):
            yield item


def _content_or_size(file: Path) -> str:
    size = file.stat().st_size
    return file_sha256(file) if size <= FINGERPRINT_CONTENT_LIMIT else f"size:{size}"


def _manifest(lines: list[str], files: list[Path]) -> Digest:
    manifest = "".join(lines).encode()
    total = sum(file.stat().st_size for file in files)
    return Digest(hashlib.sha256(manifest).hexdigest(), total, len(files))


def _common_parent(files: list[Path]) -> Path:
    parents = [file.resolve().parent for file in files]
    common = parents[0]
    while not all(parent.is_relative_to(common) for parent in parents):
        common = common.parent
    return common


def _relative(file: Path, root: Path) -> str:
    return file.resolve().relative_to(root.resolve()).as_posix()
