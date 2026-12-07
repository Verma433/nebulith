import os
from datetime import UTC, datetime
from pathlib import Path

from nebulith.protocol.inspection import DirectoryEntry, DirectoryListing

MAX_ENTRIES = 5000


class BrowseError(ValueError):
    pass


def roots() -> list[str]:
    if os.name == "nt":
        return sorted(os.listdrives())
    return ["/"]


def list_directory(path: str | None) -> DirectoryListing:
    home = Path.home()
    directory = Path(path).expanduser() if path else home
    if not directory.is_absolute():
        raise BrowseError(f"{path} is not an absolute path")
    if not directory.is_dir():
        raise BrowseError(f"{directory} is not a directory")
    try:
        children = sorted(
            os.scandir(directory), key=lambda item: (not _is_dir(item), item.name.lower())
        )
    except PermissionError as exc:
        raise BrowseError(f"permission denied: {directory}") from exc

    entries = [entry for item in children[:MAX_ENTRIES] if (entry := _entry(item)) is not None]
    parent = directory.parent
    return DirectoryListing(
        path=str(directory),
        parent=None if parent == directory else str(parent),
        entries=entries,
        truncated=len(children) > MAX_ENTRIES,
        roots=roots(),
        home=str(home),
    )


def _is_dir(item: os.DirEntry[str]) -> bool:
    try:
        return item.is_dir()
    except OSError:
        return False


def _entry(item: os.DirEntry[str]) -> DirectoryEntry | None:
    try:
        is_dir = item.is_dir()
        stat = item.stat()
    except OSError:
        return None
    return DirectoryEntry(
        name=item.name,
        path=item.path,
        kind="directory" if is_dir else "file",
        size_bytes=None if is_dir else stat.st_size,
        modified=datetime.fromtimestamp(stat.st_mtime, UTC),
    )
