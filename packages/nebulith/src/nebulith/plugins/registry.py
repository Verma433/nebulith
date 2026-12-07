import functools
from dataclasses import dataclass, replace
from importlib.metadata import EntryPoint, entry_points

from nebulith.plugins.api import (
    PLUGIN_API_VERSION,
    CloudProvider,
    DataLoader,
    Exporter,
    Group,
    Plugin,
    Scheduler,
    Tracker,
    TrainingEngine,
)

BUILTIN: dict[tuple[Group, str], str] = {
    (Group.ENGINES, "torchtitan"): "nebulith.plugins.engines.torchtitan:TorchTitanEngine",
    (Group.ENGINES, "megatron"): "nebulith.plugins.engines.megatron:MegatronEngine",
    (Group.PROVIDERS, "lambda-cloud"): "nebulith.plugins.providers.lambda_cloud:LambdaCloud",
}
RESERVED: dict[Group, frozenset[str]] = {Group.ENGINES: frozenset({"transformers"})}
BASES: dict[Group, type[Plugin]] = {
    Group.ENGINES: TrainingEngine,
    Group.DATA_LOADERS: DataLoader,
    Group.EXPORTERS: Exporter,
    Group.TRACKERS: Tracker,
    Group.SCHEDULERS: Scheduler,
    Group.PROVIDERS: CloudProvider,
}


class PluginError(Exception):
    def __init__(self, group: Group, name: str, message: str) -> None:
        super().__init__(f"{_kind(group)} plugin {name!r} {message}")
        self.group = group
        self.name = name


@dataclass(frozen=True, slots=True, kw_only=True)
class PluginInfo:
    group: Group
    name: str
    target: str
    builtin: bool
    distribution: str | None = None
    version: str | None = None
    description: str = ""
    error: str | None = None


def register_base(group: Group, base: type[Plugin]) -> None:
    """Declares the base class plugins of a group derive from."""
    BASES[group] = base


def refresh() -> None:
    """Forgets discovered and loaded plugins, after packages were installed or removed."""
    _entry_points.cache_clear()
    _load.cache_clear()


def names(group: Group) -> list[str]:
    return sorted(_entry_points(group))


def load(group: Group, name: str) -> Plugin:
    """The plugin registered under a name, created once per process."""
    return _load(group, name)


def installed() -> list[PluginInfo]:
    """Every plugin this environment offers, with the error of those that fail to load."""
    found: list[PluginInfo] = []
    for group in BASES:
        for name, entry in sorted(_entry_points(group).items()):
            distribution = entry.dist
            info = PluginInfo(
                group=group,
                name=name,
                target=entry.value,
                builtin=(group, name) in BUILTIN,
                distribution=distribution.name if distribution else None,
                version=distribution.version if distribution else None,
            )
            try:
                plugin = load(group, name)
            except PluginError as exc:
                found.append(replace(info, error=str(exc)))
                continue
            found.append(replace(info, description=plugin.description))
    return found


@functools.cache
def _entry_points(group: Group) -> dict[str, EntryPoint]:
    found = {
        name: EntryPoint(name=name, value=target, group=group.value)
        for (builtin_group, name), target in BUILTIN.items()
        if builtin_group is group
    }
    reserved = RESERVED.get(group, frozenset())
    for entry in entry_points(group=group.value):
        if entry.name not in reserved and entry.name not in found:
            found[entry.name] = entry
    return found


@functools.cache
def _load(group: Group, name: str) -> Plugin:
    entry = _entry_points(group).get(name)
    if entry is None:
        raise PluginError(group, name, "is not installed")
    try:
        loaded: object = entry.load()
    except Exception as exc:
        raise PluginError(group, name, f"failed to load: {exc}") from exc
    base = BASES[group]
    if not (isinstance(loaded, type) and issubclass(loaded, base)):
        raise PluginError(group, name, f"must name a subclass of {base.__name__}")
    if loaded.api_version != PLUGIN_API_VERSION:
        raise PluginError(
            group,
            name,
            f"targets plugin API {loaded.api_version}, but Nebulith offers {PLUGIN_API_VERSION}",
        )
    try:
        return loaded()
    except Exception as exc:
        raise PluginError(group, name, f"failed to start: {exc}") from exc


def _kind(group: Group) -> str:
    return group.value.removeprefix("nebulith.").rstrip("s").replace("_", " ")
