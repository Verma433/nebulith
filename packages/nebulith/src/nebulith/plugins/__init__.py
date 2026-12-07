"""Nebulith's plugin SDK (ADR-0028).

A plugin is a class registered under an entry point group, one group per extension point.
Its package declares, for example:

    [project.entry-points."nebulith.exporters"]
    my-exporter = "my_package:MyExporter"

and a spec names it: ``output.exports: [{type: plugin, plugin: my-exporter, options: {...}}]``.
"""

from nebulith.plugins.api import (
    PLUGIN_API_VERSION,
    CloudProvider,
    CloudProviderError,
    DataLoader,
    ExportContext,
    Exporter,
    Group,
    Instance,
    InstanceRequest,
    InstanceState,
    Plugin,
    Scheduler,
    SchedulerContext,
    Tracker,
    TrainingContext,
    TrainingEngine,
    TrainingResult,
)
from nebulith.plugins.checks import RUNTIME_GROUPS, PluginReference, check, references
from nebulith.plugins.output import EngineExitError, follow_output, run_entry_point
from nebulith.plugins.registry import (
    PluginError,
    PluginInfo,
    installed,
    load,
    names,
    refresh,
    register_base,
)
from nebulith.plugins.tracking import TrackerSink

__all__ = [
    "PLUGIN_API_VERSION",
    "RUNTIME_GROUPS",
    "CloudProvider",
    "CloudProviderError",
    "DataLoader",
    "EngineExitError",
    "ExportContext",
    "Exporter",
    "Group",
    "Instance",
    "InstanceRequest",
    "InstanceState",
    "Plugin",
    "PluginError",
    "PluginInfo",
    "PluginReference",
    "Scheduler",
    "SchedulerContext",
    "Tracker",
    "TrackerSink",
    "TrainingContext",
    "TrainingEngine",
    "TrainingResult",
    "check",
    "follow_output",
    "installed",
    "load",
    "names",
    "references",
    "refresh",
    "register_base",
    "run_entry_point",
]
