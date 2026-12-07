# Writing Nebulith plugins

This guide is for developers who extend Nebulith with their own engines, data loaders, exporters, trackers, schedulers or cloud providers. The design and its reasons are in [ADR-0028](adr/0028-plugin-sdk-and-engine-adapters.md) and [ADR-0029](adr/0029-cloud-gpu-instances-through-provider-plugins.md).

A complete, working package with one plugin per extension point is in [`examples/plugins/nebulith-example-plugins`](../../examples/plugins/nebulith-example-plugins).

## 1. A plugin package

A plugin is a class in an ordinary Python package. The package registers it under the entry point group of its extension point:

```toml
[project]
name = "acme-nebulith"
dependencies = ["nebulith>=1.0,<2"]

[project.entry-points."nebulith.exporters"]
acme-registry = "acme_nebulith:RegistryExporter"
```

Install the package into the environment where the plugin runs, then check that Nebulith sees it:

```sh
nebulith plugins
```

| Group | Base class | Runs in | Spec field |
| --- | --- | --- | --- |
| `nebulith.engines` | `TrainingEngine` | Runner, every process | `training.engine`, `training.engine_options` |
| `nebulith.data_loaders` | `DataLoader` | Runner | data source `format: plugin`, `loader`, `options` |
| `nebulith.exporters` | `Exporter` | Runner, main process | `output.exports: [{type: plugin, plugin, options}]` |
| `nebulith.trackers` | `Tracker` | Runner, main process | `tracking.plugins: [{plugin, options}]` |
| `nebulith.schedulers` | `Scheduler` | Agent | `resources.scheduler: {type: plugin, plugin, options}` |
| `nebulith.providers` | `CloudProvider` | Control plane | cloud target `provider`, `options` |

- **Where to install.** The runner is the training process on the compute target. For container environments, install runner plugins in the image.
- **Where to install cloud providers.** With the control plane, where `nebulith serve` runs.
- **Names.** Plugin names are lowercase letters, digits, `.`, `_` and `-`. `transformers` is reserved for the built-in engine.

## 2. What every plugin has

```python
from pydantic import BaseModel
from nebulith.plugins import Exporter

class RegistryOptions(BaseModel):
    url: str
    project: str = "default"

class RegistryExporter(Exporter):
    description = "Uploads the merged weights to the ACME model registry."
    Options = RegistryOptions

    def check(self, job, options):
        if not job.output.exports:
            yield ...  # optional: SpecIssue(path, message, code)

    def export(self, context):
        ...
        return "https://registry.acme.example/models/42"
```

- **Creation.** Nebulith creates the class once per process, without arguments.
- **`description`.** One sentence, shown in `nebulith plugins` and on the Targets page.
- **`Options`.** An optional Pydantic model. The spec's `options` are validated against it, and errors carry their path. Methods receive the validated model. Without `Options`, they receive the plain dictionary.
- **`check(job, options)`.** Optional. It yields `SpecIssue`s for anything else the plugin cannot handle, so users see the problem before a run starts.
- **`api_version`.** Inherited, currently 1. Nebulith 1.x keeps plugin API 1 stable.

## 3. Extension points

### Training engines

```python
from nebulith.plugins import TrainingEngine, TrainingResult

class MyEngine(TrainingEngine):
    def train(self, context):
        for step in range(1, context.job.training.hyperparameters.max_steps + 1):
            loss = ...
            context.metrics({"loss": loss}, step)
        context.checkpoint(saved_folder, step)
        return TrainingResult(global_step=step, weights=saved_folder)
```

- **Where it runs.** `train` runs in every process the launcher starts. Under `torchrun`, `RANK` and `WORLD_SIZE` are set. `context.primary` is true in the main process. `metrics`, `checkpoint` and `artifact` write events only there.
- **Folders.** Write checkpoints under `context.checkpoints` and final files under `context.artifacts`.
- **Resuming.** `context.resume_from` is `latest` after an automatic restart; resume from your newest checkpoint.
- **Outcome.** Return normally to finish, or raise to fail; the runner records it. Plugin engines do not pause.
- **Wrapping an existing trainer.** For a trainer with its own command line, derive from `nebulith.plugins.engines._external.ExternalEngine`, or use the two public helpers yourself:
  - `run_entry_point(argv, module=...)` or `run_entry_point(argv, script=...)` runs it in-process, as its command line would;
  - `follow_output(on_line)` hands you every line it prints or logs, so you can turn them into metrics.

  The torchtitan and Megatron-LM adapters in `nebulith/plugins/engines/` work this way.

### Data loaders

```python
class SqliteLoader(DataLoader):
    def load(self, source, options, *, streaming):
        return Dataset.from_list(rows)  # or an IterableDataset when streaming
```

- **Columns.** Return the dataset's columns. Column mapping, PII redaction and mixing then apply as for files.
- **Path.** `source.path` is passed as written: a file, a URL or a connection name, as your loader defines it.

### Exporters

`export(context)` receives `context.weights`, the trained weights or adapter, and `context.merged`, the merged weights when a merged export ran. Plugin engines provide only `weights`.

- **Your folder.** Write into `context.directory`, which is `artifacts/<plugin name>`.
- **Return value.** A folder, a file or a URL. It is listed with the run's artifacts.
- **Errors.** An exception becomes a diagnosis; the run still succeeds.

### Trackers

```python
class MyTracker(Tracker):
    def start(self, job, options, run_id): ...
    def log(self, metrics, step): ...
    def finish(self, outcome): ...  # finished, failed or cancelled
```

- **What it receives.** `log` receives every numeric metric of the run: training, evaluation, system and benchmark metrics, from any engine.
- **Errors.** A tracker that raises is turned off for the rest of the run, with a diagnosis.

### Schedulers

```python
class MyScheduler(Scheduler):
    def submit(self, context): ...       # returns a job ID
    def poll(self, job_id, options): ... # exit code, or None while queued or running
    def cancel(self, job_id, options): ...
```

- **What `submit` receives.** `context.command` and `context.environment` start the runner. Run them on the allocated machine with the run folder, `context.run_directory`, as the working directory. Append the output to `context.log_file`.
- **Re-attaching.** The job ID is recorded in the run folder, so the agent re-attaches after a restart.
- **Polling.** The agent polls about every 10 seconds.

### Cloud providers

```python
from nebulith.plugins import CloudProvider, CloudProviderError, Instance, InstanceState

class AcmeCloud(CloudProvider):
    def launch(self, request):          # InstanceRequest: target, name, ssh_public_key, options
        instance_id = ...                # ask for one instance that accepts the public key
        return Instance(id=instance_id, state=InstanceState.PENDING)

    def describe(self, instance_id, options):
        return Instance(id=instance_id, state=InstanceState.RUNNING, host="203.0.113.5",
                        user="ubuntu", hourly_price=1.10)

    def terminate(self, instance_id, options): ...
```

- **Where it runs.** In the control plane, which calls the methods outside its event loop. Install the package where `nebulith serve` runs.
- **What a cloud target does with it.** It launches an instance when a run waits, polls `describe` until the instance is `RUNNING` with a `host`, connects over SSH as `user` with the target's key and starts the agent. It terminates the instance when idle. See [ADR-0029](adr/0029-cloud-gpu-instances-through-provider-plugins.md).
- **States.** Report `PENDING` while the instance boots, with a short `message` users see. Report `TERMINATED` once it is gone for any reason, including preemption, and say why in `message`.
- **Host keys.** Return `host_key`, the instance's OpenSSH public host key, when your API reports it. Nebulith then pins it instead of trusting the first key.
- **Price.** Return `hourly_price` in US dollars when you know it, so the target's price limit applies.
- **Credentials.** Read them from the environment or your own configuration file, never from `options`, which the API returns to users.
- **Errors.** Raise `CloudProviderError` with a message that says what to do, such as a capacity or quota refusal. Launches are retried with backoff while runs wait.
- **Built-in.** `lambda-cloud`, in `nebulith/plugins/providers/lambda_cloud.py`. The example package has `loopback`, which hands out an SSH server you already run.

## 4. Testing a plugin

Install the package in editable mode into a Nebulith environment, then:

- run `nebulith validate` on a spec that uses the plugin. It reports option errors and the plugin's own checks;
- run a short job with `nebulith run`. The CPU smoke test template works with any plugin except engines;
- call your plugin's methods directly in unit tests. The contexts are plain dataclasses.
