# ADR-0029: Cloud GPU instances through provider plugins

- **Status:** Accepted
- **Date:** 2026-12-07
- **Refines:** [ADR-0014](0014-remote-targets-over-ssh.md), [ADR-0025](0025-quotas-on-gpu-hours-concurrent-runs-and-storage.md), [ADR-0028](0028-plugin-sdk-and-engine-adapters.md)

## Context

- **Requirement.** EXE-6 asks Nebulith to provision cloud GPU instances and run on them through provider plugins.
- **What exists.**
  - SSH targets ([ADR-0014](0014-remote-targets-over-ssh.md)) install and start the agent on any Linux host Nebulith can reach with a key.
  - The queue hands runs to a target when it has a free slot.
  - Quotas ([ADR-0025](0025-quotas-on-gpu-hours-concurrent-runs-and-storage.md)) hold runs that would exceed a user's GPU hours.
  - The plugin SDK ([ADR-0028](0028-plugin-sdk-and-engine-adapters.md)) reserved the `nebulith.providers` group for this iteration.
- **What a cloud instance changes.** It costs money while it runs, whether or not it trains. It has a new address and host key each time it starts. Its disks go away when it stops.

## Decision

### A cloud target is an SSH target whose host exists only while there is work

- **Settings.** A target of kind `cloud` names a provider plugin and the provider's `options`, such as region and instance type. It also has the agent settings of SSH targets: login name, interpreter, work folder and concurrent runs. Its limits are the minutes it may stay idle, the minutes an instance has to boot, a price ceiling per hour and instance hours per month.
- **One instance per target.** A target has at most one instance at a time, with `max_concurrent_runs` runs on it. Several instance types, or more parallel capacity, are several targets.
  - This keeps queue, capacity, access control and sharing exactly as for SSH targets.
  - It keeps the instance a run lives on unambiguous, which matters when the instance is lost.
- **Reaching it.** Once the provider reports the instance running with an address, the control plane connects over SSH and bootstraps the agent as for any SSH target ([ADR-0014](0014-remote-targets-over-ssh.md)).

### Providers are plugins that run in the control plane

```python
class CloudProvider(Plugin):
    def launch(self, request: InstanceRequest) -> Instance: ...
    def describe(self, instance_id: str, options) -> Instance: ...
    def terminate(self, instance_id: str, options) -> None: ...
```

- **The interface.**
  - `launch` receives the target name, an instance name and the SSH public key the instance must accept.
  - `describe` reports the state: pending, running or terminated. With it come the address, port, login name and hourly price. The provider may also give the host key, and adds a message such as `booting`.
  - `terminate` deletes the instance. An instance that is already gone is not an error.
- **Blocking calls.** The methods are synchronous, the simplest form for an HTTP client. The control plane calls them outside its event loop.
- **Errors.** A provider raises `CloudProviderError` with a message users can act on, such as a capacity or quota refusal. The control plane retries launches with backoff while runs wait.
- **Credentials.** They are never part of the target settings, which the API returns and the database stores. Providers read them from the control plane's environment or from their own configuration files.
- **Built-in provider.** `lambda-cloud` drives Lambda Cloud's public API v1:
  - it registers the target's public key as an account SSH key, once per key;
  - it launches the configured instance type in the region, optionally with an image family and persistent file systems;
  - it maps Lambda's statuses to the three states: `booting` and `unhealthy` are pending, `active` with an address is running, and `terminating`, `terminated` and `preempted` are terminated;
  - it reads the price from the instance type, and the API key from `LAMBDA_API_KEY`.
- **Template.** The example plugin package has `loopback`, which hands out an SSH server you already run. Use it to try cloud targets without an account, or to start writing a provider.

### When instances start and stop

| Event | What happens |
| --- | --- |
| A run is queued for a cloud target with no instance | The dispatcher wakes the target. It generates the target's key pair once, launches an instance and polls the provider until it runs. The waiting run's hold reason follows the progress, such as `waiting for cloud instance i-1 to start (booting)`. |
| The instance runs | The control plane trusts its host key on first use and connects. The agent is bootstrapped and the queue hands runs over at once. |
| No run with files on the instance for `idle_minutes` | The control plane closes the connection and terminates the instance. Runs with files on it are those handed over and not finished, paused runs included. |
| The instance does not run within `boot_minutes` | It is terminated and another one is launched. |
| The provider prices it above `max_hourly_price` | It is terminated at once. The target starts no more instances until its settings change. |
| The instance disappears, for example after preemption | The runs on it fail with the provider's reason. Waiting runs start a new instance. |
| The target is removed, or an admin stops the instance | It is terminated first. Stopping is refused while unfinished runs are on it. |
| The control plane restarts | It re-attaches to the open instance recorded in the database. |

### Records and limits

- **The instance ledger.** A new table, `cloud_instances`, records each instance: target, provider, address and price, when it was launched and when it was terminated. It lets a restarted control plane re-attach to its instance. It also gives the target's instance hours per calendar month (UTC), which `max_hours_per_month` caps. Once that limit is reached, waiting runs on the target are held with the reason. A running instance finishes its runs and stops when idle.
- **User quotas still apply.** Runs on cloud targets count GPU hours like any other ([ADR-0025](0025-quotas-on-gpu-hours-concurrent-runs-and-storage.md)). A run held by its owner's quota never starts an instance, because only a run the queue would start wakes the target.
- **Two limits for two people.** The instance budget protects whoever pays the provider. User quotas share the capacity among users.

### Host keys and files

- **Host keys.**
  - Each instance is a new host, so the control plane keeps a `known_hosts` file per cloud target. It does not read the user's file, where an earlier host with the same address may be recorded.
  - When the provider reports the host key, it is pinned. Otherwise the first key is trusted, and forgotten when the instance stops.
  - Trusting the first key is weaker than the confirmation that SSH targets ask for. Instances are reached at the address the provider's authenticated API just reported, within minutes of launch. An interception would need control of that address in that time. Providers that report host keys close the gap.
- **Files.**
  - The work folder lives on the instance. Checkpoints, logs and outputs of runs are deleted with it, unless the work folder is on a persistent file system the provider mounts, or the spec pushes the outputs to the Hub.
  - Events, metrics, provenance and registry entries stay in the control plane, so finished runs keep their history.
  - The idle period leaves time to download results. The settings, the Targets page and the guide say so.

### Interface

- **API.**
  - `POST /targets` and `PUT /targets/{name}` take `cloud` settings for kind `cloud`.
  - `POST /targets/{name}/terminate` stops the instance; it is for admins.
  - Targets report `cloud_status`: the public key, the instance with its state, address, price and launch time, the instance hours this month, and since when the instance is idle.
  - Target states gain `stopped` (no instance) and `provisioning` (an instance is starting).
- **Web.**
  - The target dialog adds cloud targets: provider, options as JSON, limits and agent settings.
  - The Targets page shows a Cloud instance card: instance, address, price, hours against the monthly limit, idle time and the public key. Admins have a Stop button.

## Consequences

- Runs can be queued for GPUs that do not exist yet. Nebulith starts them, trains and stops them without anyone watching. Costs are bounded by the price ceiling, the idle stop, the monthly hours and user quotas.
- Any provider with an API can be added as a plugin without changing Nebulith. The interface is small: three methods.
- **The control plane stops idle instances only while it runs.** An instance keeps running, and costing, while the control plane is shut down; it is re-attached and stopped when idle after the restart. Before a planned shutdown, stop instances from the Targets page.
- **One instance per target** is a limit for bursty workloads. More capacity means more targets, each sharing the provider's options.
- **Not verified with a real account.** The Lambda Cloud provider was written against its public API reference, version 1.10, and tested against a stand-in of that API: key registration, launch, statuses, prices, termination and error messages. The default login name `ubuntu` and the API address come from Lambda's documentation and can be changed in the options. Starting real instances needs the user's account and is left to them.
- **Tests.**
  - Control plane, with an in-memory provider and stand-in SSH logins:
    - a queued run starts an instance and runs on it with the target's key, its first host key trusted;
    - an idle instance stops, and its hours are counted;
    - a lost instance fails its runs;
    - the monthly hours hold runs;
    - an overpriced instance stops and starts no other;
    - a restarted control plane re-attaches to its instance;
    - stopping waits for runs, and removing a target stops its instance;
    - settings are checked against the provider's options.
  - Lambda Cloud against its API contract. The loopback example provider through the registry.
