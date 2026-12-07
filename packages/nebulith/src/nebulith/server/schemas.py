from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from nebulith.events import RunStatus
from nebulith.protocol import FileScope, Issue
from nebulith.server.access import ProjectRole, Role
from nebulith.server.db import ModelRecord, PresetRecord, ProjectRecord, RunRecord
from nebulith.spec import NAME_PATTERN
from nebulith.spec._base import PLUGIN_NAME_PATTERN
from nebulith.spec.resources import TARGET_NAME_PATTERN
from nebulith.spec.sweep import SweepPlan, SweepValue

MIN_PRIORITY = -1000
MAX_PRIORITY = 1000
MAX_CONCURRENT_RUNS = 64


class ApiModel(BaseModel):
    model_config = ConfigDict(frozen=True)


class Health(ApiModel):
    status: str
    version: str


class SpecPayload(ApiModel):
    spec: dict[str, Any] | str


class RunRelation(StrEnum):
    RESTART = "restart"
    RERUN = "rerun"
    RESUME = "resume"
    REPRODUCE = "reproduce"


class RunParent(ApiModel):
    id: str
    relation: RunRelation
    checkpoint: str | None = None


class RunRequest(SpecPayload):
    target: str | None = Field(
        default=None, description="Target to run on; resources.target of the spec when empty."
    )
    parent: RunParent | None = None
    priority: int = Field(
        default=0,
        ge=MIN_PRIORITY,
        le=MAX_PRIORITY,
        description="Higher runs leave the queue first.",
    )


class RunUpdateRequest(ApiModel):
    priority: int = Field(ge=MIN_PRIORITY, le=MAX_PRIORITY)


class ValidationReport(ApiModel):
    valid: bool
    issues: list[Issue]


REMOTE_PATH_PATTERN = r"^(~/)?[A-Za-z0-9._/+-]+$"
HOST_PATTERN = r"^[A-Za-z0-9._:-]+$"
USER_PATTERN = r"^[A-Za-z0-9._][A-Za-z0-9._-]*$"


class TargetKind(StrEnum):
    LOCAL = "local"
    SSH = "ssh"
    CLOUD = "cloud"


class TargetState(StrEnum):
    CONNECTING = "connecting"
    CONNECTED = "connected"
    OFFLINE = "offline"
    UNTRUSTED = "untrusted"
    STOPPED = "stopped"
    PROVISIONING = "provisioning"


class SshSettings(ApiModel):
    host: str = Field(
        pattern=HOST_PATTERN,
        max_length=255,
        description="Host name, IP address or an alias from ~/.ssh/config.",
    )
    port: int = Field(default=22, ge=1, le=65535)
    user: str | None = Field(
        default=None,
        pattern=USER_PATTERN,
        max_length=64,
        description="Login name; the SSH config or the local user name when empty.",
    )
    identity_file: str | None = Field(
        default=None,
        max_length=1024,
        description="Private key file on this machine; the SSH agent and default keys when empty.",
    )
    python: str | None = Field(
        default=None,
        pattern=REMOTE_PATH_PATTERN,
        max_length=1024,
        description=(
            "Existing interpreter with nebulith[agent] installed; a managed environment when empty."
        ),
    )
    work_dir: str = Field(
        "~/.nebulith",
        pattern=REMOTE_PATH_PATTERN,
        max_length=1024,
        description="Folder on the target for the agent, its environment and the runs.",
    )
    keepalive_seconds: int = Field(default=30, ge=5, le=600)
    max_concurrent_runs: int = Field(
        default=1,
        ge=1,
        le=MAX_CONCURRENT_RUNS,
        description="Runs handed to the agent at once; more wait in the queue.",
    )


class CloudSettings(ApiModel):
    provider: str = Field(
        pattern=PLUGIN_NAME_PATTERN, description="Cloud provider plugin that starts the instances."
    )
    options: dict[str, Any] = Field(
        default_factory=dict[str, Any],
        description="The provider's settings, such as region and instance type; no credentials.",
    )
    user: str | None = Field(
        default=None,
        pattern=USER_PATTERN,
        max_length=64,
        description="Login name on the instances; the provider's default when empty.",
    )
    python: str | None = Field(
        default=None,
        pattern=REMOTE_PATH_PATTERN,
        max_length=1024,
        description="Interpreter with nebulith[agent]; a managed environment when empty.",
    )
    work_dir: str = Field(
        default="~/.nebulith",
        pattern=REMOTE_PATH_PATTERN,
        max_length=1024,
        description="Folder on the instance for the agent and the runs; put it on a persistent "
        "file system to keep run files after the instance stops.",
    )
    max_concurrent_runs: int = Field(default=1, ge=1, le=MAX_CONCURRENT_RUNS)
    idle_minutes: int = Field(
        default=15,
        ge=1,
        le=1440,
        description="The instance stops after this long without runs on it.",
    )
    boot_minutes: int = Field(
        default=20, ge=1, le=240, description="Time an instance has to start before it is dropped."
    )
    max_hourly_price: float | None = Field(
        default=None,
        gt=0,
        description="Instances the provider prices higher are stopped at once, in US dollars.",
    )
    max_hours_per_month: float | None = Field(
        default=None,
        gt=0,
        description="Instance hours per calendar month; runs wait once they are used.",
    )


class TargetIn(ApiModel):
    name: Annotated[str, StringConstraints(pattern=TARGET_NAME_PATTERN)]
    kind: Literal[TargetKind.SSH, TargetKind.CLOUD] = TargetKind.SSH
    ssh: SshSettings | None = None
    cloud: CloudSettings | None = None

    @model_validator(mode="after")
    def _matches_kind(self) -> Self:
        _require_settings(self.kind, self.ssh, self.cloud)
        return self


class TargetUpdate(ApiModel):
    ssh: SshSettings | None = None
    cloud: CloudSettings | None = None

    @model_validator(mode="after")
    def _one_kind(self) -> Self:
        if (self.ssh is None) == (self.cloud is None):
            raise ValueError("give either ssh or cloud settings")
        return self

    @property
    def kind(self) -> TargetKind:
        return TargetKind.SSH if self.ssh is not None else TargetKind.CLOUD


def _require_settings(
    kind: TargetKind, ssh: SshSettings | None, cloud: CloudSettings | None
) -> None:
    if kind is TargetKind.SSH and (ssh is None or cloud is not None):
        raise ValueError("an ssh target needs ssh settings and no cloud settings")
    if kind is TargetKind.CLOUD and (cloud is None or ssh is not None):
        raise ValueError("a cloud target needs cloud settings and no ssh settings")


class CloudInstance(ApiModel):
    id: str
    state: str
    host: str | None = None
    hourly_price: float | None = None
    launched_at: datetime
    message: str | None = None


class CloudStatus(ApiModel):
    public_key: str = Field(description="Key the instances must accept for SSH logins.")
    instance: CloudInstance | None = None
    hours_this_month: float = 0.0
    idle_since: datetime | None = None


class TrustRequest(ApiModel):
    fingerprint: str = Field(min_length=8, max_length=128)


class TargetOut(ApiModel):
    name: str
    kind: str
    connected: bool
    state: TargetState = TargetState.CONNECTED
    error: str | None = None
    fingerprint: str | None = None
    builtin: bool = True
    ssh: SshSettings | None = None
    cloud: CloudSettings | None = None
    cloud_status: CloudStatus | None = None
    access: "TargetAccess | None" = Field(
        default=None, description="Who may use the target; only administrators see it."
    )


class RunOut(ApiModel):
    id: str
    name: str
    target: str
    status: RunStatus
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    last_seq: int
    step: int | None
    max_steps: int | None
    error: str | None
    directory: str | None
    project: str | None = None
    parent: RunParent | None = None
    priority: int = 0
    waiting: bool = Field(
        default=False, description="Queued in the control plane until the target has a free slot."
    )
    owner: str | None = Field(
        default=None, description="Who submitted the run; none in single-user mode."
    )
    gpu_hours: float = Field(
        default=0.0, description="GPU time used so far: GPUs times the hours the run was active."
    )
    storage_bytes: int | None = Field(
        default=None, description="Disk space of the run's files when last measured."
    )
    hold_reason: str | None = Field(
        default=None, description="Why a waiting run is held back by a quota."
    )

    @classmethod
    def of(cls, record: RunRecord) -> Self:
        parent = (
            RunParent(
                id=record.parent_id,
                relation=RunRelation(record.parent_relation),
                checkpoint=record.parent_checkpoint,
            )
            if record.parent_id and record.parent_relation
            else None
        )
        return cls(
            id=record.id,
            name=record.name,
            target=record.target,
            status=RunStatus(record.status),
            created_at=record.created_at,
            started_at=record.started_at,
            finished_at=record.finished_at,
            last_seq=record.last_seq,
            step=record.step,
            max_steps=record.max_steps,
            error=record.error,
            directory=record.directory,
            project=record.project,
            parent=parent,
            priority=record.priority,
            waiting=record.status == RunStatus.QUEUED.value and record.directory is None,
            owner=record.owner,
            gpu_hours=gpu_seconds(record) / 3600,
            storage_bytes=record.storage_bytes,
            hold_reason=record.hold_reason,
        )


def gpu_seconds(record: RunRecord, now: datetime | None = None) -> float:
    """GPU time of a run, including the interval it is active in now."""
    used = record.gpu_seconds or 0.0
    if record.active_since is not None and record.gpus:
        elapsed = ((now or datetime.now(UTC)) - record.active_since).total_seconds()
        used += record.gpus * max(elapsed, 0.0)
    return used


class RunDetail(RunOut):
    spec: str

    @classmethod
    def of(cls, record: RunRecord) -> Self:
        return cls.model_validate(RunOut.of(record).model_dump() | {"spec": record.spec})


class ProjectIn(ApiModel):
    name: str = Field(pattern=NAME_PATTERN)
    description: str = Field(default="", max_length=4000)


class ProjectUpdate(ApiModel):
    description: str = Field(max_length=4000)


class ProjectOut(ApiModel):
    name: str
    description: str
    created_at: datetime
    runs: int = 0
    active_runs: int = 0
    presets: int = 0
    last_activity: datetime | None = None
    role: ProjectRole | None = Field(default=None, description="The caller's role in the project.")

    @classmethod
    def of(cls, record: ProjectRecord, **counts: Any) -> Self:
        return cls(
            name=record.name, description=record.description, created_at=record.created_at, **counts
        )


class ProjectDataset(ApiModel):
    path: str
    format: str
    sha256: str | None = None
    commit: str | None = None
    bytes: int | None = None
    files: int | None = None
    runs: list[str]
    last_used: datetime


class ProjectModel(ApiModel):
    run_id: str
    run_name: str
    kind: str
    path: str
    bytes: int | None = None
    created_at: datetime


class ProjectDetail(ProjectOut):
    datasets: list[ProjectDataset] = Field(default_factory=list[ProjectDataset])
    models: list[ProjectModel] = Field(default_factory=list[ProjectModel])


LineageKind = Literal["dataset", "base_model", "run", "checkpoint", "artifact", "model"]


class LineageNode(ApiModel):
    id: str
    kind: LineageKind
    label: str
    detail: str | None = None
    run_id: str | None = None
    model_id: str | None = None
    status: str | None = None
    path: str | None = None


class LineageEdge(ApiModel):
    source: str
    target: str
    relation: str = Field(
        description="trained_on, validated_on, started_from, saved, exported, fine_tuned, "
        "or how a run was started from another: restart, rerun, resume, reproduce."
    )


class Lineage(ApiModel):
    nodes: list[LineageNode]
    edges: list[LineageEdge]


class PresetIn(SpecPayload):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
    description: str = Field(default="", max_length=4000)
    project: str | None = Field(default=None, pattern=NAME_PATTERN)


class PresetOut(ApiModel):
    id: str
    name: str
    description: str
    project: str | None
    spec: str
    valid: bool
    created_at: datetime
    updated_at: datetime
    owner: str | None = None

    @classmethod
    def of(cls, record: PresetRecord, *, valid: bool) -> Self:
        return cls(
            id=record.id,
            name=record.name,
            description=record.description,
            project=record.project,
            spec=record.spec,
            valid=valid,
            created_at=record.created_at,
            updated_at=record.updated_at,
            owner=record.owner,
        )


TAG_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$"


class ModelRef(ApiModel):
    id: str
    name: str
    version: int
    kind: str


class ModelOut(ModelRef):
    run_id: str
    target: str
    path: str
    bytes: int | None = None
    base_model: str | None = None
    parent_id: str | None = None
    project: str | None = None
    tags: list[str] = Field(default_factory=list[str])
    description: str = ""
    created_at: datetime
    owner: str | None = None

    @classmethod
    def of(cls, record: ModelRecord) -> Self:
        return cls(
            id=record.id,
            name=record.name,
            version=record.version,
            kind=record.kind,
            run_id=record.run_id,
            target=record.target,
            path=record.path,
            bytes=record.bytes,
            base_model=record.base_model,
            parent_id=record.parent_id,
            project=record.project,
            tags=list(record.tags),
            description=record.description,
            created_at=record.created_at,
            owner=record.owner,
        )


class ModelDetail(ModelOut):
    ancestors: list[ModelRef] = Field(
        default_factory=list[ModelRef], description="The model this one trained from, and so on."
    )


class ModelUpdate(ApiModel):
    tags: list[Annotated[str, StringConstraints(pattern=TAG_PATTERN)]] | None = Field(
        default=None, max_length=32
    )
    description: str | None = Field(default=None, max_length=4000)


USERNAME_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,63}$"
GROUP_PATTERN = r"^[a-z0-9][a-z0-9._-]{0,63}$"
DATA_ROOT_PATTERN = r"^(~|/|[A-Za-z]:[\\/]|\\\\)"
MAX_TOKEN_DAYS = 365


class AuthMode(StrEnum):
    SINGLE = "single"
    MULTI = "multi"


class SessionUser(ApiModel):
    username: str
    display_name: str
    role: Role
    groups: list[str]
    source: str = Field(default="local", description="local, or the sign-in provider's id.")


class ProviderKind(StrEnum):
    OIDC = "oidc"
    SAML = "saml"
    LDAP = "ldap"


class ProviderOut(ApiModel):
    id: str
    kind: ProviderKind
    label: str


class SessionOut(ApiModel):
    mode: AuthMode
    user: SessionUser | None = None
    csrf_token: str | None = Field(
        default=None, description="Send as X-CSRF-Token on changes made with the session cookie."
    )
    expires_at: datetime | None = None
    providers: list[ProviderOut] = Field(default_factory=list[ProviderOut])
    password_login: bool = True


class LoginRequest(ApiModel):
    username: str = Field(min_length=1, max_length=256)
    password: str = Field(min_length=1, max_length=1024)
    provider: str | None = Field(
        default=None, description="An LDAP provider's id; empty for a local account."
    )


class PasswordChange(ApiModel):
    current: str = Field(min_length=1, max_length=1024)
    new: str = Field(min_length=1, max_length=1024)


class ApiTokenIn(ApiModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
    expires_days: int | None = Field(
        default=90, ge=1, le=MAX_TOKEN_DAYS, description="Days until the token stops working."
    )


class ApiTokenOut(ApiModel):
    id: str
    name: str
    created_at: datetime
    expires_at: datetime | None
    last_used_at: datetime | None


class ApiTokenCreated(ApiTokenOut):
    token: str = Field(description="Shown once; only its hash is stored.")


class UserOut(ApiModel):
    username: str
    display_name: str
    role: Role
    active: bool
    groups: list[str]
    source: str = "local"
    created_at: datetime


class UserIn(ApiModel):
    username: str = Field(pattern=USERNAME_PATTERN)
    display_name: str = Field(default="", max_length=128)
    role: Role = Role.USER
    password: str = Field(min_length=1, max_length=1024)


class UserUpdate(ApiModel):
    display_name: str | None = Field(default=None, max_length=128)
    role: Role | None = None
    active: bool | None = None
    password: str | None = Field(default=None, min_length=1, max_length=1024)


class GroupOut(ApiModel):
    name: str
    description: str
    members: list[str]
    builtin: bool = False
    created_at: datetime | None = None


class GroupIn(ApiModel):
    name: str = Field(pattern=GROUP_PATTERN)
    description: str = Field(default="", max_length=4000)
    members: list[Annotated[str, StringConstraints(pattern=USERNAME_PATTERN)]] = Field(
        default_factory=list[str], max_length=10_000
    )


class GroupUpdate(ApiModel):
    description: str | None = Field(default=None, max_length=4000)
    members: list[Annotated[str, StringConstraints(pattern=USERNAME_PATTERN)]] | None = Field(
        default=None, max_length=10_000
    )


class MemberKind(StrEnum):
    USER = "user"
    GROUP = "group"


class ProjectMember(ApiModel):
    kind: MemberKind
    name: str = Field(pattern=USERNAME_PATTERN)
    role: ProjectRole


class TargetAccess(ApiModel):
    groups: list[Annotated[str, StringConstraints(pattern=GROUP_PATTERN)]] = Field(
        default_factory=list[str],
        max_length=256,
        description="Groups whose members may use the target; everyone for all users.",
    )
    roots: list[
        Annotated[str, StringConstraints(pattern=DATA_ROOT_PATTERN, min_length=1, max_length=1024)]
    ] = Field(
        default_factory=list[str],
        max_length=32,
        description="Folders non-administrators may use; any folder when empty.",
    )


class AuditEventOut(ApiModel):
    seq: int
    ts: datetime
    actor: str
    action: str
    resource: str
    outcome: str
    address: str | None
    details: dict[str, Any]


class AuditVerification(ApiModel):
    valid: bool
    entries: int = Field(description="Entries whose chain was checked.")
    broken_at: int | None = Field(
        default=None, description="Sequence number of the first broken link."
    )


TargetOut.model_rebuild()


class SweepRequest(SpecPayload):
    plan: SweepPlan
    name: str | None = Field(
        default=None,
        pattern=NAME_PATTERN,
        description="Prefix of the run names; the spec's name when empty.",
    )
    target: str | None = Field(
        default=None, description="Target to run on; resources.target of the spec when empty."
    )
    priority: int = Field(default=0, ge=MIN_PRIORITY, le=MAX_PRIORITY)


class SweepTrialOut(ApiModel):
    index: int
    name: str
    values: dict[str, SweepValue]


class SweepPreview(ApiModel):
    size: int
    trials: list[SweepTrialOut]


class SweepOut(ApiModel):
    name: str
    runs: list[RunOut]


class FreeSpaceRequest(ApiModel):
    scope: FileScope = Field(
        description=(
            "checkpoints deletes the saved checkpoints; outputs also deletes the exported "
            "model, adapters and tokenizer, and removes the run's models from the registry."
        )
    )


class FreeSpaceResult(ApiModel):
    run: RunOut
    freed_bytes: int = Field(description="Disk space the deletion released.")
    models_removed: int = Field(description="Registry entries removed with the outputs.")


class QuotaLimits(ApiModel):
    max_concurrent_runs: int | None = Field(
        default=None, ge=0, le=10_000, description="Runs that may hold a slot at once."
    )
    gpu_hours_per_month: float | None = Field(
        default=None, ge=0, description="GPU hours per calendar month (UTC)."
    )
    storage_bytes: int | None = Field(
        default=None, ge=0, description="Disk space the runs' files may take."
    )


class QuotaIn(QuotaLimits):
    per_member: bool = Field(
        default=False,
        description=(
            "For a group: apply the limits to each member instead of to the members together."
        ),
    )


class QuotaOut(QuotaIn):
    kind: MemberKind
    name: str
    updated_at: datetime


class Usage(ApiModel):
    concurrent_runs: int
    gpu_hours: float
    storage_bytes: int


class QuotaUsage(ApiModel):
    quota: QuotaOut
    used: Usage = Field(description="Usage counted against this quota.")
    exceeded: list[str] = Field(description="Limits that are reached, as sentences.")


class AccountUsage(ApiModel):
    username: str
    period: str = Field(description="The calendar month GPU hours count in, as YYYY-MM.")
    used: Usage = Field(description="The user's own usage.")
    quotas: list[QuotaUsage] = Field(description="Quotas that apply to the user.")
