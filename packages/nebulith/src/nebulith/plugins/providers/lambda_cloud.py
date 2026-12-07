import hashlib
import os
from typing import Any, cast

import httpx
from pydantic import BaseModel, ConfigDict, Field

from nebulith.plugins.api import (
    CloudProvider,
    CloudProviderError,
    Instance,
    InstanceRequest,
    InstanceState,
)

API_URL = "https://cloud.lambda.com/api/v1"
TIMEOUT_SECONDS = 30.0
HTTP_NOT_FOUND = 404
_GONE = frozenset({"terminating", "terminated", "preempted"})


class LambdaCloudOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    region: str = Field(min_length=1, description="Region name, such as us-east-1.")
    instance_type: str = Field(min_length=1, description="Instance type, such as gpu_1x_a100.")
    image_family: str | None = Field(
        default=None, description="Image family; the latest Lambda Stack image when empty."
    )
    file_systems: list[str] = Field(
        default_factory=list[str], description="Persistent file systems to attach."
    )
    user: str = Field(default="ubuntu", description="Login name on the instances.")
    api_key_env: str = Field(
        default="LAMBDA_API_KEY",
        description="Environment variable of the control plane that holds the API key.",
    )
    api_url: str = API_URL


class LambdaCloud(CloudProvider):
    """Lambda Cloud's public API v1: launch, describe and terminate instances."""

    description = "Starts GPU instances on Lambda Cloud, with the API key from LAMBDA_API_KEY."
    Options = LambdaCloudOptions

    def __init__(self) -> None:
        self.transport: httpx.BaseTransport | None = None

    def launch(self, request: InstanceRequest) -> Instance:
        options = cast(LambdaCloudOptions, request.options)
        body: dict[str, Any] = {
            "region_name": options.region,
            "instance_type_name": options.instance_type,
            "name": request.name,
        }
        if options.file_systems:
            body["file_system_names"] = options.file_systems
        if options.image_family:
            body["image"] = {"family": options.image_family}
        with self._client(options) as client:
            body["ssh_key_names"] = [_ssh_key(client, request)]
            ids = _data(client.post("/instance-operations/launch", json=body)).get("instance_ids")
        if not isinstance(ids, list) or not ids:
            raise CloudProviderError("Lambda Cloud launched no instance")
        return Instance(
            id=str(cast(list[object], ids)[0]),
            state=InstanceState.PENDING,
            user=options.user,
            message="launch requested",
        )

    def describe(self, instance_id: str, options: Any) -> Instance:
        settings = cast(LambdaCloudOptions, options)
        with self._client(settings) as client:
            response = client.get(f"/instances/{instance_id}")
        if response.status_code == HTTP_NOT_FOUND:
            return Instance(
                id=instance_id,
                state=InstanceState.TERMINATED,
                message="the instance no longer exists",
            )
        item = _data(response)
        status = str(item.get("status", "unknown"))
        ip = item.get("ip")
        kind = cast(dict[str, Any], item.get("instance_type") or {})
        cents = kind.get("price_cents_per_hour")
        common: dict[str, Any] = {
            "id": instance_id,
            "user": settings.user,
            "hourly_price": cents / 100 if isinstance(cents, int | float) else None,
        }
        if status == "active" and isinstance(ip, str) and ip:
            return Instance(state=InstanceState.RUNNING, host=ip, **common)
        if status in _GONE:
            return Instance(
                state=InstanceState.TERMINATED, message=f"the instance is {status}", **common
            )
        return Instance(state=InstanceState.PENDING, message=status, **common)

    def terminate(self, instance_id: str, options: Any) -> None:
        settings = cast(LambdaCloudOptions, options)
        with self._client(settings) as client:
            response = client.post(
                "/instance-operations/terminate", json={"instance_ids": [instance_id]}
            )
        if response.status_code != HTTP_NOT_FOUND:
            _data(response)

    def _client(self, options: LambdaCloudOptions) -> httpx.Client:
        key = os.environ.get(options.api_key_env)
        if not key:
            raise CloudProviderError(
                f"set {options.api_key_env} to a Lambda Cloud API key in the environment of the "
                "control plane"
            )
        return httpx.Client(
            base_url=options.api_url.rstrip("/"),
            headers={"Authorization": f"Bearer {key}"},
            timeout=TIMEOUT_SECONDS,
            transport=self.transport,
        )


def _ssh_key(client: httpx.Client, request: InstanceRequest) -> str:
    """The name of the account's SSH key for this target's public key, added when missing."""
    digest = hashlib.sha256(request.ssh_public_key.encode()).hexdigest()[:8]
    name = f"nebulith-{request.target[:40]}-{digest}"
    listed = _data(client.get("/ssh-keys"))
    if isinstance(listed, list):
        for item in cast(list[object], listed):
            if isinstance(item, dict) and cast(dict[str, Any], item).get("name") == name:
                return name
    _data(client.post("/ssh-keys", json={"name": name, "public_key": request.ssh_public_key}))
    return name


def _data(response: httpx.Response) -> Any:
    try:
        body: Any = response.json()
    except ValueError:
        body = None
    if response.is_error:
        error = cast(dict[str, Any], body.get("error") or {}) if isinstance(body, dict) else {}
        message = error.get("message") or response.reason_phrase or "request failed"
        code = error.get("code")
        suggestion = error.get("suggestion")
        text = f"Lambda Cloud refused the request: {message}"
        if code:
            text += f" ({code})"
        if suggestion:
            text += f". {suggestion}"
        raise CloudProviderError(text)
    if not isinstance(body, dict):
        raise CloudProviderError("Lambda Cloud sent a response that is not JSON")
    return cast(dict[str, Any], body).get("data")
