from typing import Any

import httpx

from nebulith.protocol import (
    AgentInfo,
    AgentRun,
    EstimateReport,
    EventPage,
    HardwareSnapshot,
    LogTail,
    RunSubmission,
)

REQUEST_TIMEOUT_SECONDS = 30.0


class AgentError(RuntimeError):
    pass


class AgentUnavailableError(AgentError):
    pass


class AgentRejectedError(AgentError):
    def __init__(self, status_code: int, detail: Any) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"agent answered {status_code}: {detail}")


class AgentClient:
    def __init__(self, http: httpx.AsyncClient) -> None:
        self._http = http

    async def info(self) -> AgentInfo:
        return AgentInfo.model_validate(await self._request("GET", "/v1/info"))

    async def hardware(self) -> HardwareSnapshot:
        payload = await self._request("GET", "/v1/hardware", timeout=120)
        return HardwareSnapshot.model_validate(payload)

    async def estimate(self, spec: dict[str, Any]) -> EstimateReport:
        payload = await self._request("POST", "/v1/estimate", json={"spec": spec}, timeout=300)
        return EstimateReport.model_validate(payload)

    async def submit(self, run_id: str, spec: dict[str, Any]) -> AgentRun:
        body = RunSubmission(run_id=run_id, spec=spec).model_dump(mode="json")
        return AgentRun.model_validate(await self._request("POST", "/v1/runs", json=body))

    async def run(self, run_id: str) -> AgentRun:
        return AgentRun.model_validate(await self._request("GET", f"/v1/runs/{run_id}"))

    async def cancel(self, run_id: str) -> AgentRun:
        return AgentRun.model_validate(await self._request("POST", f"/v1/runs/{run_id}/cancel"))

    async def events(self, run_id: str, *, after_seq: int, wait: float = 0) -> EventPage:
        payload = await self._request(
            "GET",
            f"/v1/runs/{run_id}/events",
            params={"after_seq": after_seq, "wait": wait},
            timeout=wait + REQUEST_TIMEOUT_SECONDS,
        )
        return EventPage.model_validate(payload)

    async def logs(self, run_id: str, tail_bytes: int) -> LogTail:
        payload = await self._request(
            "GET", f"/v1/runs/{run_id}/logs", params={"tail_bytes": tail_bytes}
        )
        return LogTail.model_validate(payload)

    async def close(self) -> None:
        await self._http.aclose()

    async def _request(
        self, method: str, path: str, *, timeout: float = REQUEST_TIMEOUT_SECONDS, **kwargs: Any
    ) -> Any:
        try:
            response = await self._http.request(method, path, timeout=timeout, **kwargs)
        except httpx.TransportError as exc:
            raise AgentUnavailableError(f"agent unreachable: {exc!r}") from exc
        if response.is_error:
            raise AgentRejectedError(response.status_code, _detail(response))
        return response.json()


def _detail(response: httpx.Response) -> Any:
    try:
        return response.json().get("detail", response.text)
    except ValueError:
        return response.text
