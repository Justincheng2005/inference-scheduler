import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

import httpx2

from scheduler_service.process_samples import BenchmarkStatus, ProcessSample, sample_processes

from .replay import ReplayReport


@dataclass
class TrialSample:
    monotonic_seconds: float
    status_received_monotonic_seconds: float | None = None
    service_id: str | None = None
    api_pid: int | None = None
    worker_pids: list[int] = field(default_factory=list)
    queue_depth: int | None = None
    worker_failures: list[str] = field(default_factory=list)
    processes: list[ProcessSample] = field(default_factory=list)
    error: str | None = None


def invalid_reasons(samples: list[TrialSample], invalid_service_id: str | None) -> list[str]:
    reasons = {reason for sample in samples for reason in sample.worker_failures}
    reasons.update(sample.error for sample in samples if sample.error is not None)
    service_ids = {sample.service_id for sample in samples if sample.service_id is not None}
    if len(service_ids) > 1:
        reasons.add("Service restarted during the trial")
    if invalid_service_id is not None and invalid_service_id in service_ids:
        reasons.add("Restart the invalid service before starting another trial")
    return sorted(reasons)


async def monitor_trial(
    client: httpx2.AsyncClient,
    endpoint: str,
    run_replay: Callable[[], Awaitable[ReplayReport]],
    samples: list[TrialSample],
    include_processes: bool,
    invalid_service_id: str | None,
) -> ReplayReport | None:
    status_url = httpx2.URL(endpoint).copy_with(path="/benchmark/status", query=None)
    local_processes = include_processes and status_url.host in ("localhost", "127.0.0.1", "::1")
    server_processes = include_processes and not local_processes
    if server_processes:
        status_url = status_url.copy_merge_params({"processes": "true"})
    clock = asyncio.get_running_loop().time

    async def sample() -> None:
        reading = TrialSample(clock())
        samples.append(reading)
        try:
            response = await client.get(status_url, timeout=2)
            reading.status_received_monotonic_seconds = clock()
            response.raise_for_status()
            status = BenchmarkStatus.model_validate(response.json())
            reading.service_id = status.service_id
            reading.api_pid = status.api_pid
            reading.worker_pids = status.worker_pids
            reading.queue_depth = status.queue_depth
            reading.worker_failures = status.worker_failures
            if local_processes:
                reading.processes = await sample_processes([status.api_pid, *status.worker_pids])
            elif server_processes:
                if status.processes is None:
                    raise ValueError(status.process_error or "Service did not return process samples")
                reading.processes = status.processes
        except (httpx2.HTTPError, OSError, ValueError) as error:
            reading.error = f"Benchmark sampling failed: {error}"

    await sample()
    if invalid_reasons(samples, invalid_service_id):
        return None

    done = asyncio.Event()

    async def monitor() -> None:
        while True:
            try:
                await asyncio.wait_for(done.wait(), timeout=0.5)
                return
            except TimeoutError:
                await sample()

    async with asyncio.TaskGroup() as group:
        group.create_task(monitor())
        try:
            report = await run_replay()
        finally:
            done.set()
    await sample()
    return report
