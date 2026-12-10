import asyncio
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import ceil, isfinite
from random import Random
from statistics import mean
from typing import Literal

import httpx2

Outcome = Literal[
    "success", "missed", "rejected", "server_unavailable", "server_timeout",
    "client_timeout", "http_error", "transport_error", "drain_timeout",
]


@dataclass(frozen=True)
class ScheduledSend:
    scheduled_at_seconds: float
    image_index: int


@dataclass(frozen=True)
class Burst:
    on_seconds: float
    off_seconds: float


@dataclass(frozen=True)
class SendResult:
    scheduled_at_seconds: float
    image_index: int
    sent_at_seconds: float | None
    completed_at_seconds: float | None
    outcome: Outcome
    status_code: int | None = None
    error: str | None = None
    attempted_at_seconds: float | None = None
    server_timing: str | None = None
    body_written_at_seconds: float | None = None


@dataclass(frozen=True)
class ReplayReport:
    sends: list[SendResult]
    successful: int
    missed: int
    failures: dict[str, int]
    successful_completions_per_second: float
    mean_latency_seconds: float | None
    p95_latency_seconds: float | None
    started_monotonic: float
    warmup_sends: list[SendResult]
    drain_outcomes: dict[str, int]


def plan_sends(
    *,
    rate: float,
    duration_seconds: float,
    seed: int,
    image_count: int,
    burst: Burst | None = None,
) -> tuple[ScheduledSend, ...]:
    """Generate Poisson arrivals and cycle through shuffled CIFAR-10 indices."""
    if not isfinite(rate) or rate <= 0:
        raise ValueError("rate must be finite and positive")
    if not isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("duration must be finite and positive")
    if image_count <= 0:
        raise ValueError("at least one image is required")

    active_rate = rate
    if burst is not None:
        on = burst.on_seconds
        off = burst.off_seconds
        if any(not isfinite(length) or length <= 0 for length in (on, off)):
            raise ValueError("burst on and off durations must be finite and positive")
        active_rate = rate * ((on + off) / on)
        if not isfinite(active_rate):
            raise ValueError("burst arrival rate must be finite")

    arrivals = Random(seed)
    image_order = Random(seed + 1)
    indices = list(range(image_count))
    active_time = 0.0
    schedule: list[ScheduledSend] = []
    while True:
        active_time += arrivals.expovariate(active_rate)
        if active_time >= duration_seconds:
            return tuple(schedule)
        scheduled_at = active_time
        if burst is not None:
            # Insert the quiet intervals between consecutive active windows.
            cycles, within_burst = divmod(active_time, on)
            scheduled_at = cycles * (on + off) + within_burst
            if scheduled_at >= duration_seconds:
                return tuple(schedule)

        index_in_cycle = len(schedule) % image_count
        if index_in_cycle == 0:
            image_order.shuffle(indices)
        schedule.append(ScheduledSend(scheduled_at, indices[index_in_cycle]))


def _is_queue_rejection(response: httpx2.Response) -> bool:
    return response.headers.get("X-Inference-Error") == "queue_full"


def send_is_late(
    scheduled_at: float,
    observed_at: float,
    *,
    warmup_end: float,
    measurement_end: float,
    tolerance: float | None,
) -> bool:
    window_end = warmup_end if scheduled_at < warmup_end else measurement_end
    return observed_at >= window_end or (
        tolerance is not None and observed_at - scheduled_at > tolerance
    )


async def replay(
    client: httpx2.AsyncClient,
    endpoint: str,
    schedule: Sequence[ScheduledSend],
    images: Mapping[int, bytes],
    *,
    duration_seconds: float,
    request_timeout_seconds: float,
    send_tolerance_seconds: float | None = None,
    warmup_seconds: float = 0,
    drain_seconds: float | None = None,
    measure_transport: bool = False,
) -> ReplayReport:
    """Replay offsets from trial start, with measurement immediately after warmup."""
    clock = asyncio.get_running_loop().time
    start = clock()
    measurement_end = warmup_seconds + duration_seconds
    drain_end = None if drain_seconds is None else start + measurement_end + drain_seconds

    async def send(entry: ScheduledSend) -> SendResult:
        scheduled_at = entry.scheduled_at_seconds
        image_index = entry.image_index
        image = images[image_index]
        attempted_at = clock() - start
        if send_is_late(
            scheduled_at, attempted_at, warmup_end=warmup_seconds,
            measurement_end=measurement_end, tolerance=send_tolerance_seconds,
        ):
            return SendResult(
                scheduled_at, image_index, None, None, "missed",
                attempted_at_seconds=attempted_at,
            )

        sent_at: float | None = None if measure_transport else attempted_at
        body_written_at: float | None = None

        async def trace(event: str, _info: object) -> None:
            nonlocal sent_at, body_written_at
            if event.endswith(".send_request_headers.complete") and sent_at is None:
                sent_at = clock() - start
            elif event.endswith(".send_request_body.complete"):
                body_written_at = clock() - start

        status_code = None
        error = None
        server_timing = None
        outcome: Outcome
        deadline = start + attempted_at + request_timeout_seconds
        drain_limited = drain_end is not None and drain_end <= deadline
        if drain_end is not None:
            deadline = min(deadline, drain_end)
        try:
            async with asyncio.timeout_at(deadline):
                response = await client.post(
                    endpoint, content=image, headers={"Content-Type": "image/png"},
                    extensions={"trace": trace} if measure_transport else None,
                )
        except TimeoutError:
            completed_at = clock() - start
            outcome = "drain_timeout" if drain_limited else "client_timeout"
            error = "Drain ended" if drain_limited else "Client request deadline exceeded"
        except httpx2.TimeoutException as exc:
            completed_at = clock() - start
            outcome = "client_timeout"
            error = str(exc) or "Client request deadline exceeded"
        except httpx2.RequestError as exc:
            completed_at = clock() - start
            outcome = "transport_error"
            error = str(exc)
        else:
            completed_at = clock() - start
            status_code = response.status_code
            server_timing = response.headers.get("Server-Timing")
            if response.is_success:
                outcome = "success"
            elif status_code == 503:
                outcome = "rejected" if _is_queue_rejection(response) else "server_unavailable"
            elif status_code == 504:
                outcome = "server_timeout"
            else:
                outcome = "http_error"
            if outcome != "success":
                error = response.text

        if completed_at >= deadline - start:
            # The transport may finish before a delayed event-loop timer runs.
            outcome = "drain_timeout" if drain_limited else "client_timeout"
            status_code = None
            server_timing = None
            error = "Drain ended" if drain_limited else "Client request deadline exceeded"

        return SendResult(
            scheduled_at, image_index, sent_at, completed_at, outcome,
            status_code, error, attempted_at, server_timing, body_written_at,
        )

    tasks: list[asyncio.Task[SendResult]] = []
    async with asyncio.TaskGroup() as group:
        for entry in schedule:
            await asyncio.sleep(max(0, start + entry.scheduled_at_seconds - clock()))
            tasks.append(group.create_task(send(entry)))

    if drain_end is not None:
        await asyncio.sleep(max(0, drain_end - clock()))

    results = [task.result() for task in tasks]
    warmup_sends = [result for result in results if result.scheduled_at_seconds < warmup_seconds]
    sends = [result for result in results if result.scheduled_at_seconds >= warmup_seconds]
    failures: Counter[str] = Counter()
    drain_outcomes: Counter[str] = Counter()
    missed = 0
    completed_in_window = 0
    latencies = []
    for result in results:
        completed_at = result.completed_at_seconds
        if completed_at is None:
            continue
        if completed_at >= measurement_end:
            drain_outcomes[result.outcome] += 1
        elif completed_at >= warmup_seconds and result.outcome == "success":
            completed_in_window += 1

    for result in sends:
        if result.outcome == "missed":
            missed += 1
        elif result.outcome != "success":
            failures[result.outcome] += 1
        else:
            latency_start = result.sent_at_seconds
            if latency_start is None:
                latency_start = result.attempted_at_seconds
            assert latency_start is not None
            assert result.completed_at_seconds is not None
            latencies.append(result.completed_at_seconds - latency_start)
    latencies.sort()
    return ReplayReport(
        sends=sends,
        successful=len(latencies),
        missed=missed,
        failures=dict(failures),
        successful_completions_per_second=completed_in_window / duration_seconds,
        mean_latency_seconds=mean(latencies) if latencies else None,
        p95_latency_seconds=latencies[ceil(0.95 * len(latencies)) - 1]
        if latencies
        else None,
        started_monotonic=start,
        warmup_sends=warmup_sends,
        drain_outcomes=dict(drain_outcomes),
    )
