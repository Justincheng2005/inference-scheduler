import asyncio
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import count
from logging import getLogger
from math import isfinite
from threading import Condition, Thread
from time import monotonic
from typing import Protocol, runtime_checkable

from .adaptive import AdaptiveBatching
from .config import (
    DEFAULT_BATCHING_TIMEOUT_SECONDS,
    DEFAULT_MAX_BATCH_SIZE,
    AdaptiveSettings,
    validate_adaptive_batch_size,
)

type Batch = tuple[tuple[int, bytes], ...]
type BatchResults = dict[int, str | None]


@dataclass(frozen=True)
class BatchExecution:
    results: BatchResults
    execution_seconds: float


class Worker(Protocol):
    def predict_batch(self, batch: Batch) -> BatchResults: ...

    def exit_diagnostic(self) -> str | None: ...

    def close(self) -> None: ...


@runtime_checkable
class TimedWorker(Worker, Protocol):
    @property
    def warmup_execution_seconds(self) -> Mapping[int, float]: ...

    def predict_timed_batch(self, batch: Batch) -> BatchExecution: ...


class QueueFullError(Exception):
    pass


class RequestDeadlineExceeded(Exception):
    pass


class WorkerUnavailable(Exception):
    pass


logger = getLogger(__name__)
_IDLE_EXIT_CHECK_SECONDS = 0.1


@dataclass
class PredictionTimings:
    queue_seconds: float | None = None
    worker_seconds: float | None = None


@dataclass(frozen=True)
class _Request:
    request_id: int
    image: bytes
    enqueued_at: float
    deadline: float
    timings: PredictionTimings | None = None


@dataclass
class _PendingResponse:
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future[str | None]


@dataclass
class _WorkerSlot:
    worker: Worker
    index: int
    alive: bool = True
    batch: tuple[_Request, ...] = ()
    failure: str | None = None


class InferenceScheduler:
    """Dispatch batches from a bounded FIFO queue to worker processes."""

    def __init__(
        self,
        workers: Sequence[Worker],
        *,
        queue_capacity: int,
        request_timeout_seconds: float,
        max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
        batching_timeout_seconds: float = DEFAULT_BATCHING_TIMEOUT_SECONDS,
        adaptive: AdaptiveSettings | None = None,
    ) -> None:
        if not workers:
            raise ValueError("At least one inference worker is required")
        if queue_capacity <= 0:
            raise ValueError("Queue capacity must be positive")
        if request_timeout_seconds <= 0:
            raise ValueError("Request timeout must be positive")
        if max_batch_size <= 0:
            raise ValueError("Maximum batch size must be positive")
        if not isfinite(batching_timeout_seconds) or batching_timeout_seconds <= 0:
            raise ValueError("Batching timeout must be finite and positive")
        if adaptive is not None:
            validate_adaptive_batch_size(max_batch_size)

        self._slots = [_WorkerSlot(worker, index) for index, worker in enumerate(workers)]
        self._queue: deque[_Request] = deque()
        self._pending: dict[int, _PendingResponse] = {}
        self._request_ids = count(1)
        self._queue_capacity = queue_capacity
        self._request_timeout_seconds = request_timeout_seconds
        self._max_batch_size = max_batch_size
        self._batching_timeout_seconds = batching_timeout_seconds
        self._adaptive = (
            AdaptiveBatching(
                adaptive,
                min(max_batch_size, queue_capacity),
                (
                    worker.warmup_execution_seconds
                    for worker in workers
                    if isinstance(worker, TimedWorker)
                ),
            )
            if adaptive is not None
            else None
        )
        self._condition = Condition()
        self._closing = False
        self._threads = [
            Thread(
                target=self._serve,
                args=(slot,),
                name=f"inference-worker-{slot.index}",
                daemon=True,
            )
            for slot in self._slots
        ]
        for thread in self._threads:
            thread.start()

    def benchmark_status(self) -> tuple[int, list[str]]:
        with self._condition:
            return len(self._queue), [
                diagnostic
                for slot in self._slots
                if (diagnostic := slot.failure or slot.worker.exit_diagnostic()) is not None
            ]

    async def predict(
        self, image: bytes, *, timings: PredictionTimings | None = None
    ) -> str | None:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[str | None] = loop.create_future()
        with self._condition:
            if self._closing or not any(slot.alive for slot in self._slots):
                raise WorkerUnavailable("Inference worker pool unavailable")
            now = monotonic()
            if self._adaptive is None:
                self._dispatch(now)
            else:
                self._discard_expired_queued_requests(now)
            if len(self._queue) >= self._queue_capacity:
                raise QueueFullError("Inference queue is full")
            request = _Request(
                next(self._request_ids), image, now, now + self._request_timeout_seconds,
                timings,
            )
            self._pending[request.request_id] = _PendingResponse(loop, future)
            self._queue.append(request)
            if self._adaptive is not None:
                self._adaptive.record_arrival(now)
            self._dispatch(now)
            self._condition.notify_all()

        try:
            return await asyncio.wait_for(
                future, timeout=request.deadline - monotonic()
            )
        except TimeoutError as error:
            self._expire(request.request_id)
            raise RequestDeadlineExceeded from error
        except asyncio.CancelledError:
            self._expire(request.request_id)
            raise

    def close(self) -> None:
        with self._condition:
            if self._closing:
                return
            self._closing = True
            self._condition.notify_all()

        for slot in self._slots:
            slot.worker.close()
        for thread in self._threads:
            thread.join(timeout=5)

    def _serve(self, slot: _WorkerSlot) -> None:
        while True:
            with self._condition:
                while not slot.batch and not self._closing:
                    diagnostic = slot.worker.exit_diagnostic()
                    if diagnostic is not None:
                        logger.error(
                            "Inference worker %s exited unexpectedly: %s",
                            slot.index,
                            diagnostic,
                        )
                        self._worker_failed(slot, diagnostic)
                        return
                    now = monotonic()
                    self._dispatch(now)
                    if slot.batch:
                        break
                    wait_seconds = _IDLE_EXIT_CHECK_SECONDS
                    if self._queue:
                        wait_seconds = min(
                            wait_seconds, self._batch_ready_at(now) - now
                        )
                    self._condition.wait(timeout=wait_seconds)
                if self._closing:
                    return
                now = monotonic()
                active = []
                for request in slot.batch:
                    if request.request_id in self._pending and request.deadline > now:
                        active.append(request)
                    else:
                        self._finish(request)
                if not active:
                    slot.batch = ()
                    self._dispatch(now)
                    continue

            batch = tuple((request.request_id, request.image) for request in active)
            try:
                execution_seconds = None
                needs_timing = self._adaptive is not None or any(
                    request.timings is not None for request in active
                )
                if needs_timing and isinstance(slot.worker, TimedWorker):
                    execution = slot.worker.predict_timed_batch(batch)
                    results = execution.results
                    execution_seconds = execution.execution_seconds
                else:
                    results = slot.worker.predict_batch(batch)
                if results.keys() != {request_id for request_id, _ in batch}:
                    raise RuntimeError("Worker returned results for mismatched request IDs")
            except Exception as error:
                diagnostic = f"Inference worker {slot.index} exited unexpectedly: {error}"
                with self._condition:
                    if self._closing:
                        return
                    logger.exception(diagnostic)
                    for request in active:
                        self._finish(request, error=WorkerUnavailable(diagnostic))
                    self._worker_failed(slot, diagnostic)
                return

            with self._condition:
                if self._closing:
                    return
                for request in active:
                    if request.timings is not None:
                        request.timings.worker_seconds = execution_seconds
                    self._finish(request, label=results[request.request_id])
                # Decode failures reduce the number of images in the forward pass.
                if (
                    self._adaptive is not None
                    and execution_seconds is not None
                    and all(label is not None for label in results.values())
                ):
                    self._adaptive.record_execution(len(batch), execution_seconds)
                slot.batch = ()
                self._dispatch(monotonic())

    def _dispatch(self, now: float) -> None:
        self._discard_expired_queued_requests(now)
        for slot in self._slots:
            if not self._queue:
                return
            if now < self._batch_ready_at(now):
                return
            if slot.alive and not slot.batch:
                size = min(len(self._queue), self._max_batch_size)
                slot.batch = tuple(self._queue.popleft() for _ in range(size))
                for request in slot.batch:
                    if request.timings is not None:
                        request.timings.queue_seconds = now - request.enqueued_at
                self._condition.notify_all()

    def _batch_ready_at(self, now: float) -> float:
        if len(self._queue) >= self._max_batch_size:
            return now
        oldest = self._queue[0]
        if self._adaptive is not None:
            return self._adaptive.ready_at(
                now, len(self._queue), oldest.enqueued_at, oldest.deadline
            )
        return oldest.enqueued_at + self._batching_timeout_seconds

    def _discard_expired_queued_requests(self, now: float) -> None:
        # A shared timeout makes FIFO order the same as deadline order.
        while self._queue and self._queue[0].deadline <= now:
            self._finish(self._queue.popleft())

    def _worker_failed(self, failed_slot: _WorkerSlot, diagnostic: str) -> None:
        failed_slot.alive = False
        failed_slot.failure = diagnostic
        failed_slot.batch = ()
        if any(slot.alive for slot in self._slots):
            return
        while self._queue:
            request = self._queue.popleft()
            diagnostic = f"All inference workers exited; request {request.request_id} was not processed"
            self._finish(request, error=WorkerUnavailable(diagnostic))

    def _finish(
        self,
        request: _Request,
        *,
        label: str | None = None,
        error: Exception | None = None,
    ) -> None:
        pending = self._pending.pop(request.request_id, None)
        if pending is None:
            return
        if request.deadline <= monotonic():
            error = RequestDeadlineExceeded()
        if error is not None:
            pending.loop.call_soon_threadsafe(_set_future_exception, pending.future, error)
        else:
            pending.loop.call_soon_threadsafe(_set_future_result, pending.future, label)

    def _expire(self, request_id: int) -> None:
        with self._condition:
            self._pending.pop(request_id, None)
            self._queue = deque(
                request for request in self._queue if request.request_id != request_id
            )
            self._condition.notify_all()


def _set_future_result(future: asyncio.Future[str | None], result: str | None) -> None:
    if not future.done():
        future.set_result(result)


def _set_future_exception(
    future: asyncio.Future[str | None], error: Exception
) -> None:
    if not future.done():
        future.set_exception(error)
