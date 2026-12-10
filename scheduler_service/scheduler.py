import asyncio
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import count
from logging import getLogger
from threading import Condition, Thread
from time import monotonic
from typing import Protocol


class Worker(Protocol):
    def predict(self, request_id: int, image: bytes) -> tuple[int, str | None]: ...

    def exit_diagnostic(self) -> str | None: ...

    def close(self) -> None: ...


class QueueFullError(Exception):
    pass


class RequestDeadlineExceeded(Exception):
    pass


class WorkerUnavailable(Exception):
    pass


logger = getLogger(__name__)
_IDLE_EXIT_CHECK_SECONDS = 0.1


@dataclass(frozen=True)
class _Request:
    request_id: int
    image: bytes
    deadline: float


@dataclass
class _PendingResponse:
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future[str | None]


@dataclass
class _WorkerSlot:
    worker: Worker
    index: int
    busy: bool = False
    alive: bool = True
    request: _Request | None = None


class InferenceScheduler:
    """Dispatch individual requests from a bounded FIFO queue to worker processes."""

    def __init__(
        self,
        workers: Sequence[Worker],
        *,
        queue_capacity: int,
        request_timeout_seconds: float,
    ) -> None:
        if not workers:
            raise ValueError("At least one inference worker is required")
        if queue_capacity <= 0:
            raise ValueError("Queue capacity must be positive")
        if request_timeout_seconds <= 0:
            raise ValueError("Request timeout must be positive")

        self._slots = [_WorkerSlot(worker, index) for index, worker in enumerate(workers)]
        self._queue: deque[_Request] = deque()
        self._pending: dict[int, _PendingResponse] = {}
        self._request_ids = count(1)
        self._queue_capacity = queue_capacity
        self._request_timeout_seconds = request_timeout_seconds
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

    async def predict(self, image: bytes) -> str | None:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[str | None] = loop.create_future()
        with self._condition:
            if self._closing or not any(slot.alive for slot in self._slots):
                raise WorkerUnavailable("Inference worker pool unavailable")
            now = monotonic()
            self._discard_expired_queued_requests(now)
            idle_slot = next(
                (slot for slot in self._slots if slot.alive and not slot.busy), None
            )
            if idle_slot is None and len(self._queue) >= self._queue_capacity:
                raise QueueFullError("Inference queue is full")
            request = _Request(
                next(self._request_ids), image, now + self._request_timeout_seconds
            )
            self._pending[request.request_id] = _PendingResponse(loop, future)
            if idle_slot is None:
                self._queue.append(request)
            else:
                idle_slot.busy = True
                idle_slot.request = request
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
                while slot.request is None and not self._closing:
                    diagnostic = slot.worker.exit_diagnostic()
                    if diagnostic is not None:
                        logger.error(
                            "Inference worker %s exited unexpectedly: %s",
                            slot.index,
                            diagnostic,
                        )
                        self._worker_failed(slot)
                        return
                    self._condition.wait_for(
                        lambda: slot.request is not None or self._closing,
                        timeout=_IDLE_EXIT_CHECK_SECONDS,
                    )
                if self._closing:
                    return
                request = slot.request
                assert request is not None
                slot.request = None
                if (
                    request.request_id not in self._pending
                    or request.deadline <= monotonic()
                ):
                    self._finish(request)
                    self._assign_next_request(slot)
                    continue

            try:
                response_id, label = slot.worker.predict(request.request_id, request.image)
                if response_id != request.request_id:
                    raise RuntimeError(
                        f"Worker returned request {response_id} for request {request.request_id}"
                    )
            except Exception as error:
                diagnostic = f"Inference worker {slot.index} exited unexpectedly: {error}"
                with self._condition:
                    if self._closing:
                        return
                    logger.exception(diagnostic)
                    self._finish(request, error=WorkerUnavailable(diagnostic))
                    self._worker_failed(slot)
                return

            with self._condition:
                if self._closing:
                    return
                self._finish(request, label=label)
                self._assign_next_request(slot)

    def _assign_next_request(self, slot: _WorkerSlot) -> None:
        self._discard_expired_queued_requests(monotonic())
        slot.request = self._queue.popleft() if self._queue else None
        slot.busy = slot.request is not None

    def _discard_expired_queued_requests(self, now: float) -> None:
        # A shared timeout makes FIFO order the same as deadline order.
        while self._queue and self._queue[0].deadline <= now:
            self._finish(self._queue.popleft())

    def _worker_failed(self, failed_slot: _WorkerSlot) -> None:
        failed_slot.alive = False
        failed_slot.busy = False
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


def _set_future_result(future: asyncio.Future[str | None], result: str | None) -> None:
    if not future.done():
        future.set_result(result)


def _set_future_exception(
    future: asyncio.Future[str | None], error: Exception
) -> None:
    if not future.done():
        future.set_exception(error)
