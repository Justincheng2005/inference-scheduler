import asyncio
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import count
from logging import getLogger
from threading import Condition, Thread
from typing import Protocol


class Worker(Protocol):
    def predict(self, request_id: int, image: bytes) -> tuple[int, str | None]: ...

    def close(self) -> None: ...


class QueueFullError(Exception):
    pass


class RequestDeadlineExceeded(Exception):
    pass


class WorkerUnavailable(Exception):
    pass


logger = getLogger(__name__)


@dataclass(frozen=True)
class _Request:
    request_id: int
    image: bytes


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
        request = _Request(next(self._request_ids), image)

        with self._condition:
            if self._closing or not any(slot.alive for slot in self._slots):
                raise WorkerUnavailable("Inference worker pool unavailable")
            idle_slot = next(
                (slot for slot in self._slots if slot.alive and not slot.busy), None
            )
            if idle_slot is None and len(self._queue) >= self._queue_capacity:
                raise QueueFullError("Inference queue is full")
            self._pending[request.request_id] = _PendingResponse(loop, future)
            if idle_slot is None:
                self._queue.append(request)
            else:
                idle_slot.busy = True
                idle_slot.request = request
            self._condition.notify_all()

        try:
            return await asyncio.wait_for(
                asyncio.shield(future), timeout=self._request_timeout_seconds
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
                    self._condition.wait()
                if self._closing:
                    return
                request = slot.request
                slot.request = None

            assert request is not None
            try:
                response_id, label = slot.worker.predict(request.request_id, request.image)
                if response_id != request.request_id:
                    raise RuntimeError(
                        f"Worker returned request {response_id} for request {request.request_id}"
                    )
            except Exception as error:
                diagnostic = f"Inference worker {slot.index} exited unexpectedly: {error}"
                logger.exception(diagnostic)
                self._finish(request.request_id, error=WorkerUnavailable(diagnostic))
                self._worker_failed(slot)
                return

            self._finish(request.request_id, label=label)
            with self._condition:
                slot.busy = False
                if self._closing:
                    return
                if self._queue:
                    slot.request = self._queue.popleft()
                    slot.busy = True
                self._condition.notify_all()

    def _worker_failed(self, failed_slot: _WorkerSlot) -> None:
        failed_requests: list[tuple[int, _PendingResponse]] = []
        with self._condition:
            failed_slot.alive = False
            failed_slot.busy = False
            if not any(slot.alive for slot in self._slots):
                while self._queue:
                    request = self._queue.popleft()
                    pending = self._pending.pop(request.request_id, None)
                    if pending is not None:
                        failed_requests.append((request.request_id, pending))
            self._condition.notify_all()

        for request_id, pending in failed_requests:
            diagnostic = f"All inference workers exited; request {request_id} was not processed"
            pending.loop.call_soon_threadsafe(
                _set_future_exception, pending.future, WorkerUnavailable(diagnostic)
            )

    def _finish(
        self,
        request_id: int,
        *,
        label: str | None = None,
        error: Exception | None = None,
    ) -> None:
        with self._condition:
            pending = self._pending.pop(request_id, None)
        if pending is None:
            return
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
