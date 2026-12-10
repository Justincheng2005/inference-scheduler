import asyncio
from threading import Event

import pytest

from scheduler_service.scheduler import (
    InferenceScheduler,
    QueueFullError,
    RequestDeadlineExceeded,
)


class ControlledWorker:
    def __init__(self, *, blocked_image: bytes | None = None) -> None:
        self.blocked_image = blocked_image
        self.started = Event()
        self.release = Event()
        self.seen: list[bytes] = []

    def predict(self, request_id: int, image: bytes) -> tuple[int, str | None]:
        self.seen.append(image)
        if image == self.blocked_image:
            self.started.set()
            if not self.release.wait(timeout=2):
                raise TimeoutError("test worker was not released")
        return request_id, image.decode("ascii")

    def close(self) -> None:
        self.release.set()


def test_concurrent_requests_keep_their_results_when_workers_finish_out_of_order() -> None:
    async def run() -> None:
        slow_worker = ControlledWorker(blocked_image=b"slow")
        fast_worker = ControlledWorker()
        scheduler = InferenceScheduler(
            [slow_worker, fast_worker], queue_capacity=2, request_timeout_seconds=1
        )
        try:
            slow = asyncio.create_task(scheduler.predict(b"slow"))
            assert await asyncio.to_thread(slow_worker.started.wait, 1)

            fast = asyncio.create_task(scheduler.predict(b"fast"))
            assert await fast == "fast"
            slow_worker.release.set()
            assert await slow == "slow"
        finally:
            slow_worker.release.set()
            scheduler.close()

    asyncio.run(run())


def test_full_waiting_queue_rejects_new_request_without_affecting_accepted_work() -> None:
    async def run() -> None:
        worker = ControlledWorker(blocked_image=b"active")
        scheduler = InferenceScheduler(
            [worker], queue_capacity=1, request_timeout_seconds=1
        )
        try:
            active = asyncio.create_task(scheduler.predict(b"active"))
            assert await asyncio.to_thread(worker.started.wait, 1)
            queued = asyncio.create_task(scheduler.predict(b"queued"))
            await asyncio.sleep(0)

            with pytest.raises(QueueFullError):
                await scheduler.predict(b"rejected")

            worker.release.set()
            assert await active == "active"
            assert await queued == "queued"
            assert worker.seen == [b"active", b"queued"]
        finally:
            worker.release.set()
            scheduler.close()

    asyncio.run(run())


def test_deadline_removes_expired_queued_request_before_worker_dispatch() -> None:
    async def run() -> None:
        worker = ControlledWorker(blocked_image=b"active")
        scheduler = InferenceScheduler(
            [worker], queue_capacity=2, request_timeout_seconds=0.05
        )
        try:
            active = asyncio.create_task(scheduler.predict(b"active"))
            assert await asyncio.to_thread(worker.started.wait, 1)
            expired = asyncio.create_task(scheduler.predict(b"expired"))
            with pytest.raises(RequestDeadlineExceeded):
                await active
            with pytest.raises(RequestDeadlineExceeded):
                await expired

            worker.release.set()
            await asyncio.sleep(0.01)
            assert worker.seen == [b"active"]
        finally:
            worker.release.set()
            scheduler.close()

    asyncio.run(run())
