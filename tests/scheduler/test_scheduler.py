import asyncio

import pytest

from scheduler_service import scheduler as scheduler_module
from scheduler_service.scheduler import (
    InferenceScheduler,
    QueueFullError,
    RequestDeadlineExceeded,
)
from tests.controlled_worker import ControlledWorker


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


def test_expired_queue_entry_frees_capacity_before_timeout_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    monkeypatch.setattr(scheduler_module, "monotonic", lambda: now)

    async def run() -> None:
        nonlocal now
        worker = ControlledWorker(blocked_image=b"active")
        scheduler = InferenceScheduler(
            [worker], queue_capacity=1, request_timeout_seconds=10
        )
        try:
            active = asyncio.create_task(scheduler.predict(b"active"))
            assert await asyncio.to_thread(worker.started.wait, 1)
            expired = asyncio.create_task(scheduler.predict(b"expired"))
            await asyncio.sleep(0)

            now += 11
            fresh = asyncio.create_task(scheduler.predict(b"fresh"))
            with pytest.raises(RequestDeadlineExceeded):
                await asyncio.wait_for(expired, timeout=1)
            worker.release.set()
            assert await fresh == "fresh"
            with pytest.raises(RequestDeadlineExceeded):
                await active
            assert worker.seen == [b"active", b"fresh"]
        finally:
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


def test_worker_skips_expired_queue_entries_before_timeout_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    monkeypatch.setattr(scheduler_module, "monotonic", lambda: now)

    async def run() -> None:
        nonlocal now
        worker = ControlledWorker(blocked_image=b"active")
        scheduler = InferenceScheduler(
            [worker], queue_capacity=2, request_timeout_seconds=10
        )
        try:
            active = asyncio.create_task(scheduler.predict(b"active"))
            assert await asyncio.to_thread(worker.started.wait, 1)
            expired = asyncio.create_task(scheduler.predict(b"expired"))
            await asyncio.sleep(0)

            now += 5
            fresh = asyncio.create_task(scheduler.predict(b"fresh"))
            await asyncio.sleep(0)

            now += 6
            worker.release.set()
            assert await fresh == "fresh"
            assert worker.seen == [b"active", b"fresh"]
            with pytest.raises(RequestDeadlineExceeded):
                await active
            with pytest.raises(RequestDeadlineExceeded):
                await expired
        finally:
            worker.release.set()
            scheduler.close()

    asyncio.run(run())
