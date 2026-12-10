import asyncio

import pytest

from scheduler_service import scheduler as scheduler_module
from scheduler_service.scheduler import (
    Batch,
    BatchExecution,
    InferenceScheduler,
    PredictionTimings,
    QueueFullError,
    RequestDeadlineExceeded,
)
from tests.controlled_worker import ControlledWorker


def test_fixed_batch_only_uses_timed_worker_when_timings_are_requested() -> None:
    class TimingWorker(ControlledWorker):
        warmup_execution_seconds: dict[int, float] = {}

        def predict_timed_batch(self, batch: Batch) -> BatchExecution:
            return BatchExecution({request_id: "timed" for request_id, _ in batch}, 0.01)

    async def run() -> None:
        scheduler = InferenceScheduler(
            [TimingWorker()], queue_capacity=1, request_timeout_seconds=1
        )
        try:
            assert await scheduler.predict(b"untimed") == "untimed"

            timings = PredictionTimings()
            assert await scheduler.predict(b"image", timings=timings) == "timed"
            assert timings.queue_seconds is not None
            assert timings.worker_seconds == 0.01
        finally:
            scheduler.close()

    asyncio.run(run())


def test_fixed_batch_dispatches_at_size_cap_before_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(scheduler_module, "monotonic", lambda: 100.0)

    async def run() -> None:
        worker = ControlledWorker()
        scheduler = InferenceScheduler(
            [worker],
            queue_capacity=4,
            request_timeout_seconds=10,
            max_batch_size=2,
            batching_timeout_seconds=5,
        )
        try:
            first = asyncio.create_task(scheduler.predict(b"first"))
            await asyncio.sleep(0)
            second = asyncio.create_task(scheduler.predict(b"second"))
            assert await asyncio.wait_for(asyncio.gather(first, second), 1) == [
                "first",
                "second",
            ]
            assert worker.seen_batches == [(b"first", b"second")]
        finally:
            scheduler.close()

    asyncio.run(run())


def test_partial_batch_timeout_uses_the_oldest_original_enqueue_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    monkeypatch.setattr(scheduler_module, "monotonic", lambda: now)

    async def run() -> None:
        nonlocal now
        worker = ControlledWorker(blocked_image=b"first")
        scheduler = InferenceScheduler(
            [worker],
            queue_capacity=4,
            request_timeout_seconds=10,
            max_batch_size=3,
            batching_timeout_seconds=5,
        )
        try:
            first = asyncio.create_task(scheduler.predict(b"first"))
            await asyncio.sleep(0)
            now = 104.0
            second = asyncio.create_task(scheduler.predict(b"second"))
            await asyncio.sleep(0)
            assert not await asyncio.to_thread(worker.started.wait, 0.05)

            now = 105.0
            assert await asyncio.to_thread(worker.started.wait, 1)
            worker.release.set()
            assert await asyncio.gather(first, second) == ["first", "second"]
            assert worker.seen_batches == [(b"first", b"second")]
        finally:
            scheduler.close()

    asyncio.run(run())


def test_partial_batch_dispatches_after_timeout_when_a_busy_worker_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    monkeypatch.setattr(scheduler_module, "monotonic", lambda: now)

    async def run() -> None:
        nonlocal now
        worker = ControlledWorker(blocked_image=b"active")
        scheduler = InferenceScheduler(
            [worker],
            queue_capacity=4,
            request_timeout_seconds=10,
            max_batch_size=2,
            batching_timeout_seconds=5,
        )
        try:
            active = asyncio.create_task(scheduler.predict(b"active"))
            companion = asyncio.create_task(scheduler.predict(b"companion"))
            assert await asyncio.to_thread(worker.started.wait, 1)

            now = 101.0
            queued = asyncio.create_task(scheduler.predict(b"queued"))
            await asyncio.sleep(0)
            now = 106.0
            assert worker.seen_batches == [(b"active", b"companion")]

            worker.release.set()
            assert await asyncio.wait_for(asyncio.gather(active, companion, queued), 1) == [
                "active",
                "companion",
                "queued",
            ]
            assert worker.seen_batches == [(b"active", b"companion"), (b"queued",)]
        finally:
            scheduler.close()

    asyncio.run(run())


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
