import asyncio

import pytest

from scheduler_service import scheduler as scheduler_module
from scheduler_service.config import AdaptiveSettings
from scheduler_service.scheduler import Batch, BatchResults, InferenceScheduler
from tests.controlled_worker import ControlledWorker


class TimedWorker(ControlledWorker):
    def __init__(
        self, warmup: dict[int, float], *, blocked_image: bytes | None = None
    ) -> None:
        super().__init__(blocked_image=blocked_image)
        self.warmup_execution_seconds = warmup
        self.last_execution_seconds = 0.2

    def predict_batch(self, batch: Batch) -> BatchResults:
        results = super().predict_batch(batch)
        if any(image == b"invalid" for _, image in batch):
            self.last_execution_seconds = 0.01
            for request_id, image in batch:
                if image == b"invalid":
                    results[request_id] = None
        else:
            self.last_execution_seconds = 0.2
        return results


@pytest.mark.parametrize("seed", [b"valid", b"invalid"])
def test_adaptive_waits_for_the_next_beneficial_candidate(
    monkeypatch: pytest.MonkeyPatch, seed: bytes
) -> None:
    now = 100.0
    monkeypatch.setattr(scheduler_module, "monotonic", lambda: now)

    async def run() -> None:
        nonlocal now
        worker = TimedWorker({1: 0.2, 2: 0.3, 4: 1.0}, blocked_image=b"first")
        scheduler = InferenceScheduler(
            [worker],
            queue_capacity=8,
            request_timeout_seconds=10,
            max_batch_size=4,
            adaptive=AdaptiveSettings(max_wait_seconds=5, execution_alpha=1),
        )
        try:
            assert await asyncio.wait_for(scheduler.predict(seed), 1) == (
                "valid" if seed == b"valid" else None
            )
            now = 101.0
            first = asyncio.create_task(scheduler.predict(b"first"))
            # Two improves per-image cost. Four does not, and the rejected
            # image's short execution must not overwrite the singleton estimate.
            assert not await asyncio.to_thread(worker.started.wait, 0.05)

            now = 101.5
            second = asyncio.create_task(scheduler.predict(b"second"))
            assert await asyncio.to_thread(worker.started.wait, 1)
            worker.release.set()
            assert await asyncio.wait_for(asyncio.gather(first, second), 1) == [
                "first",
                "second",
            ]
            assert worker.seen_batches == [(seed,), (b"first", b"second")]
        finally:
            scheduler.close()

    asyncio.run(run())


def test_adaptive_dispatches_without_an_arrival_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(scheduler_module, "monotonic", lambda: 100.0)

    async def run() -> None:
        worker = TimedWorker({1: 0.2, 2: 0.3})
        scheduler = InferenceScheduler(
            [worker],
            queue_capacity=8,
            request_timeout_seconds=10,
            max_batch_size=2,
            adaptive=AdaptiveSettings(max_wait_seconds=5),
        )
        try:
            assert await asyncio.wait_for(scheduler.predict(b"first"), 1) == "first"
            assert worker.seen_batches == [(b"first",)]
        finally:
            scheduler.close()

    asyncio.run(run())


@pytest.mark.parametrize("reach_size_cap", [True, False])
def test_adaptive_reconsiders_on_arrival_and_preserves_the_original_wait_cap(
    monkeypatch: pytest.MonkeyPatch, reach_size_cap: bool
) -> None:
    now = 100.0
    monkeypatch.setattr(scheduler_module, "monotonic", lambda: now)

    async def run() -> None:
        nonlocal now
        worker = TimedWorker({1: 0.2, 2: 0.3, 3: 0.4, 4: 0.4, 8: 0.5})
        scheduler = InferenceScheduler(
            [worker],
            queue_capacity=8,
            request_timeout_seconds=10,
            max_batch_size=4,
            adaptive=AdaptiveSettings(max_wait_seconds=1.25),
        )
        try:
            await asyncio.wait_for(scheduler.predict(b"seed"), 1)
            pending = []
            for timestamp, image in ((101.0, b"a"), (101.5, b"b"), (101.75, b"c")):
                now = timestamp
                pending.append(asyncio.create_task(scheduler.predict(image)))
                await asyncio.sleep(0)
            assert worker.seen_batches == [(b"seed",)]

            if reach_size_cap:
                now = 102.0
                pending.append(asyncio.create_task(scheduler.predict(b"d")))
                expected = ["a", "b", "c", "d"]
            else:
                # No new arrival. The timer must release a partial batch of three.
                now = 102.25
                expected = ["a", "b", "c"]
            assert await asyncio.wait_for(asyncio.gather(*pending), 1) == expected
            assert worker.seen_batches == [
                (b"seed",),
                tuple(label.encode() for label in expected),
            ]
        finally:
            scheduler.close()

    asyncio.run(run())


@pytest.mark.parametrize(
    ("warmup", "timeout", "reserve"),
    [
        ({1: 0.2}, 10.0, 0.0),
        ({1: 0.2, 2: 0.4}, 10.0, 0.0),
        ({1: 0.2, 2: 0.3}, 1.5, 0.25),
    ],
    ids=["missing-size-estimate", "no-per-image-gain", "deadline-reserve"],
)
def test_adaptive_dispatches_when_waiting_is_not_justified(
    monkeypatch: pytest.MonkeyPatch,
    warmup: dict[int, float],
    timeout: float,
    reserve: float,
) -> None:
    now = 100.0
    monkeypatch.setattr(scheduler_module, "monotonic", lambda: now)

    async def run() -> None:
        nonlocal now
        worker = TimedWorker(warmup)
        scheduler = InferenceScheduler(
            [worker],
            queue_capacity=8,
            request_timeout_seconds=timeout,
            max_batch_size=2,
            adaptive=AdaptiveSettings(max_wait_seconds=5, reserve_seconds=reserve),
        )
        try:
            await asyncio.wait_for(scheduler.predict(b"seed"), 1)
            now = 101.0
            assert await asyncio.wait_for(scheduler.predict(b"next"), 1) == "next"
            assert worker.seen_batches == [(b"seed",), (b"next",)]
        finally:
            scheduler.close()

    asyncio.run(run())
