from collections.abc import Iterable, Mapping
from math import isfinite
from statistics import mean

from .config import ADAPTIVE_BATCH_SIZES, AdaptiveSettings


class AdaptiveBatching:
    """Estimate the next useful batch size from arrivals and worker timings."""

    def __init__(
        self,
        settings: AdaptiveSettings,
        max_batch_size: int,
        warmup: Iterable[Mapping[int, float]],
    ) -> None:
        self._settings = settings
        self._candidates = tuple(
            size for size in ADAPTIVE_BATCH_SIZES if size <= max_batch_size
        )
        samples: dict[int, list[float]] = {}
        for worker_samples in warmup:
            for size, seconds in worker_samples.items():
                if isfinite(seconds) and seconds > 0:
                    samples.setdefault(size, []).append(seconds)
        self._execution = {size: mean(values) for size, values in samples.items()}
        self._last_arrival: float | None = None
        self._arrival_interval: float | None = None

    def record_arrival(self, now: float) -> None:
        if self._last_arrival is not None:
            self._arrival_interval = _smooth(
                self._arrival_interval, now - self._last_arrival, self._settings.arrival_alpha
            )
        self._last_arrival = now

    def record_execution(self, size: int, seconds: float) -> None:
        if isfinite(seconds) and seconds > 0:
            self._execution[size] = _smooth(
                self._execution.get(size), seconds, self._settings.execution_alpha
            )

    def ready_at(
        self, now: float, size: int, enqueued_at: float, deadline: float
    ) -> float:
        candidate = next((target for target in self._candidates if target > size), None)
        if (
            candidate is None
            or self._arrival_interval is None
            or self._last_arrival is None
        ):
            return now
        current_execution_seconds = self._execution.get(size)
        candidate_execution_seconds = self._execution.get(candidate)
        if (
            current_execution_seconds is None
            or candidate_execution_seconds is None
            or candidate_execution_seconds / candidate >= current_execution_seconds / size
        ):
            return now

        fill_at = self._last_arrival + (candidate - size) * self._arrival_interval
        if fill_at + candidate_execution_seconds + self._settings.reserve_seconds > deadline:
            return now
        return max(now, min(fill_at, enqueued_at + self._settings.max_wait_seconds))


def _smooth(previous: float | None, sample: float, alpha: float) -> float:
    return sample if previous is None else previous + alpha * (sample - previous)
