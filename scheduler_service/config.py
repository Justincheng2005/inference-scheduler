from dataclasses import dataclass
from math import isfinite
from os import getenv


DEFAULT_WORKER_COUNT = 2
DEFAULT_QUEUE_CAPACITY = 100
DEFAULT_REQUEST_TIMEOUT_SECONDS = 30.0
DEFAULT_STARTUP_TIMEOUT_SECONDS = 300.0
DEFAULT_MAX_BATCH_SIZE = 1
DEFAULT_BATCHING_TIMEOUT_SECONDS = 0.01
ADAPTIVE_BATCH_SIZES = (1, 2, 4, 8)


def validate_adaptive_batch_size(max_batch_size: int) -> None:
    limit = ADAPTIVE_BATCH_SIZES[-1]
    if max_batch_size > limit:
        raise ValueError(
            f"INFERENCE_MAX_BATCH_SIZE cannot exceed {limit} in adaptive mode"
        )


@dataclass(frozen=True)
class AdaptiveSettings:
    max_wait_seconds: float = 0.01
    arrival_alpha: float = 0.2
    execution_alpha: float = 0.2
    reserve_seconds: float = 0.005

    def __post_init__(self) -> None:
        for name, alpha in (
            ("INFERENCE_ADAPTIVE_ARRIVAL_ALPHA", self.arrival_alpha),
            ("INFERENCE_ADAPTIVE_EXECUTION_ALPHA", self.execution_alpha),
        ):
            if not 0 < alpha <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        for name, seconds in (
            ("INFERENCE_ADAPTIVE_MAX_WAIT_SECONDS", self.max_wait_seconds),
            ("INFERENCE_ADAPTIVE_RESERVE_SECONDS", self.reserve_seconds),
        ):
            if not isfinite(seconds) or seconds < 0:
                raise ValueError(f"{name} must be finite and nonnegative")

    @classmethod
    def from_environment(cls) -> "AdaptiveSettings":
        defaults = cls()
        return cls(
            max_wait_seconds=_number(
                "INFERENCE_ADAPTIVE_MAX_WAIT_SECONDS", defaults.max_wait_seconds
            ),
            arrival_alpha=_number(
                "INFERENCE_ADAPTIVE_ARRIVAL_ALPHA", defaults.arrival_alpha
            ),
            execution_alpha=_number(
                "INFERENCE_ADAPTIVE_EXECUTION_ALPHA", defaults.execution_alpha
            ),
            reserve_seconds=_number(
                "INFERENCE_ADAPTIVE_RESERVE_SECONDS", defaults.reserve_seconds
            ),
        )


@dataclass(frozen=True)
class Settings:
    worker_count: int = DEFAULT_WORKER_COUNT
    queue_capacity: int = DEFAULT_QUEUE_CAPACITY
    request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    worker_startup_timeout_seconds: float = DEFAULT_STARTUP_TIMEOUT_SECONDS
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE
    batching_timeout_seconds: float = DEFAULT_BATCHING_TIMEOUT_SECONDS
    adaptive: AdaptiveSettings | None = None
    benchmark_enabled: bool = False

    @classmethod
    def from_environment(cls) -> "Settings":
        policy = getenv("INFERENCE_BATCH_POLICY", "fixed")
        if policy not in ("fixed", "adaptive"):
            raise ValueError("INFERENCE_BATCH_POLICY must be fixed or adaptive")
        adaptive = AdaptiveSettings.from_environment() if policy == "adaptive" else None
        max_batch_size = _positive_integer(
            "INFERENCE_MAX_BATCH_SIZE",
            ADAPTIVE_BATCH_SIZES[-1] if adaptive else DEFAULT_MAX_BATCH_SIZE,
        )
        if adaptive is not None:
            validate_adaptive_batch_size(max_batch_size)
        return cls(
            worker_count=_positive_integer("INFERENCE_WORKER_COUNT", DEFAULT_WORKER_COUNT),
            queue_capacity=_positive_integer(
                "INFERENCE_QUEUE_CAPACITY", DEFAULT_QUEUE_CAPACITY
            ),
            request_timeout_seconds=_positive_number(
                "INFERENCE_REQUEST_TIMEOUT_SECONDS",
                DEFAULT_REQUEST_TIMEOUT_SECONDS,
            ),
            worker_startup_timeout_seconds=_positive_number(
                "INFERENCE_WORKER_STARTUP_TIMEOUT_SECONDS",
                DEFAULT_STARTUP_TIMEOUT_SECONDS,
            ),
            max_batch_size=max_batch_size,
            batching_timeout_seconds=_positive_number(
                "INFERENCE_BATCH_TIMEOUT_SECONDS", DEFAULT_BATCHING_TIMEOUT_SECONDS
            ),
            adaptive=adaptive,
            benchmark_enabled=getenv("INFERENCE_BENCHMARK") == "1",
        )


def _positive_integer(name: str, default: int) -> int:
    error_message = f"{name} must be a positive integer"
    try:
        value = int(getenv(name, str(default)))
    except ValueError as error:
        raise ValueError(error_message) from error
    if value <= 0:
        raise ValueError(error_message)
    return value


def _positive_number(name: str, default: float) -> float:
    value = _number(name, default)
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return value


def _number(name: str, default: float) -> float:
    try:
        return float(getenv(name, str(default)))
    except ValueError as error:
        raise ValueError(f"{name} must be a number") from error
