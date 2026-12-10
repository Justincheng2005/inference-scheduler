from dataclasses import dataclass
from math import isfinite
from os import getenv


DEFAULT_WORKER_COUNT = 2
DEFAULT_QUEUE_CAPACITY = 100
DEFAULT_REQUEST_TIMEOUT_SECONDS = 30.0
DEFAULT_STARTUP_TIMEOUT_SECONDS = 300.0
DEFAULT_MAX_BATCH_SIZE = 1
DEFAULT_BATCHING_TIMEOUT_SECONDS = 0.01


@dataclass(frozen=True)
class Settings:
    worker_count: int = DEFAULT_WORKER_COUNT
    queue_capacity: int = DEFAULT_QUEUE_CAPACITY
    request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    worker_startup_timeout_seconds: float = DEFAULT_STARTUP_TIMEOUT_SECONDS
    max_batch_size: int = DEFAULT_MAX_BATCH_SIZE
    batching_timeout_seconds: float = DEFAULT_BATCHING_TIMEOUT_SECONDS

    @classmethod
    def from_environment(cls) -> "Settings":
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
            max_batch_size=_positive_integer(
                "INFERENCE_MAX_BATCH_SIZE", DEFAULT_MAX_BATCH_SIZE
            ),
            batching_timeout_seconds=_positive_number(
                "INFERENCE_BATCH_TIMEOUT_SECONDS", DEFAULT_BATCHING_TIMEOUT_SECONDS
            ),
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
    error_message = f"{name} must be a finite positive number"
    try:
        value = float(getenv(name, str(default)))
    except ValueError as error:
        raise ValueError(error_message) from error
    if not isfinite(value) or value <= 0:
        raise ValueError(error_message)
    return value
