import pytest

from scheduler_service.config import Settings


def test_worker_pool_queue_and_deadline_are_configurable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INFERENCE_WORKER_COUNT", "3")
    monkeypatch.setenv("INFERENCE_QUEUE_CAPACITY", "17")
    monkeypatch.setenv("INFERENCE_REQUEST_TIMEOUT_SECONDS", "4.5")
    monkeypatch.setenv("INFERENCE_MAX_BATCH_SIZE", "8")
    monkeypatch.setenv("INFERENCE_BATCH_TIMEOUT_SECONDS", "0.025")

    settings = Settings.from_environment()

    assert settings.worker_count == 3
    assert settings.queue_capacity == 17
    assert settings.request_timeout_seconds == 4.5
    assert settings.max_batch_size == 8
    assert settings.batching_timeout_seconds == 0.025


def test_adaptive_caps_smoothing_and_reserve_are_configurable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INFERENCE_BATCH_POLICY", "adaptive")
    monkeypatch.setenv("INFERENCE_MAX_BATCH_SIZE", "4")
    monkeypatch.setenv("INFERENCE_ADAPTIVE_MAX_WAIT_SECONDS", "0.03")
    monkeypatch.setenv("INFERENCE_ADAPTIVE_ARRIVAL_ALPHA", "0.4")
    monkeypatch.setenv("INFERENCE_ADAPTIVE_EXECUTION_ALPHA", "0.6")
    monkeypatch.setenv("INFERENCE_ADAPTIVE_RESERVE_SECONDS", "0")

    settings = Settings.from_environment()

    assert settings.max_batch_size == 4
    assert settings.adaptive is not None
    assert settings.adaptive.max_wait_seconds == 0.03
    assert settings.adaptive.arrival_alpha == 0.4
    assert settings.adaptive.execution_alpha == 0.6
    assert settings.adaptive.reserve_seconds == 0


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("INFERENCE_BATCH_POLICY", "unknown"),
        ("INFERENCE_MAX_BATCH_SIZE", "9"),
        ("INFERENCE_ADAPTIVE_MAX_WAIT_SECONDS", "-0.001"),
        ("INFERENCE_ADAPTIVE_ARRIVAL_ALPHA", "0"),
        ("INFERENCE_ADAPTIVE_EXECUTION_ALPHA", "1.1"),
        ("INFERENCE_ADAPTIVE_RESERVE_SECONDS", "nan"),
    ],
)
def test_invalid_adaptive_settings_are_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv("INFERENCE_BATCH_POLICY", "adaptive")
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=name):
        Settings.from_environment()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("INFERENCE_WORKER_COUNT", "0"),
        ("INFERENCE_WORKER_COUNT", "1.5"),
        ("INFERENCE_QUEUE_CAPACITY", "-1"),
        ("INFERENCE_QUEUE_CAPACITY", "many"),
        ("INFERENCE_REQUEST_TIMEOUT_SECONDS", "nan"),
        ("INFERENCE_REQUEST_TIMEOUT_SECONDS", "0"),
        ("INFERENCE_MAX_BATCH_SIZE", "0"),
        ("INFERENCE_MAX_BATCH_SIZE", "1.5"),
        ("INFERENCE_BATCH_TIMEOUT_SECONDS", "inf"),
        ("INFERENCE_BATCH_TIMEOUT_SECONDS", "0"),
    ],
)
def test_invalid_pool_queue_and_deadline_settings_are_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=name):
        Settings.from_environment()
