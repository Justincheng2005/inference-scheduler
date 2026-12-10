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
