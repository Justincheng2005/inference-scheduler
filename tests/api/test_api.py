from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from scheduler_service.api import create_app
from tests.controlled_worker import ControlledWorker


def test_adaptive_accepts_a_worker_factory_without_timing_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INFERENCE_BATCH_POLICY", "adaptive")
    monkeypatch.setenv("INFERENCE_WORKER_COUNT", "1")

    def factory(*, startup_timeout_seconds: float) -> ControlledWorker:
        return ControlledWorker()

    with TestClient(create_app(worker_factory=factory)) as client:
        response = client.post("/predict", content=b"image")

    assert response.status_code == 200
    assert response.json() == {"label": "image"}


def test_full_waiting_queue_returns_service_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INFERENCE_WORKER_COUNT", "1")
    monkeypatch.setenv("INFERENCE_QUEUE_CAPACITY", "1")
    monkeypatch.setenv("INFERENCE_REQUEST_TIMEOUT_SECONDS", "2")
    worker = ControlledWorker(blocked_image=b"active")
    app = create_app(worker_factory=lambda **_: worker)

    with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as callers:
        active = callers.submit(client.post, "/predict", content=b"active")
        try:
            assert worker.started.wait(timeout=1)
            queued = callers.submit(client.post, "/predict", content=b"queued")
            scheduler = app.state.scheduler
            with scheduler._condition:
                assert scheduler._condition.wait_for(lambda: len(scheduler._queue) == 1, 1)

            rejected = client.post("/predict", content=b"rejected")
            assert rejected.status_code == 503
            assert rejected.json() == {"detail": "Inference queue is full"}
        finally:
            worker.release.set()
        assert active.result(timeout=1).json() == {"label": "active"}
        assert queued.result(timeout=1).json() == {"label": "queued"}


def test_request_deadline_returns_gateway_timeout_and_late_result_is_discarded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("INFERENCE_WORKER_COUNT", "1")
    monkeypatch.setenv("INFERENCE_QUEUE_CAPACITY", "1")
    monkeypatch.setenv("INFERENCE_REQUEST_TIMEOUT_SECONDS", "0.05")
    worker = ControlledWorker(blocked_image=b"late")
    app = create_app(worker_factory=lambda **_: worker)

    with TestClient(app) as client:
        response = client.post("/predict", content=b"late")
        assert response.status_code == 504
        assert response.json() == {"detail": "Inference request deadline exceeded"}

        worker.release.set()
        following = client.post("/predict", content=b"following")

    assert following.status_code == 200
    assert following.json() == {"label": "following"}


def test_worker_exit_returns_503_with_diagnostic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_WORKER_COUNT", "1")
    worker = ControlledWorker(failure_message="pipe closed by worker 0")
    app = create_app(worker_factory=lambda **_: worker)

    with TestClient(app) as client:
        response = client.post("/predict", content=b"image")

    assert response.status_code == 503
    assert "worker 0 exited unexpectedly" in response.json()["detail"]
    assert "pipe closed by worker 0" in response.json()["detail"]
