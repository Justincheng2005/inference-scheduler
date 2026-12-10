from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import sleep

from fastapi.testclient import TestClient

from scheduler_service.api import create_app


class ControlledWorker:
    def __init__(
        self,
        *,
        blocked_image: bytes | None = None,
        failure_message: str | None = None,
    ) -> None:
        self.blocked_image = blocked_image
        self.failure_message = failure_message
        self.started = Event()
        self.release = Event()

    def predict(self, request_id: int, image: bytes) -> tuple[int, str | None]:
        if self.failure_message is not None:
            raise OSError(self.failure_message)
        if image == self.blocked_image:
            self.started.set()
            if not self.release.wait(timeout=3):
                raise TimeoutError("test worker was not released")
        return request_id, image.decode("ascii")

    def close(self) -> None:
        self.release.set()


def test_full_waiting_queue_returns_service_unavailable(monkeypatch) -> None:
    monkeypatch.setenv("INFERENCE_WORKER_COUNT", "1")
    monkeypatch.setenv("INFERENCE_QUEUE_CAPACITY", "1")
    monkeypatch.setenv("INFERENCE_REQUEST_TIMEOUT_SECONDS", "2")
    worker = ControlledWorker(blocked_image=b"active")
    app = create_app(worker_factory=lambda **_: worker)

    with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as callers:
        active = callers.submit(client.post, "/predict", content=b"active")
        assert worker.started.wait(timeout=1)
        queued = callers.submit(client.post, "/predict", content=b"queued")
        sleep(0.05)

        rejected = client.post("/predict", content=b"rejected")
        assert rejected.status_code == 503
        assert rejected.json() == {"detail": "Inference queue is full"}

        worker.release.set()
        assert active.result(timeout=1).json() == {"label": "active"}
        assert queued.result(timeout=1).json() == {"label": "queued"}


def test_request_deadline_returns_gateway_timeout_and_late_result_is_discarded(
    monkeypatch,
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


def test_worker_exit_returns_503_with_diagnostic(monkeypatch) -> None:
    monkeypatch.setenv("INFERENCE_WORKER_COUNT", "1")
    worker = ControlledWorker(failure_message="pipe closed by worker 0")
    app = create_app(worker_factory=lambda **_: worker)

    with TestClient(app) as client:
        response = client.post("/predict", content=b"image")

    assert response.status_code == 503
    assert "worker 0 exited unexpectedly" in response.json()["detail"]
    assert "pipe closed by worker 0" in response.json()["detail"]
