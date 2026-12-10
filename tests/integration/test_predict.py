from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from multiprocessing import active_children
from multiprocessing.connection import Connection

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from scheduler_service import worker as worker_module
from scheduler_service.api import app


@pytest.fixture(autouse=True)
def one_worker_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_WORKER_COUNT", "1")


@pytest.fixture(scope="module")
def png_image() -> bytes:
    image = Image.new("RGB", (64, 64), color="black")
    ImageDraw.Draw(image).ellipse((4, 4, 60, 60), fill="yellow")
    encoded_image = BytesIO()
    image.save(encoded_image, format="PNG")
    return encoded_image.getvalue()


def test_predict_returns_an_imagenet_label(png_image: bytes) -> None:
    with TestClient(app, headers={"Content-Type": "image/png"}) as client:
        response = client.post("/predict", content=png_image)

    assert response.status_code == 200
    assert response.json() == {"label": "tennis ball"}


def test_concurrent_predictions_use_multiple_workers(
    png_image: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INFERENCE_WORKER_COUNT", "2")
    red_image = BytesIO()
    Image.new("RGB", (64, 64), color=(255, 0, 0)).save(red_image, format="PNG")
    images = [png_image, red_image.getvalue()]

    with TestClient(app, headers={"Content-Type": "image/png"}) as client:
        with ThreadPoolExecutor(max_workers=2) as callers:
            responses = list(
                callers.map(
                    lambda image: client.post("/predict", content=image), images
                )
            )

    assert [response.status_code for response in responses] == [200, 200]
    assert [response.json() for response in responses] == [
        {"label": "tennis ball"},
        {"label": "nematode"},
    ]


@pytest.mark.parametrize("case", ["empty", "non-image", "truncated-png"])
def test_invalid_image_leaves_worker_available(png_image: bytes, case: str) -> None:
    invalid_images = {
        "empty": b"",
        "non-image": b"not an image",
        "truncated-png": png_image[:48],
    }
    with TestClient(app, headers={"Content-Type": "image/png"}) as client:
        rejected = client.post("/predict", content=invalid_images[case])
        assert rejected.status_code == 422

        prediction = client.post("/predict", content=png_image)
        assert prediction.status_code == 200
        assert prediction.json() == {"label": "tennis ball"}


def test_predict_returns_service_unavailable_after_worker_exit(png_image: bytes) -> None:
    existing_children = set(active_children())
    with TestClient(app, headers={"Content-Type": "image/png"}) as client:
        # Terminate only the child started by this server's lifespan.
        (worker,) = set(active_children()) - existing_children
        worker.terminate()
        worker.join(timeout=5)
        assert not worker.is_alive()

        response = client.post("/predict", content=png_image)

    assert response.status_code == 503
    assert "exited unexpectedly" in response.json()["detail"]
    assert "closed its pipe" in response.json()["detail"]


@pytest.mark.parametrize("value", ["invalid", "nan", "inf", "0", "-1"])
def test_startup_rejects_invalid_worker_timeout(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("INFERENCE_WORKER_STARTUP_TIMEOUT_SECONDS", value)

    with pytest.raises(ValueError, match="INFERENCE_WORKER_STARTUP_TIMEOUT_SECONDS"):
        with TestClient(app):
            pytest.fail("Startup accepted an invalid worker timeout")


def _worker_without_readiness_message(connection: Connection) -> None:
    with connection:
        connection.poll(2)


def test_startup_uses_configured_worker_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INFERENCE_WORKER_STARTUP_TIMEOUT_SECONDS", "0.01")
    monkeypatch.setattr(worker_module, "_serve", _worker_without_readiness_message)

    with pytest.raises(RuntimeError, match=r"did not start within 0\.01 seconds"):
        with TestClient(app):
            pytest.fail("Startup completed without a readiness message")


def _worker_sending_empty_message(connection: Connection) -> None:
    with connection:
        connection.send_bytes(b"")


def test_startup_rejects_invalid_readiness_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker_module, "_serve", _worker_sending_empty_message)

    with pytest.raises(RuntimeError, match="invalid readiness message"):
        with TestClient(app):
            pytest.fail("Startup accepted an empty readiness message")
