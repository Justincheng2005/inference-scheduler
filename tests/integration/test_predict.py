from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import BytesIO
from logging import LogRecord
from multiprocessing import active_children, get_context
from multiprocessing.connection import Connection
from multiprocessing.synchronize import Event as ProcessEvent
from threading import Event
from unittest.mock import patch
from zlib import crc32

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from scheduler_service import worker as worker_module
from scheduler_service.api import app
from scheduler_service.scheduler import Batch
from scheduler_service.worker import _serve as serve_worker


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


@pytest.fixture(scope="module")
def red_png_image() -> bytes:
    encoded_image = BytesIO()
    Image.new("RGB", (64, 64), color=(255, 0, 0)).save(encoded_image, format="PNG")
    return encoded_image.getvalue()


@pytest.mark.parametrize("batch_policy", ["fixed", "adaptive"])
def test_predict_returns_an_imagenet_label(
    png_image: bytes, batch_policy: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INFERENCE_BATCH_POLICY", batch_policy)
    with TestClient(app, headers={"Content-Type": "image/png"}) as client:
        response = client.post("/predict", content=png_image)

    assert response.status_code == 200
    assert response.json() == {"label": "tennis ball"}


def _serve_with_blocked_image(
    connection: Connection,
    *,
    blocked_image: bytes,
    started: ProcessEvent,
    release: ProcessEvent,
) -> None:
    receive = connection.recv

    def receive_with_gate() -> Batch:
        batch: Batch = receive()
        if any(image == blocked_image for _, image in batch):
            started.set()
            if not release.wait(timeout=10):
                raise TimeoutError("First inference request was not released")
        return batch

    with patch.object(connection, "recv", receive_with_gate):
        serve_worker(connection)


def test_real_workers_route_predictions_that_finish_out_of_order(
    png_image: bytes, red_png_image: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INFERENCE_WORKER_COUNT", "2")
    context = get_context("spawn")
    started = context.Event()
    release = context.Event()
    monkeypatch.setattr(
        worker_module,
        "_serve",
        partial(
            _serve_with_blocked_image,
            blocked_image=png_image,
            started=started,
            release=release,
        ),
    )

    with TestClient(app, headers={"Content-Type": "image/png"}) as client:
        with ThreadPoolExecutor(max_workers=2) as callers:
            first = callers.submit(client.post, "/predict", content=png_image)
            try:
                assert started.wait(timeout=5)
                second = callers.submit(
                    client.post, "/predict", content=red_png_image
                ).result(timeout=5)
                assert second.status_code == 200
                assert second.json() == {"label": "nematode"}
                assert not first.done()
            finally:
                release.set()
            response = first.result(timeout=5)
            assert response.status_code == 200
            assert response.json() == {"label": "tennis ball"}


_UNSUPPORTED_IMAGE = b"image with unsupported pixel format"


def _serve_recording_forward_calls(
    connection: Connection, *, forward_calls: Connection
) -> None:
    from torchvision.models.resnet import ResNet  # type: ignore[import-untyped]

    forward = ResNet.forward
    open_image = Image.open

    def record_batch_size(model: ResNet, images: torch.Tensor) -> torch.Tensor:
        forward_calls.send(images.shape[0])
        return forward(model, images)

    def open_with_unsupported_format(image: BytesIO) -> Image.Image:
        if image.getvalue() == _UNSUPPORTED_IMAGE:
            raise NotImplementedError("Unsupported image pixel format")
        return open_image(image)

    with (
        forward_calls,
        patch.object(ResNet, "forward", record_batch_size),
        patch.object(Image, "open", open_with_unsupported_format),
    ):
        serve_worker(connection)


@pytest.mark.parametrize(
    "corruption", ["unrecognized", "invalid-png-chunk", "unsupported-pixel-format"]
)
def test_fixed_batch_uses_one_forward_pass_and_isolates_a_corrupt_image(
    png_image: bytes,
    red_png_image: bytes,
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
) -> None:
    monkeypatch.setenv("INFERENCE_MAX_BATCH_SIZE", "3")
    monkeypatch.setenv("INFERENCE_BATCH_TIMEOUT_SECONDS", "5")
    corrupt_image = b"not an image"
    if corruption == "invalid-png-chunk":
        # Keep the PNG header and supply an empty IDAT followed by an invalid chunk.
        # Pillow opens the image, then encounters the invalid chunk during decoding.
        header = png_image[:33]
        empty_idat = b"\x00" * 4 + b"IDAT" + crc32(b"IDAT").to_bytes(4, "big")
        corrupt_image = header + empty_idat + b"\x00" * 4 + b"!!!!"
    elif corruption == "unsupported-pixel-format":
        corrupt_image = _UNSUPPORTED_IMAGE
    recorded, forward_calls = get_context("spawn").Pipe(duplex=False)
    with recorded, forward_calls:
        monkeypatch.setattr(
            worker_module,
            "_serve",
            partial(_serve_recording_forward_calls, forward_calls=forward_calls),
        )
        with TestClient(app, headers={"Content-Type": "image/png"}) as client:
            with ThreadPoolExecutor(max_workers=3) as callers:
                predictions = [
                    callers.submit(client.post, "/predict", content=image)
                    for image in (png_image, corrupt_image, red_png_image)
                ]
                first, corrupt, third = (
                    response.result(timeout=5) for response in predictions
                )

            assert first.status_code == 200
            assert first.json() == {"label": "tennis ball"}
            assert corrupt.status_code == 422
            assert third.status_code == 200
            assert third.json() == {"label": "nematode"}
            assert recorded.poll()
            assert recorded.recv() == 2
            assert not recorded.poll()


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


def test_idle_worker_exit_is_logged_before_another_request(
    png_image: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    reported_exit = Event()

    def observe_exit(record: LogRecord) -> bool:
        if "exited unexpectedly" in record.getMessage():
            reported_exit.set()
        return True

    caplog.handler.addFilter(observe_exit)
    try:
        existing_children = set(active_children())
        with TestClient(app, headers={"Content-Type": "image/png"}) as client:
            # Terminate only the child started by this server's lifespan.
            (worker,) = set(active_children()) - existing_children
            pid = worker.pid
            worker.terminate()
            assert reported_exit.wait(timeout=2)
            exitcode = worker.exitcode
            response = client.post("/predict", content=png_image)
    finally:
        caplog.handler.removeFilter(observe_exit)

    assert response.status_code == 503
    assert exitcode is not None
    assert f"process {pid}" in caplog.text
    assert f"exit code {exitcode}" in caplog.text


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


def _worker_sending_incomplete_readiness(
    connection: Connection, *, warmup_batch_sizes: tuple[int, ...] = ()
) -> None:
    with connection:
        if warmup_batch_sizes:
            # The old adaptive handshake started with this marker and then waited
            # for samples on a separate receive.
            connection.send_bytes(b"ready")
            connection.poll(2)
        else:
            connection.send_bytes(b"")


@pytest.mark.parametrize("batch_policy", ["fixed", "adaptive"])
def test_startup_rejects_invalid_readiness_message(
    monkeypatch: pytest.MonkeyPatch, batch_policy: str
) -> None:
    monkeypatch.setenv("INFERENCE_BATCH_POLICY", batch_policy)
    monkeypatch.setattr(worker_module, "_serve", _worker_sending_incomplete_readiness)

    with pytest.raises(RuntimeError, match="invalid readiness message"):
        with TestClient(app):
            pytest.fail("Startup accepted an incomplete readiness message")
