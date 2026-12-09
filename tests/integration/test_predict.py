from io import BytesIO
from multiprocessing import active_children

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from scheduler_service.api import app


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
    assert response.json() == {"detail": "Inference worker unavailable"}
