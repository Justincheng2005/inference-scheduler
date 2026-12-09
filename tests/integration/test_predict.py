from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from scheduler_service.api import app


def test_predict_returns_an_imagenet_label() -> None:
    image = Image.new("RGB", (64, 64), color="black")
    ImageDraw.Draw(image).ellipse((4, 4, 60, 60), fill="yellow")
    encoded_image = BytesIO()
    image.save(encoded_image, format="PNG")

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            content=encoded_image.getvalue(),
            headers={"Content-Type": "image/png"},
        )

    assert response.status_code == 200
    assert response.json() == {"label": "tennis ball"}
