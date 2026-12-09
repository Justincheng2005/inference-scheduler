from io import BytesIO
from multiprocessing import get_context
from multiprocessing.connection import Connection
from threading import Lock


DEFAULT_STARTUP_TIMEOUT_SECONDS = 300
_READY = b"ready"


def _serve(connection: Connection) -> None:
    # Load PyTorch and the model only in the child process.
    import torch
    from PIL import Image
    from torchvision.models import ResNet18_Weights, resnet18  # type: ignore[import-untyped]

    with connection:
        torch.set_num_threads(1)
        weights = ResNet18_Weights.IMAGENET1K_V1
        model = resnet18(weights=weights).to("cpu").eval()
        preprocess = weights.transforms()
        labels = weights.meta["categories"]
        connection.send_bytes(_READY)

        while True:
            try:
                encoded_image = connection.recv_bytes()
            except EOFError:
                return

            try:
                with Image.open(BytesIO(encoded_image)) as image:
                    rgb_image = image.convert("RGB")
            except (OSError, ValueError, Image.DecompressionBombError):
                connection.send_bytes(b"")  # A request with no prediction.
                continue

            inputs = preprocess(rgb_image).unsqueeze(0)
            with torch.inference_mode():
                index = int(model(inputs)[0].argmax().item())
            connection.send_bytes(labels[index].encode("utf-8"))


class InferenceWorker:
    def __init__(
        self, *, startup_timeout_seconds: float = DEFAULT_STARTUP_TIMEOUT_SECONDS
    ) -> None:
        context = get_context("spawn")
        self._connection, child_connection = context.Pipe()
        self._process = context.Process(target=_serve, args=(child_connection,))
        self._request_lock = Lock()

        try:
            self._process.start()
        except BaseException:
            self._connection.close()
            raise
        finally:
            child_connection.close()

        try:
            if not self._connection.poll(startup_timeout_seconds):
                raise RuntimeError(
                    f"Inference worker did not start within {startup_timeout_seconds:g} seconds"
                )
            if self._connection.recv_bytes() != _READY:
                raise RuntimeError("Inference worker sent an invalid readiness message")
        except BaseException:
            self.close()
            raise

    def predict(self, image: bytes) -> str | None:
        # Keep each response paired with its caller on the shared pipe.
        with self._request_lock:
            self._connection.send_bytes(image)
            response = self._connection.recv_bytes()
        return response.decode("utf-8") if response else None

    def close(self) -> None:
        self._connection.close()
        self._process.join(timeout=5)
        if self._process.is_alive():
            self._process.kill()
            self._process.join()
        self._process.close()
