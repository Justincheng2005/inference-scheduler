from dataclasses import dataclass
from io import BytesIO
from multiprocessing import get_context
from multiprocessing.connection import Connection
from pickle import UnpicklingError
from threading import Lock
from time import monotonic

from .config import DEFAULT_STARTUP_TIMEOUT_SECONDS
from .scheduler import Batch, BatchExecution, BatchResults


@dataclass(frozen=True)
class _WorkerReady:
    warmup_execution_seconds: dict[int, float]


def _serve(connection: Connection, *, warmup_batch_sizes: tuple[int, ...] = ()) -> None:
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

        def predict_timed_batch(batch: Batch) -> BatchExecution:
            started = monotonic()
            results: BatchResults = {}
            valid_ids = []
            inputs = []
            for request_id, encoded_image in batch:
                try:
                    with Image.open(BytesIO(encoded_image)) as image:
                        rgb_image = image.convert("RGB")
                except (
                    OSError,
                    ValueError,
                    EOFError,
                    SyntaxError,
                    NotImplementedError,
                    Image.DecompressionBombError,
                ):
                    results[request_id] = None
                    continue
                valid_ids.append(request_id)
                inputs.append(preprocess(rgb_image))

            if inputs:
                with torch.inference_mode():
                    indices: list[int] = model(torch.stack(inputs)).argmax(dim=1).tolist()
                for request_id, index in zip(valid_ids, indices, strict=True):
                    results[request_id] = labels[index]
            return BatchExecution(results, monotonic() - started)

        warmup: dict[int, float] = {}
        if warmup_batch_sizes:
            image_buffer = BytesIO()
            Image.new("RGB", (32, 32)).save(image_buffer, format="PNG")
            encoded_image = image_buffer.getvalue()
            predict_timed_batch(((0, encoded_image),))
            for size in warmup_batch_sizes:
                batch = tuple((index, encoded_image) for index in range(size))
                warmup[size] = predict_timed_batch(batch).execution_seconds
        connection.send(_WorkerReady(warmup))

        while True:
            try:
                batch = connection.recv()
            except EOFError:
                return
            connection.send(predict_timed_batch(batch))


class InferenceWorker:
    def __init__(
        self,
        *,
        startup_timeout_seconds: float = DEFAULT_STARTUP_TIMEOUT_SECONDS,
        warmup_batch_sizes: tuple[int, ...] = (),
    ) -> None:
        context = get_context("spawn")
        self._connection, child_connection = context.Pipe()
        self._process = context.Process(
            target=_serve,
            args=(child_connection,),
            kwargs={"warmup_batch_sizes": warmup_batch_sizes} if warmup_batch_sizes else {},
        )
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
            try:
                readiness = self._connection.recv()
            except (EOFError, UnpicklingError) as error:
                raise RuntimeError(
                    "Inference worker sent an invalid readiness message"
                ) from error
            if (
                not isinstance(readiness, _WorkerReady)
                or readiness.warmup_execution_seconds.keys() != set(warmup_batch_sizes)
            ):
                raise RuntimeError("Inference worker sent an invalid readiness message")
            self.warmup_execution_seconds = readiness.warmup_execution_seconds
        except BaseException:
            self.close()
            raise

    def predict_batch(self, batch: Batch) -> BatchResults:
        return self.predict_timed_batch(batch).results

    @property
    def pid(self) -> int:
        assert self._process.pid is not None
        return self._process.pid

    def predict_timed_batch(self, batch: Batch) -> BatchExecution:
        # Keep each batch and its results paired on this worker's pipe.
        execution: BatchExecution
        try:
            with self._request_lock:
                self._connection.send(batch)
                execution = self._connection.recv()
        except (EOFError, OSError) as error:
            raise RuntimeError(
                f"Inference worker process {self._process.pid} closed its pipe"
            ) from error
        return execution

    def exit_diagnostic(self) -> str | None:
        exitcode = self._process.exitcode
        if exitcode is None:
            return None
        return f"process {self._process.pid} exited with exit code {exitcode}"

    def close(self) -> None:
        self._connection.close()
        self._process.join(timeout=5)
        if self._process.is_alive():
            self._process.kill()
            self._process.join()
        self._process.close()
