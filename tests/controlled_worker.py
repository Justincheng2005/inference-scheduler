from threading import Event

from scheduler_service.scheduler import Batch, BatchResults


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
        self.seen: list[bytes] = []
        self.seen_batches: list[tuple[bytes, ...]] = []

    def predict_batch(self, batch: Batch) -> BatchResults:
        images = tuple(image for _, image in batch)
        self.seen.extend(images)
        self.seen_batches.append(images)
        if self.failure_message is not None:
            raise OSError(self.failure_message)
        if self.blocked_image in images:
            self.started.set()
            if not self.release.wait(timeout=5):
                raise TimeoutError("test worker was not released")
        return {request_id: image.decode("ascii") for request_id, image in batch}

    def exit_diagnostic(self) -> str | None:
        return None

    def close(self) -> None:
        self.release.set()
