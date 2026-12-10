from threading import Event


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

    def predict(self, request_id: int, image: bytes) -> tuple[int, str | None]:
        self.seen.append(image)
        if self.failure_message is not None:
            raise OSError(self.failure_message)
        if image == self.blocked_image:
            self.started.set()
            if not self.release.wait(timeout=5):
                raise TimeoutError("test worker was not released")
        return request_id, image.decode("ascii")

    def exit_diagnostic(self) -> str | None:
        return None

    def close(self) -> None:
        self.release.set()
