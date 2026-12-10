from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from functools import partial
from typing import Annotated

from fastapi import Body, FastAPI, HTTPException, Request
from pydantic import BaseModel

from .config import Settings
from .scheduler import (
    InferenceScheduler,
    QueueFullError,
    RequestDeadlineExceeded,
    Worker,
    WorkerUnavailable,
)
from .worker import InferenceWorker


class Prediction(BaseModel):
    label: str


def create_app(*, worker_factory: Callable[..., Worker] | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = Settings.from_environment()
        factory = worker_factory or partial(
            InferenceWorker,
            # Seed partial sizes too, so their cost can be compared to the next candidate.
            warmup_batch_sizes=(
                tuple(range(1, settings.max_batch_size + 1))
                if settings.adaptive is not None
                else ()
            ),
        )
        workers: list[Worker] = []
        scheduler: InferenceScheduler | None = None
        try:
            for _ in range(settings.worker_count):
                workers.append(
                    factory(
                        startup_timeout_seconds=settings.worker_startup_timeout_seconds
                    )
                )
            scheduler = InferenceScheduler(
                workers,
                queue_capacity=settings.queue_capacity,
                request_timeout_seconds=settings.request_timeout_seconds,
                max_batch_size=settings.max_batch_size,
                batching_timeout_seconds=settings.batching_timeout_seconds,
                adaptive=settings.adaptive,
            )
            app.state.scheduler = scheduler
            yield
        finally:
            if scheduler is not None:
                scheduler.close()
            else:
                for worker in workers:
                    worker.close()

    app = FastAPI(lifespan=lifespan)

    @app.post("/predict")
    async def predict(
        request: Request,
        image: Annotated[bytes, Body(media_type="application/octet-stream")],
    ) -> Prediction:
        scheduler: InferenceScheduler = request.app.state.scheduler
        try:
            label = await scheduler.predict(image)
        except QueueFullError as error:
            raise HTTPException(
                503,
                "Inference queue is full",
                headers={"X-Inference-Error": "queue_full"},
            ) from error
        except RequestDeadlineExceeded as error:
            raise HTTPException(504, "Inference request deadline exceeded") from error
        except WorkerUnavailable as error:
            raise HTTPException(503, str(error)) from error
        if label is None:
            raise HTTPException(422, "Could not decode the image")
        return Prediction(label=label)

    return app


app = create_app()
