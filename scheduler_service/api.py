from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from functools import partial
from os import getpid
from uuid import uuid4
from typing import Annotated

from fastapi import Body, FastAPI, HTTPException, Request, Response
from pydantic import BaseModel

from .config import Settings
from .process_samples import BenchmarkStatus, sample_processes
from .scheduler import (
    InferenceScheduler,
    PredictionTimings,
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
            app.state.benchmark_enabled = settings.benchmark_enabled
            app.state.benchmark_id = uuid4().hex
            app.state.worker_pids = [
                worker.pid for worker in workers if isinstance(worker, InferenceWorker)
            ]
            yield
        finally:
            if scheduler is not None:
                scheduler.close()
            else:
                for worker in workers:
                    worker.close()

    app = FastAPI(lifespan=lifespan)

    @app.get("/benchmark/status", include_in_schema=False, response_model_exclude_none=True)
    async def benchmark_status(request: Request, processes: bool = False) -> BenchmarkStatus:
        if not request.app.state.benchmark_enabled:
            raise HTTPException(404)
        scheduler: InferenceScheduler = request.app.state.scheduler
        queue_depth, failures = scheduler.benchmark_status()
        status = BenchmarkStatus(
            service_id=request.app.state.benchmark_id,
            api_pid=getpid(),
            worker_pids=request.app.state.worker_pids,
            queue_depth=queue_depth,
            worker_failures=failures,
        )
        if processes:
            try:
                status.processes = await sample_processes([status.api_pid, *status.worker_pids])
            except (OSError, ValueError) as error:
                status.process_error = str(error)
        return status

    @app.post("/predict")
    async def predict(
        request: Request,
        response: Response,
        image: Annotated[bytes, Body(media_type="application/octet-stream")],
    ) -> Prediction:
        scheduler: InferenceScheduler = request.app.state.scheduler
        timings = PredictionTimings() if request.app.state.benchmark_enabled else None
        try:
            label = await scheduler.predict(image, timings=timings)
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
        if timings is not None:
            response.headers["Server-Timing"] = ", ".join(
                f"{name};dur={seconds * 1000:.6f}"
                for name, seconds in (
                    ("queue", timings.queue_seconds), ("worker", timings.worker_seconds)
                )
                if seconds is not None
            )
        return Prediction(label=label)

    return app


app = create_app()
