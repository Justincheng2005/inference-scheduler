from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from math import isfinite
from os import getenv
from typing import Annotated

from fastapi import Body, FastAPI, HTTPException, Request
from pydantic import BaseModel

from .worker import DEFAULT_STARTUP_TIMEOUT_SECONDS, InferenceWorker


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    setting = "INFERENCE_WORKER_STARTUP_TIMEOUT_SECONDS"
    error_message = f"{setting} must be a finite positive number"
    try:
        startup_timeout_seconds = float(
            getenv(setting, str(DEFAULT_STARTUP_TIMEOUT_SECONDS))
        )
    except ValueError as error:
        raise ValueError(error_message) from error
    if not isfinite(startup_timeout_seconds) or startup_timeout_seconds <= 0:
        raise ValueError(error_message)

    worker = InferenceWorker(startup_timeout_seconds=startup_timeout_seconds)
    app.state.worker = worker
    try:
        yield
    finally:
        worker.close()


app = FastAPI(lifespan=lifespan)


class Prediction(BaseModel):
    label: str


@app.post("/predict")
def predict(
    request: Request,
    image: Annotated[bytes, Body(media_type="application/octet-stream")],
) -> Prediction:
    worker: InferenceWorker = request.app.state.worker
    try:
        label = worker.predict(image)
    except (EOFError, OSError) as error:
        raise HTTPException(503, "Inference worker unavailable") from error
    if label is None:
        raise HTTPException(422, "Could not decode the image")
    return Prediction(label=label)
