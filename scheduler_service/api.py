from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Body, FastAPI, HTTPException, Request
from pydantic import BaseModel

from .worker import InferenceWorker


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    worker = InferenceWorker()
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
