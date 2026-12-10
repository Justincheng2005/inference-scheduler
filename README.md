# Inference Scheduler

The service accepts one encoded image per request and returns the top ImageNet
label from a pretrained ResNet-18 running in a pool of CPU worker processes.
Each worker uses one PyTorch compute thread and handles one request at a time.

## Run locally

Use Python 3.13 and a platform with compatible PyTorch and TorchVision wheels.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m uvicorn scheduler_service.api:app
```

The first startup downloads the pretrained weights into the Torch cache and
waits for each worker to load them. Set `TORCH_HOME` to use a different cache.
Each worker has 300 seconds to download and load the weights. For a slower
connection, set `INFERENCE_WORKER_STARTUP_TIMEOUT_SECONDS` to a larger finite
positive number before starting the service.

The pool and overload behavior can be configured before startup:

| Setting | Default | Meaning |
| --- | ---: | --- |
| `INFERENCE_WORKER_COUNT` | `2` | Number of worker processes |
| `INFERENCE_QUEUE_CAPACITY` | `100` | Maximum requests waiting for a worker |
| `INFERENCE_REQUEST_TIMEOUT_SECONDS` | `30` | Shared deadline from admission through inference |

These defaults are starting values for the benchmark pilot. Requests wait in a
shared FIFO queue when all workers are busy. A full queue returns HTTP 503. A
request that reaches its deadline returns HTTP 504; queued expired requests are
removed, and results from already dispatched expired requests are discarded.
If a worker exits unexpectedly, its active request returns HTTP 503 with a
diagnostic. The service logs unexpected exits even when the worker is idle.
Other live workers continue serving the queue.

To classify an image, send the encoded file as the request body.

```sh
curl --fail-with-body -H 'Content-Type: image/jpeg' \
  --data-binary @image.jpg http://127.0.0.1:8000/predict
```

The response is a JSON object with one `label` field. An unreadable image returns
HTTP 422.

## Verify

```sh
python -m pip install -e '.[test]'
python -m mypy scheduler_service tests
python -m pytest
```

The smoke test sends a PNG through the API and checks the prediction from the
real CPU worker. It uses the same pretrained weights as the server.
