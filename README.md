# Inference Scheduler

The service accepts one encoded image per request and returns the top ImageNet
label from a pretrained ResNet-18 running in a separate CPU worker process.

## Run locally

Use Python 3.13 and a platform with compatible PyTorch and TorchVision wheels.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m uvicorn scheduler_service.api:app
```

The first startup downloads the pretrained weights into the Torch cache and
waits for the worker to load them. Set `TORCH_HOME` to use a different cache.
The worker has 300 seconds to download and load the weights. For a slower
connection, set `INFERENCE_WORKER_STARTUP_TIMEOUT_SECONDS` to a larger finite
positive number before starting the service.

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
