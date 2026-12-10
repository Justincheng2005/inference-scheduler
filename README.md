# Inference Scheduler

The service accepts one encoded image per request and returns the top ImageNet
label from a pretrained ResNet-18 running in a pool of CPU worker processes.
Each worker uses one PyTorch compute thread and handles one batch at a time.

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
| `INFERENCE_BATCH_POLICY` | `fixed` | Set to `adaptive` to enable adaptive batching |
| `INFERENCE_MAX_BATCH_SIZE` | `1` for fixed, `8` for adaptive | Maximum requests per batch. Use a value greater than 1 for fixed batching. Adaptive mode accepts caps from 1 through 8 |
| `INFERENCE_BATCH_TIMEOUT_SECONDS` | `0.01` | Fixed batching timeout measured from the oldest queued request's admission |
| `INFERENCE_ADAPTIVE_MAX_WAIT_SECONDS` | `0.01` | Maximum deliberate wait from the oldest request's admission |
| `INFERENCE_ADAPTIVE_ARRIVAL_ALPHA` | `0.2` | Weight of the newest interarrival sample, in (0, 1] |
| `INFERENCE_ADAPTIVE_EXECUTION_ALPHA` | `0.2` | Weight of the newest worker execution sample for its batch size, in (0, 1] |
| `INFERENCE_ADAPTIVE_RESERVE_SECONDS` | `0.005` | Time reserved for HTTP and worker handoff in the adaptive deadline check |

The defaults run individual inference. In fixed batching, an idle worker takes
the oldest requests from the shared FIFO queue when it can fill a batch or the
oldest request reaches the batching timeout. Adaptive batching considers the next
size among 1, 2, 4, and 8 within the cap. It waits only when estimated execution
per image improves and the estimated fill and execution fit the oldest request's
remaining budget after the reserve. Workers warm up each size through the cap to
seed estimates for partial batches too. Use the [benchmark protocol](docs/benchmark-protocol.md)
for the settings used in policy comparisons.

If all workers are busy, the next available worker takes an eligible batch.
A full queue returns HTTP 503. A
request that reaches its deadline returns HTTP 504; queued expired requests are
removed, and results from already dispatched expired requests are discarded.
If a worker exits unexpectedly, its active requests return HTTP 503 with a
diagnostic. The service logs unexpected exits even when the worker is idle.
Other live workers continue serving the queue.

To classify an image, send the encoded file as the request body.

```sh
curl --fail-with-body -H 'Content-Type: image/jpeg' \
  --data-binary @image.jpg http://127.0.0.1:8000/predict
```

The response is a JSON object with one `label` field. Readable images in a batch
share a single model forward pass. An unreadable image returns HTTP 422 while
the other requests in its batch receive their predictions.

## Replay CIFAR-10 traffic

Start the service with the default two workers and individual inference as shown
above. From another terminal, install the benchmark extra and run a short smoke
replay.

```sh
python -m pip install -e '.[benchmark]'
python -m benchmarks.cli --data-dir /tmp/inference-cifar10 --download \
  --seed 41 --rate 10 --duration-seconds 3 > replay.json
```

`--download` fetches CIFAR-10 on the first run. The client precomputes arrivals
and shuffled CIFAR-10 test image indices and encodes the selected images before
replay. Reuse the same seed and workload arguments to compare scheduling
policies. The default workload uses steady Poisson arrivals. For bursty traffic,
pass `--burst ON_SECONDS OFF_SECONDS` and use a duration spanning whole cycles
so `--rate` is the mean offered rate across the measurement window.

The JSON report includes scheduled offsets and actual dispatch offsets at the
HTTP client, plus the outcome and status for each request. The client dispatches
requests independently of response completion. A send is missed if the client
reaches it after the measurement window or after the optional
`--send-tolerance-seconds` threshold. When the tolerance is omitted, all sends
within the window are attempted and their actual offsets are still recorded.

Throughput counts successful responses received within the window, divided by
its duration. The client waits for in-flight outcomes after the window, bounded
by `--request-timeout-seconds` per request. Mean and nearest-rank p95 latency
include all successful sends, including responses received during that drain.
The failure breakdown distinguishes full-queue rejections from other HTTP 503
responses, server timeouts (HTTP 504), client timeouts, other HTTP errors, and
transport errors. Missed sends have their own count.

Two local smoke replays using the example settings produced identical schedules
of 32 sends. Each received 32 successful responses, 31 within the measurement
window (10.33/s), with zero failures and missed sends. Mean latency was 29.5 ms
and 22.1 ms, and p95 was 51.8 ms and 30.1 ms.

## Run a benchmark trial

Use the [benchmark protocol](docs/benchmark-protocol.md) for the frozen matrix,
trial commands, and pilot results. Start the service with
`INFERENCE_BENCHMARK=1` to enable `Server-Timing` on successful predictions and
the trial status endpoint. Replay with `--warmup-seconds` and `--drain-seconds`
to use fixed windows. Use `--sample-processes` for API and worker CPU and
memory samples, and `--benchmark-status` for queue depth and worker health.

The report keeps warmup records separate. Measurement throughput counts every
successful response received during measurement, including responses to warmup
requests. Latency and failure rates use requests scheduled during measurement,
including outcomes resolved in drain. The drain summary includes all requests
that were still outstanding when measurement ended. Requests still pending at
the drain cutoff are classified as `drain_timeout`.

Monitored trials record when the request headers and full image body finish
writing. Send tolerance is checked against the body write. Latency starts at
the header write so it includes the upload. Scheduled, attempted, and transport
offsets share the trial-start clock. Use the attempted offset to diagnose a
missed send.

Keep the JSON and service log if a worker exits. A monitored replay reports
the diagnostic, exits with status 1, and refuses to send new traffic to the
failed worker pool. Restart the service before the next trial. Pass the
previous report's `service_id` as `--invalid-service-id` to verify that the
next trial uses a fresh instance.

## Final policy comparison

The [benchmark protocol](docs/benchmark-protocol.md#run-the-final-matrix)
documents the dedicated load generator, the matrix command, and how to
regenerate the results from saved reports.

<!-- BEGIN FINAL BENCHMARK -->

TODO: Connect and qualify a separate load-generator host before running the
held-out matrix. The [benchmark protocol](docs/benchmark-protocol.md#run-the-final-matrix)
explains private-network access, noninteractive SSH setup, and the qualification
command. The shared targets are 120 ms end-to-end p95 and a 1% failure rate,
with stable queue depth in every trial. Benchmark tests and type checks are
also still TODO; they were not run during this implementation.

<!-- END FINAL BENCHMARK -->

## Verify

```sh
python -m pip install -e '.[test]'
python -m mypy scheduler_service benchmarks tests
python -m pytest
```

The smoke test sends a PNG through the API and checks the prediction from the
real CPU worker. It uses the same pretrained weights as the server.
