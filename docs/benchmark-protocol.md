# Benchmark protocol

This protocol compares individual inference, fixed batching, and adaptive
batching on the same CPU host using the pretrained ResNet-18 and the CIFAR-10
test split. Pilot seeds are reserved for calibration. The final matrix uses
held-out seeds and a shared service configuration except for worker count and
batch policy. [Issue #7](https://github.com/Justincheng2005/inference-scheduler/issues/7)

## Frozen comparison settings

| Setting | Value |
| --- | --- |
| End-to-end p95 limit | 120 ms |
| Failure-rate limit | 1% of attempted measurement requests |
| Shared offered rate grid | 15, 25, 35, 45, 60, 75, 90, 100, 125, 150 requests/s |
| Load generator | One separate host on the same private network for all final trials |
| Maximum send lag | 50 ms from scheduled send to completion of the image body write, with zero missed sends |
| Worker counts | 1 and 2 |
| Shared FIFO capacity | 64 waiting requests |
| Server request deadline | 500 ms |
| Client request deadline | 750 ms |
| Warmup / measurement / drain | 4 s / 12 s / 1 s |
| Workloads | Steady Poisson and bursty Poisson with 1 s active, 1 s quiet |
| Paired measurement seeds | 701, 719, 743 |

| Workers | Individual cap | Fixed cap / timeout | Adaptive cap / max wait |
| --- | ---: | --- | --- |
| 1 | 1 | 2 / 8 ms | 4 / 3 ms |
| 2 | 1 | 2 / 8 ms | 4 / 3 ms |

Adaptive arrival and execution smoothing are both 0.2. The reserve is 5 ms.
For each worker count, rate, and workload, use the same seed for all three
policies. Rotate the order across the three seeds. Start with individual,
fixed, adaptive for seed 701, then fixed, adaptive, individual for seed 719,
and adaptive, individual, fixed for seed 743. Require all three valid trials
to pass both limits and the queue stability check for a rate to qualify.
Report the per-trial values and range alongside the median.

## Trial accounting

- Start one Uvicorn process, with one PyTorch compute thread per worker. Give
  each trial fixed warmup, measurement, and drain windows. The client preloads
  images and schedules before the trial clock starts.
- Replay one open-loop schedule per load shape and seed. Warmup uses the
  bitwise complement of the measurement seed. Burst cycles start with an
  active interval. The configured rate is the mean over complete cycles.
- Throughput is all successful completions during measurement divided by its
  duration, including warmup requests that complete during measurement. The
  drain summary classifies every request still outstanding at measurement end.
  For requests scheduled during measurement, calculate mean and nearest-rank
  p95 latency over successful responses through drain. The failure rate is the
  fraction of attempted measurement requests that failed. Count rejections,
  all timeouts, transport errors, and other HTTP failures. Track missed sends
  independently.
- Compare scheduled sends to client submission and completion of the full HTTP
  request body write. The latter includes connection setup, client-side waiting,
  and the image upload. Measure latency from the header write through receipt
  of the response. Late or missing writes, missed sends, and failed health
  checks invalidate a trial. A worker exit invalidates the whole
  trial even if surviving workers are still returning predictions. Save the
  JSON and server log, and start a fresh service before retrying.
- The service measures queueing from admission to assignment to a worker and
  execution from the start of batch processing through prediction. Execution
  includes decode and preprocessing. The `worker` timing in `Server-Timing`
  applies to the whole batch and is repeated on each response from that batch.
  The load generator samples queue depth alongside the API and worker PIDs
  approximately twice per second. With `--sample-processes`, it also records
  OS-reported CPU percentage and resident memory (KiB) for each process. For a
  non-loopback endpoint the service runs `ps` locally and returns the samples
  to the load generator. Interpret CPU samples using the service host's `ps`
  averaging behavior.
- Align samples to the trial by subtracting `started_monotonic` from
  `monotonic_seconds` and `status_received_monotonic_seconds`. Use a queue
  reading only if that entire request interval falls within the segment being
  evaluated. For steady load, divide measurement into thirds. Require
  the last third's median queue depth to stay within two requests of the first
  third's median or below it, and at least one reading below half capacity in
  each third. For bursty load, require at least one sample with queue depth at
  most two in each quiet interval. Report the highest offered grid rate that
  satisfies all criteria.

## Reproduce a trial

Install the service on the inference host and the benchmark extra on the load
generator. Cache the ResNet-18 weights and CIFAR-10 test data before
benchmarking. Set `SERVICE_IP` on each host to the inference host's address on
the private benchmark network. Use one Uvicorn process without the request
access log and keep its output per trial. Start a fresh instance for each
policy, rate, workload, and seed. Keep other compute-heavy work off both hosts
and use the same power mode across trials.

```sh
INFERENCE_BENCHMARK=1 \
INFERENCE_WORKER_COUNT=1 \
INFERENCE_QUEUE_CAPACITY=64 \
INFERENCE_REQUEST_TIMEOUT_SECONDS=0.5 \
INFERENCE_BATCH_POLICY=fixed \
INFERENCE_MAX_BATCH_SIZE=1 \
python -m uvicorn scheduler_service.api:app --host "$SERVICE_IP" \
  --no-access-log > service.log 2>&1
```

This starts individual inference. For fixed batching, take the cap and
`INFERENCE_BATCH_TIMEOUT_SECONDS` from the selected settings. For adaptive
batching, set `INFERENCE_BATCH_POLICY=adaptive`, the selected cap, and
`INFERENCE_ADAPTIVE_MAX_WAIT_SECONDS`, `INFERENCE_ADAPTIVE_ARRIVAL_ALPHA`,
`INFERENCE_ADAPTIVE_EXECUTION_ALPHA`, and `INFERENCE_ADAPTIVE_RESERVE_SECONDS`.
Clear settings left over from previous trials before starting the service.

After Uvicorn reports startup complete, invoke the client on the load generator.
For a bursty trial, append `--burst 1 1`. Save the report even if the client
exits with status 1. Compare service IDs and keep the service log by the JSON.

```sh
python -m benchmarks.cli --endpoint "http://$SERVICE_IP:8000/predict" \
  --data-dir /tmp/inference-cifar10 \
  --seed 701 --rate 15 --warmup-seconds 4 --duration-seconds 12 --drain-seconds 1 \
  --request-timeout-seconds 0.75 --send-tolerance-seconds 0.05 \
  --sample-processes > trial.json
```

## Pilot setup

The pilot used an Apple M2 Pro with 12 cores and 16 GiB of memory, running
macOS 26.4.1 arm64 and Python 3.13.2. The environment used PyTorch 2.15.0,
TorchVision 0.29.2, FastAPI 0.166.0, Uvicorn 0.56.0, HTTPX2 2.18.1, and Pillow
13.0.0. The model and client ran on the same host over loopback.

For each of one and two workers, the sweep used a 15 requests/s steady
workload, a 100 requests/s steady workload, and a 100 requests/s bursty
workload with alternating 1 s active and 1 s quiet intervals. The seed was
71 and windows were 2 s warmup, 4 s measurement, and 1 s drain. Within each
configuration, the three workloads ran in that order against the same
service instance. Use a fresh service for each configuration in the sweep.

- Individual inference used a cap of 1.
- Fixed batching crossed caps of 2 and 4 with timeouts of 2 and 8 ms.
- Adaptive batching tried cap and wait pairs of 4 and 3 ms, 8 and 8 ms, and
  8 and 15 ms, all with arrival and execution smoothing of 0.2 and a 5 ms
  handoff reserve.

The pilot used a queue capacity of 64, server deadline of 500 ms, client
deadline of 750 ms, and an initial send tolerance of 25 ms.

## Pilot observations

The [48-trial sweep](benchmark-pilot.csv) records measurement results for all
configurations. `offered` includes scheduled misses. `drain` counts measurement
requests classified after the cutoff. The timing medians use successful
responses received during measurement. Use rows with missed sends to diagnose
client lag. The initial pilot recorded latency and send lag at client
  submission. Those historical throughput and drain counts use only requests
  scheduled during measurement. Final trials use the accounting above and
  record HTTP transport writes for send qualification and latency.

The 120 ms p95 limit leaves headroom above the observed low-rate p95 of up to
87 ms and excludes the 300–500 ms values seen with saturated queues. All
low-rate trials recorded zero request failures, so the shared 1% limit allows
occasional failures while excluding sustained shedding.

The fixed cap of 2 with an 8 ms timeout recorded the highest rate of
successful completions in both stressed one-worker runs among fixed choices.
At two workers it had the lowest valid low-rate p95 (46.16 ms), and returned
407 of 407 requests at the higher steady rate (98.25 within-window
completions/s). The larger caps performed worse on that steady workload. Some
two-worker fixed burst trials had missed sends under the initial tolerance,
so the fixed selection uses the valid steady readings and the one-worker
sweep. The adaptive cap of 4 with a 3 ms wait gave the most within-window
completions across the two stressed one-worker runs among adaptive
choices. With two workers, it matched the highest adaptive throughput on the
steady workload and had lower p95 on the valid low- and high-rate steady
trials than the cap of 8. Its three workloads had zero send misses.

The one-worker individual trial at 100 requests/s completed 59 of its 86
successful requests during measurement (14.75/s). Drain classified 27 further
successes and 5 server timeouts. It recorded median queueing of 476.42 ms and
median worker execution of 15.92 ms for in-window successes. Measurement
samples captured 4.6–6.2% CPU and 37,536–48,288 KiB RSS for the API, and
109.8–116.7% CPU and 258,944–371,680 KiB RSS for the worker. A separate replay
check with a request held past the drain cutoff classified it as
`drain_timeout`.

In the fault trial, a SIGKILL during a 35 requests/s replay with two workers
produced one 503 from the affected worker and 156 successful responses.
The report retained `Inference worker 0 exited unexpectedly` and the pipe
diagnostic, and the service log retained the traceback. The next trial against
that instance was refused before sending. Restarting the service restored
157 of 157 successful requests on the same replay.

At 150 requests/s with seed 72 and the longer trial windows, 2,339 sends were
scheduled per workload including warmup. The individual policy, fixed
cap 4 with a 2 ms timeout, and adaptive cap 4 with a 3 ms wait each covered both
load shapes with zero missed sends and a worst observed lag of 43.07 ms. The
adaptive cap 8 with an 8 ms wait missed 33 sends in the burst trial at 50 ms
tolerance, with a worst lag of 148.74 ms. The same configuration had already
missed 36 sends in the shorter 100 requests/s burst run. At 150 requests/s,
these probes were past saturation, with p95 above 475 ms and substantial
timeouts and rejections.

The selected fixed cap of 2 with an 8 ms timeout also missed 15 sends in the
150 requests/s burst trial on loopback. The maximum lag was 60.29 ms and the
CLI exited with status 1. This run exercised the service-side sampling path,
which returned 35 complete readings for the API and both workers. A repeat
  with transport tracing captured all 2,339 header writes and 34 complete
  process readings. The maximum header-write lag was 25.89 ms, while the
  longest time from submission to the header write was 18.58 ms. Lag varied
  across runs on the same host.

The repeated loopback stalls justify a dedicated load generator for every
final policy. Keep the 50 ms tolerance to detect those stalls. Before using
the held-out seeds, qualify the separate generator with seed 72 at the top
grid rate in both shapes and verify zero missed sends and complete process
samples. Retain the same generator for the entire final matrix.

## Run the final matrix

**TODO: Connect and qualify a separate load-generator host before running the
held-out matrix.** The final comparison must not use the inference host as its
own load generator: loopback runs missed sends at the frozen 50 ms tolerance.
Use two machines on the same private network. The inference host runs the
service; the load host runs the client and CIFAR-10 data. Permit the load host
to reach the inference host on the benchmark port (8000 by default), and set
`SERVICE_IP` to the inference host's private address on both machines.

On the load host, check out the same repository revision as the inference
host, install the benchmark extra, and cache the CIFAR-10 test split. On the
inference host, use the repository's service environment and cached ResNet-18
weights. The matrix runner connects from the inference host to the load host
with noninteractive SSH, so configure a key for the account that can access
the checkout and data directory. For example, from the inference host:

```sh
ssh-keygen -t ed25519 -f ~/.ssh/inference-benchmark -N ''
ssh-copy-id -i ~/.ssh/inference-benchmark.pub "$LOAD_SSH_TARGET"
ssh -i ~/.ssh/inference-benchmark "$LOAD_SSH_TARGET" \
  'hostname && git -C /path/to/inference-scheduler rev-parse HEAD'
```

If the key is not the default SSH identity, add it to the SSH agent or configure
the target in `~/.ssh/config` so batch-mode SSH can use it. Keep the service
port reachable only on the private benchmark network. At launch and on resume,
the runner checks both checkouts for local changes to benchmark and service
source files and `pyproject.toml`; keep those files fixed throughout the run.
Then set the paths and run the qualification first:

```sh
export SERVICE_IP=192.168.1.20
export LOAD_SSH_TARGET=benchmark@192.168.1.30
export LOAD_CHECKOUT=/path/to/inference-scheduler
export LOAD_CIFAR10_DIR=/path/to/cifar10
python -m benchmarks.matrix --service-ip "$SERVICE_IP" \
  --generator "$LOAD_SSH_TARGET" --remote-checkout "$LOAD_CHECKOUT" \
  --data-dir "$LOAD_CIFAR10_DIR" --qualify-only
```

The example IPs and paths are placeholders. Qualification runs the fixed
two-worker policy at 150 requests/s for both workload shapes; inspect the
retained reports and diagnostics and proceed only when both runs have no missed
sends and complete process samples. Then run the same command without
`--qualify-only` to start the held-out matrix:

```sh
python -m benchmarks.matrix --service-ip "$SERVICE_IP" \
  --generator "$LOAD_SSH_TARGET" --remote-checkout "$LOAD_CHECKOUT" \
  --data-dir "$LOAD_CIFAR10_DIR"
```

The runner first qualifies the generator at 150 requests/s against fixed
batching with two workers using seed 72, in both workload shapes. Use
`--qualify-only` to stop after these checks. The main run starts 360 independent
service instances, plus retries. Allow at least 102 minutes of replay time
plus service startup and client preparation. Run one matrix process per
results directory. Rerun the same command after an interruption to preserve
valid attempts and retry the first unfinished trial. Keep the same revision, hosts, and paths
when resuming. An attempt without a usable queue sample in every stability
segment is invalid. The runner stops after
two failed attempts at a trial by default.

**TODO: Run the benchmark test suite and type checks after the final host is
connected and before treating the results as complete.**

The default output directory is `benchmarks/results/`. Each trial has a
directory named by worker count, workload, rate, seed, and policy under
`trials/`. Generator qualification reports use `qualification/`. Every
`attempt-*` directory keeps the service log, client stderr when invoked,
and `status.json` with its validity and diagnostics. Interrupted attempts
remain invalid and are retried on resume. Reports are compressed
as `trial.json.gz`. If the client cannot produce a JSON report, any partial
response is retained as `client.stdout`. `hosts.json` identifies the inference
and load hosts used across the matrix.

## Regenerate the summary and figures

```sh
python -m pip install -e '.[analysis]'
python -m benchmarks.analyze --readme README.md
```

This reads saved trial reports and writes `final-summary.csv`, `per-trial.csv`,
and both SVG and PNG versions of `policy-comparison` and
`matched-queue-depth`. The queue figure uses the two 100 requests/s workload
shapes at each worker count. The README table updates only when all 120
configurations have three valid trials. Use `--csv-only` without the
`--readme` flag to inspect partial results without plotting dependencies.

The summary reports the median and observed range across valid trials, with
relative paths to the source reports and invalid attempt directories. Empty
metric fields indicate no usable observations. CPU and resident memory are
trial medians over process samples within measurement. Worker values sum
the worker processes at each sample, so worker CPU can exceed 100% and
worker RSS can include shared pages. Queueing and execution means use
successful measurement requests, including those completing during drain.
Execution times are per response and can repeat within one batch.
