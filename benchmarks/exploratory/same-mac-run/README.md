# Exploratory same-Mac policy comparison

27 of 27 trials were valid. The service and load generator shared one Mac over loopback.
These results describe that setup. The dedicated-generator comparison for issue #8 remains pending.

## Setup

- Host platform: macOS-26.4.1-arm64-arm-64bit-Mach-O. Python 3.13.2.
- Service and replay source revision: `170471b8f8a1f6d66254448690b356b386809cee`.
- ResNet-18 CPU inference with one worker and CIFAR-10 test images. FIFO capacity 64, server deadline 500 ms, client deadline 750 ms.
- Individual inference cap 1, fixed cap 2 and timeout 8 ms, adaptive cap 4 and max wait 3 ms with smoothing 0.2 and reserve 5 ms.
- Each trial ran 4 s of warmup, 12 s of measurement, and 1 s of drain against a fresh service. Bursts alternated 1 s active and 1 s quiet.
- Paired seeds 807, 810, 855. Policy order rotated across seeds. These are the first three seeds starting at 801 with at least 15 ms between the last scheduled send and each phase end for every tested workload. Selection used planned arrival times before measuring any policy.
- A trial needed zero missed sends, verified body writes within the 50 ms tolerance and phase boundaries, healthy processes, and usable queue readings in all stability segments.

## Results

The table shows the median and observed range across complete paired seeds, meaning all three policies had a valid run for the seed and workload.
A pass meets the 120 ms p95 limit, 1% failure limit, and the frozen queue-stability check in that trial.

| Workload | Offered req/s | Policy | Valid trials | Paired seeds | Throughput req/s | Mean latency ms | p95 latency ms | Failures % | Passes among paired trials |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| steady | 15 | individual | 3/3 | 3 | 14.3 [13.8–16.2] | 25.1 [24.5–27.0] | 44.1 [37.9–45.2] | 0.0 [0.0–0.0] | 3/3 |
| steady | 15 | fixed | 3/3 | 3 | 14.4 [13.8–16.2] | 35.1 [33.8–36.2] | 53.5 [51.7–55.7] | 0.0 [0.0–0.0] | 3/3 |
| steady | 15 | adaptive | 3/3 | 3 | 14.3 [13.8–16.2] | 30.2 [27.5–30.2] | 51.9 [45.9–55.7] | 0.0 [0.0–0.0] | 3/3 |
| steady | 60 | individual | 3/3 | 3 | 54.2 [53.5–56.6] | 264.6 [119.5–344.3] | 487.3 [266.0–489.2] | 10.5 [0.0–12.0] | 0/3 |
| steady | 60 | fixed | 3/3 | 3 | 60.1 [56.5–61.6] | 212.8 [123.2–227.8] | 353.3 [235.9–471.1] | 0.0 [0.0–0.3] | 0/3 |
| steady | 60 | adaptive | 3/3 | 3 | 56.6 [56.2–60.1] | 117.6 [95.1–234.3] | 235.4 [201.5–461.5] | 0.0 [0.0–7.4] | 0/3 |
| bursty | 60 | individual | 3/3 | 3 | 30.6 [30.4–34.9] | 275.4 [272.2–286.4] | 494.3 [493.2–496.5] | 48.8 [39.5–49.4] | 0/3 |
| bursty | 60 | fixed | 3/3 | 3 | 30.6 [30.1–30.7] | 274.6 [265.9–279.2] | 489.9 [485.3–492.8] | 49.3 [47.0–49.4] | 0/3 |
| bursty | 60 | adaptive | 3/3 | 3 | 27.2 [23.9–29.8] | 278.0 [271.9–280.8] | 483.0 [482.6–484.5] | 54.3 [48.3–60.5] | 0/3 |

The [per-trial CSV](per-trial.csv) includes queueing, execution, CPU, memory, failures, and missed sends for valid trials. Each [trial directory](trials/) has the client report and server log when available. See [setup.json](setup.json) for the machine-readable run configuration.

## Figures

[Policy comparison (SVG)](policy-comparison.svg) · [PNG](policy-comparison.png)

[Matched queue depth (SVG)](matched-queue-depth.svg) · [PNG](matched-queue-depth.png)

## Findings

- **Highest tested passing rate.** All three policies passed all three trials at 15 requests/s steady. No policy passed at 60 requests/s steady or bursty. Only 60 requests/s was tested for the bursty workload, so this run establishes no passing bursty rate.
- **At 15 requests/s steady, individual inference had the lowest latency in every paired trial.** Fixed and adaptive batching added median paired p95 delays of 11.6 ms and 8.0 ms, respectively, with essentially unchanged throughput and zero failures. Mean queueing was 4.3 ms for individual inference, 10.1 ms for fixed batching, and 5.7 ms for adaptive batching across the trial medians.
- **At 60 requests/s steady, batching improved p95 in every pair with individual inference.** Adaptive had the lowest p95 in all three seeds and lowered paired p95 by a median 34.4 ms versus fixed. Fixed had the highest median throughput at 60.1 requests/s and met the failure-rate limit in all three trials. All policies exceeded the p95 target in all three trials. One adaptive trial also failed queue stability when its first and last third medians rose from 0.5 to 8 queued requests.
- **At 60 requests/s average bursty load, every policy delivered roughly half the offered rate.** The nominal rate during each active second was 120 requests/s. Queues reached median trial peaks of 57–61 requests and returned to at most two queued requests in all 54 quiet intervals. Servers reported 3,111 timeouts and 67 queue-full rejections over 6,396 attempts. The quiet periods let the backlog clear, even though the service missed both the p95 and failure-rate targets.
- **A lower p95 under overload can coincide with worse delivery.** Adaptive had the lowest bursty p95 but delivered a median 27.2 requests/s and failed 54.3% of requests, versus 30.6 requests/s and 48.8% failures for individual inference. The p95 only includes successful requests, so throughput and failures matter when comparing these trials.
- **Generator and resource measurements.** The largest scheduled-to-body-write delay was 36.69 ms, within the 50 ms tolerance, and all 27 trials had zero missed sends. At 60 requests/s steady, median sampled worker CPU was approximately 115–117% across policies, up from 30–33% at 15 requests/s. Worker RSS varied within policies, so three trials give an observed range without establishing a consistent memory ranking.

## Service targets and queue stability

| Workload | Offered req/s | Policy | p95 ≤ 120 ms | Failures ≤ 1% | Stable queue | All three targets |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| steady | 15 | individual | 3/3 | 3/3 | 3/3 | 3/3 |
| steady | 15 | fixed | 3/3 | 3/3 | 3/3 | 3/3 |
| steady | 15 | adaptive | 3/3 | 3/3 | 3/3 | 3/3 |
| steady | 60 | individual | 0/3 | 1/3 | 3/3 | 0/3 |
| steady | 60 | fixed | 0/3 | 3/3 | 3/3 | 0/3 |
| steady | 60 | adaptive | 0/3 | 2/3 | 2/3 | 0/3 |
| bursty | 60 | individual | 0/3 | 0/3 | 3/3 | 0/3 |
| bursty | 60 | fixed | 0/3 | 0/3 | 3/3 | 0/3 |
| bursty | 60 | adaptive | 0/3 | 0/3 | 3/3 | 0/3 |

## Queueing and service resources

Entries are trial medians and ranges. Each CPU and RSS value is the median of the in-window process readings in that trial. Worker CPU is relative to a single logical CPU. Queueing and execution means use successful measurement requests, including requests completing during drain. Execution measures the whole batch and can repeat across requests.

| Workload | Offered req/s | Policy | Mean queueing (ms) | Mean execution (ms) | Median queue depth | Peak queue depth | API CPU (%) | Worker CPU (%) | API RSS (MiB) | Worker RSS (MiB) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| steady | 15 | individual | 4.3 [2.8–4.4] | 20.2 [19.5–21.0] | 0.0 [0.0–0.0] | 1.0 [0.0–2.0] | 1.2 [1.2–1.3] | 32.9 [31.1–33.0] | 32.6 [29.3–42.8] | 226.0 [150.3–351.8] |
| steady | 15 | fixed | 10.1 [9.8–10.6] | 23.8 [21.4–24.4] | 0.0 [0.0–0.0] | 1.0 [1.0–2.0] | 1.2 [1.1–1.2] | 30.1 [29.6–33.6] | 29.5 [29.5–38.1] | 304.9 [177.4–366.9] |
| steady | 15 | adaptive | 5.7 [4.0–6.4] | 22.4 [22.0–22.9] | 0.0 [0.0–0.0] | 1.0 [1.0–1.0] | 1.2 [1.1–1.3] | 32.5 [30.5–39.2] | 29.8 [28.9–31.7] | 224.6 [173.8–295.4] |
| steady | 60 | individual | 247.0 [101.8–326.1] | 16.6 [16.5–16.9] | 16.5 [5.0–20.0] | 34.0 [22.0–37.0] | 3.5 [3.3–3.8] | 114.9 [114.8–116.5] | 37.0 [34.4–37.3] | 190.0 [149.9–210.4] |
| steady | 60 | fixed | 179.9 [90.2–195.3] | 31.6 [31.1–31.7] | 9.0 [3.5–11.5] | 20.0 [16.0–28.0] | 2.8 [2.8–3.0] | 116.9 [111.3–117.2] | 34.2 [33.5–38.4] | 195.2 [184.9–346.6] |
| steady | 60 | adaptive | 63.4 [46.2–173.0] | 52.8 [47.6–59.6] | 3.0 [1.0–14.0] | 13.0 [12.0–31.0] | 2.5 [2.5–2.7] | 116.2 [111.4–119.2] | 37.9 [37.3–38.1] | 351.5 [254.1–432.7] |
| bursty | 60 | individual | 257.6 [254.7–268.4] | 16.8 [16.3–16.8] | 17.0 [17.0–18.0] | 61.0 [61.0–63.0] | 3.3 [3.1–3.5] | 100.0 [97.9–100.1] | 39.0 [35.2–39.2] | 317.8 [151.9–331.9] |
| bursty | 60 | fixed | 240.6 [231.0–245.7] | 32.7 [32.3–33.6] | 18.0 [15.0–19.0] | 57.0 [57.0–62.0] | 3.0 [2.9–3.1] | 105.0 [93.6–107.3] | 35.8 [35.0–36.4] | 182.1 [178.2–196.0] |
| bursty | 60 | adaptive | 211.0 [206.5–211.1] | 65.3 [63.9–67.7] | 15.0 [13.0–19.0] | 61.0 [60.0–62.0] | 2.9 [2.8–3.7] | 103.4 [93.4–104.9] | 32.5 [31.9–32.6] | 232.9 [219.9–247.8] |

## Failures and generator diagnostics

Attempt and outcome counts are totals across three trials. Drain counts include work outstanding at measurement end and can overlap the measurement failure counts. Send lag is the median and range of each trial's largest scheduled-to-body-write delay, including warmup.

| Workload | Offered req/s | Policy | Attempted | Failed | Failure breakdown | Drain outcomes | Missed sends | Maximum body-write lag (ms) |
| --- | ---: | --- | ---: | ---: | --- | --- | ---: | ---: |
| steady | 15 | individual | 531 | 0 | — | 1 success | 0 | 11.89 [3.09–12.68] |
| steady | 15 | fixed | 531 | 0 | — | 2 success | 0 | 13.86 [11.16–19.31] |
| steady | 15 | adaptive | 531 | 0 | — | 2 success | 0 | 12.48 [11.95–14.04] |
| steady | 60 | individual | 2132 | 162 | 162 server timeout | 42 success | 0 | 10.97 [10.11–11.67] |
| steady | 60 | fixed | 2132 | 2 | 2 server timeout | 28 success | 0 | 10.62 [9.58–12.23] |
| steady | 60 | adaptive | 2132 | 53 | 53 server timeout | 29 success | 0 | 11.75 [10.95–14.41] |
| bursty | 60 | individual | 2132 | 981 | 22 rejected, 959 server timeout | — | 0 | 15.20 [9.48–16.82] |
| bursty | 60 | fixed | 2132 | 1036 | 19 rejected, 1017 server timeout | — | 0 | 11.90 [8.95–36.69] |
| bursty | 60 | adaptive | 2132 | 1161 | 26 rejected, 1135 server timeout | — | 0 | 14.37 [12.80–36.32] |

## Paired policy differences

Each difference subtracts the reference policy at the same seed before taking the median and observed range. Failure-rate differences are in percentage points. Three pairs per workload support a descriptive comparison.

| Workload | Offered req/s | Policy difference | Throughput (req/s) | p95 latency (ms) | Failure rate (pp) |
| --- | ---: | --- | ---: | ---: | ---: |
| steady | 15 | fixed − individual | 0.00 [-0.08–0.08] | 11.62 [8.34–13.82] | 0.00 [0.00–0.00] |
| steady | 15 | adaptive − individual | 0.00 [-0.08–0.00] | 7.99 [6.77–11.65] | 0.00 [0.00–0.00] |
| steady | 15 | adaptive − fixed | 0.00 [-0.08–0.00] | -1.56 [-5.83–0.03] | 0.00 [0.00–0.00] |
| steady | 60 | fixed − individual | 5.83 [-0.08–8.08] | -30.05 [-133.94–-18.10] | -10.24 [-11.98–0.00] |
| steady | 60 | adaptive − individual | 1.92 [0.00–6.58] | -64.47 [-251.83–-27.71] | -3.09 [-11.98–0.00] |
| steady | 60 | adaptive − fixed | -1.50 [-3.92–0.08] | -34.42 [-117.89–-9.61] | 0.00 [0.00–7.15] |
| bursty | 60 | fixed − individual | -0.33 [-4.33–0.08] | -3.26 [-11.19–-1.49] | 0.56 [-0.14–7.50] |
| bursty | 60 | adaptive − individual | -5.08 [-6.67–-3.25] | -10.19 [-13.88–-9.74] | 8.80 [5.47–11.02] |
| bursty | 60 | adaptive − fixed | -2.92 [-6.75–-0.75] | -6.93 [-8.25–-2.69] | 4.91 [1.30–11.16] |

[Machine-readable summary](benchmark-summary.csv)
