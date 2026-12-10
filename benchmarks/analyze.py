"""Regenerate the final policy comparison from saved benchmark trials."""

import argparse
import csv
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path
from statistics import mean, median
from typing import Any

from .matrix import (
    DURATION, FAILURE_LIMIT_PCT, P95_LIMIT_MS, POLICIES, QUEUE_CAPACITY,
    RATES, RESULTS, SEEDS, WARMUP, WORKERS, WORKLOADS, backlog_segments, read_report, trial_path,
)


METRICS = (
    "throughput_rps", "mean_latency_ms", "p95_latency_ms", "mean_queueing_ms",
    "mean_worker_execution_ms", "median_queue_depth", "peak_queue_depth",
    "api_cpu_pct", "workers_cpu_pct", "api_rss_mib", "workers_rss_mib",
    "failures", "failure_pct", "missed_sends", "warmup_missed_sends",
)
KEY_FIELDS = ("policy", "workload", "workers", "offered_rate_rps")
CRITERIA = ("latency_met", "failure_rate_met", "backlog_met")
START = "<!-- BEGIN FINAL BENCHMARK -->"
END = "<!-- END FINAL BENCHMARK -->"


@dataclass(frozen=True)
class QueueSample:
    start: float
    end: float
    depth: int


@dataclass(frozen=True)
class Trial:
    report: str
    seed: int
    metrics: dict[str, float | None]
    queue: list[QueueSample]
    backlog_met: bool


def analyze_trial(path: Path, root: Path, workload: str, seed: int) -> Trial:
    report = read_report(path)
    started = report["started_monotonic"]
    process_readings: list[tuple[float, float, float, float]] = []
    queue = []
    for sample in report["samples"]:
        start = sample["monotonic_seconds"] - started - WARMUP
        end = sample["status_received_monotonic_seconds"] - started - WARMUP
        if not 0 <= start <= end <= DURATION:
            continue
        queue.append(QueueSample(start, end, sample["queue_depth"]))
        processes = {item["pid"]: item for item in sample["processes"]}
        api = processes[sample["api_pid"]]
        workers = [processes[pid] for pid in sample["worker_pids"]]
        process_readings.append((
            api["cpu_percent"], sum(item["cpu_percent"] for item in workers),
            api["rss_kib"] / 1024, sum(item["rss_kib"] for item in workers) / 1024,
        ))

    segments = [
        [sample.depth for sample in queue if begin <= sample.start and sample.end <= end]
        for begin, end in backlog_segments(workload)
    ]
    if workload == "steady":
        backlog_met = (
            all(depths and min(depths) < QUEUE_CAPACITY / 2 for depths in segments)
            and median(segments[-1]) <= median(segments[0]) + 2
        )
    else:
        backlog_met = all(depths and min(depths) <= 2 for depths in segments)

    timings: dict[str, list[float]] = {"queue": [], "worker": []}
    for send in report["sends"]:
        if send["outcome"] != "success":
            continue
        for timing in (send["server_timing"] or "").split(","):
            name, _, value = timing.strip().partition(";dur=")
            if name in timings:
                timings[name].append(float(value))

    failures = sum(report["failures"].values())
    attempted = report["successful"] + failures
    mean_latency = report["mean_latency_seconds"]
    p95_latency = report["p95_latency_seconds"]
    metrics: dict[str, float | None] = {
        "throughput_rps": report["successful_completions_per_second"],
        "mean_latency_ms": mean_latency * 1000 if mean_latency is not None else None,
        "p95_latency_ms": p95_latency * 1000 if p95_latency is not None else None,
        "mean_queueing_ms": mean(timings["queue"]) if timings["queue"] else None,
        "mean_worker_execution_ms": mean(timings["worker"]) if timings["worker"] else None,
        "median_queue_depth": median(sample.depth for sample in queue) if queue else None,
        "peak_queue_depth": max(sample.depth for sample in queue) if queue else None,
        "failures": failures,
        "failure_pct": failures / attempted * 100 if attempted else None,
        "missed_sends": report["missed"],
        "warmup_missed_sends": sum(send["outcome"] == "missed" for send in report["warmup_sends"]),
    }
    for index, metric in enumerate(("api_cpu_pct", "workers_cpu_pct", "api_rss_mib", "workers_rss_mib")):
        metrics[metric] = median(reading[index] for reading in process_readings) if process_readings else None
    return Trial(str(path.relative_to(root)), seed, metrics, queue, backlog_met)


def criteria(trial: Trial) -> tuple[bool, bool, bool]:
    latency, failure = trial.metrics["p95_latency_ms"], trial.metrics["failure_pct"]
    return (latency is not None and latency <= P95_LIMIT_MS,
            failure is not None and failure <= FAILURE_LIMIT_PCT, trial.backlog_met)


def format_value(value: Any) -> Any:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f"{value:.12g}"
    return value


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: format_value(value) for key, value in row.items()} for row in rows)


def summarize(root: Path) -> tuple[list[dict[str, Any]], dict[tuple[str, str, int, int], list[Trial]]]:
    summaries = []
    trial_rows = []
    groups = {}
    for policy, workload, workers, rate in product(POLICIES, WORKLOADS, WORKERS, RATES):
        key = (policy, workload, workers, rate)
        identity = dict(zip(KEY_FIELDS, key, strict=True))
        valid: list[Trial] = []
        invalid = []
        for seed in SEEDS:
            directory = trial_path(root, *key, seed)
            for attempt in sorted(directory.glob("attempt-*")):
                status = attempt / "status.json"
                if not status.exists() or not json.loads(status.read_text())["valid"]:
                    invalid.append(str(attempt.relative_to(root)))
                    continue
                trial = analyze_trial(attempt / "trial.json.gz", root, workload, seed)
                if any(existing.seed == seed for existing in valid):
                    raise ValueError(f"Multiple valid reports for {directory}")
                valid.append(trial)
                trial_rows.append({
                    **identity, "seed": seed, "report": trial.report, **trial.metrics,
                    **dict(zip(CRITERIA, criteria(trial), strict=True)),
                })
        if not valid and not invalid:
            continue
        groups[key] = valid
        checks = [all(values) for values in zip(*(criteria(trial) for trial in valid))]
        complete = len(valid) == len(SEEDS)
        summary = {
            **identity, "valid_trials": len(valid),
            "valid_reports": json.dumps([trial.report for trial in valid]),
            "invalid_attempts": json.dumps(invalid),
            "passed": all(checks) if complete else "incomplete",
            **dict(zip(CRITERIA, checks if complete else ["incomplete"] * len(CRITERIA), strict=True)),
        }
        for metric in METRICS:
            values = [value for trial in valid if (value := trial.metrics[metric]) is not None]
            for name, aggregate in (("min", min), ("median", median), ("max", max)):
                summary[f"{metric}_{name}"] = aggregate(values) if values else None
        summaries.append(summary)

    write_csv(root / "final-summary.csv", [
        *KEY_FIELDS, "valid_trials", "valid_reports", "invalid_attempts", *CRITERIA, "passed",
        *(f"{metric}_{name}" for metric in METRICS for name in ("min", "median", "max")),
    ], summaries)
    write_csv(root / "per-trial.csv", [*KEY_FIELDS, "seed", "report", *CRITERIA, *METRICS], trial_rows)
    return summaries, groups


def update_readme(readme: Path, root: Path, rows: list[dict[str, Any]]) -> None:
    original = readme.read_text()
    before, start, remainder = original.partition(START)
    _, end, after = remainder.partition(END)
    if not start or not end:
        raise ValueError(f"Missing benchmark markers in {readme}")
    relative = root.resolve().relative_to(readme.resolve().parent).as_posix()
    lines = [
        f"Each rate must pass in all three trials with p95 ≤ {P95_LIMIT_MS} ms,",
        f"failures ≤ {FAILURE_LIMIT_PCT}%, and stable queue depth. The table reports trial medians.",
        "",
        "| Policy | Workload | Workers | Highest passing rate (req/s) | Throughput (req/s) | p95 (ms) | Failure rate |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for policy, workload, workers in product(POLICIES, WORKLOADS, WORKERS):
        choices = [row for row in rows if (row["policy"], row["workload"], row["workers"])
                   == (policy, workload, workers) and row["passed"] is True]
        if choices:
            best = max(choices, key=lambda row: row["offered_rate_rps"])
            result = (f'{best["offered_rate_rps"]} | {best["throughput_rps_median"]:.1f} | '
                      f'{best["p95_latency_ms_median"]:.1f} | {best["failure_pct_median"]:.2f}%')
        else:
            result = "None passed | — | — | —"
        lines.append(f"| {policy.capitalize()} | {workload.capitalize()} | {workers} | {result} |")
    lines.extend([
        "", f"[Full summary]({relative}/final-summary.csv) · [Per-trial metrics]({relative}/per-trial.csv) "
        f"· [Raw reports and diagnostics]({relative}/trials) · [Host qualification]({relative}/qualification)",
        "", f"![Policy comparison across the frozen grid]({relative}/policy-comparison.png)",
        "", f"![Queue depth at the matched offered rate]({relative}/matched-queue-depth.png)",
    ])
    readme.write_text(before + start + "\n\n" + "\n".join(lines) + "\n\n" + end + after)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--csv-only", action="store_true")
    parser.add_argument("--readme", type=Path, help="Update the marked README results after all trials qualify")
    args = parser.parse_args()
    if not (args.results / "trials").is_dir():
        parser.error(f"No final trial directory in {args.results}")
    if args.readme and args.csv_only:
        parser.error("--readme requires figure generation")
    rows, groups = summarize(args.results)
    if not args.csv_only:
        from .figures import render

        passing = {
            (row["policy"], row["workload"], row["workers"], row["offered_rate_rps"])
            for row in rows if row["passed"] is True
        }
        render(args.results, groups, passing)
    if args.readme:
        if len(rows) != len(POLICIES) * len(WORKLOADS) * len(WORKERS) * len(RATES) or any(
            row["passed"] == "incomplete" for row in rows
        ):
            parser.error("The final comparison is incomplete. The README table requires all paired trials.")
        update_readme(args.readme, args.results, rows)


if __name__ == "__main__":
    main()
