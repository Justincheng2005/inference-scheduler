import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys


def test_analysis_requires_all_three_trials_to_clear_every_quiet_interval(
    tmp_path: Path,
) -> None:
    for seed, p95 in [(701, 0.08), (719, 0.09), (743, 0.10)]:
        trial = tmp_path / "trials" / f"1w-bursty-100-{seed}-individual" / "attempt-0001"
        trial.mkdir(parents=True)
        (trial / "status.json").write_text('{"valid": true, "reasons": []}')
        samples = [
            {
                "monotonic_seconds": 105.25 + 2 * cycle,
                "status_received_monotonic_seconds": 105.30 + 2 * cycle,
                "queue_depth": 3 if seed == 743 and cycle == 5 else 2,
                "api_pid": 5,
                "worker_pids": [6],
                "processes": [
                    {"pid": 5, "cpu_percent": 7, "rss_kib": 2},
                    {"pid": 6, "cpu_percent": 80, "rss_kib": 15},
                ],
            }
            for cycle in range(6)
        ]
        # A low reading whose status response arrives outside the last quiet period.
        samples.append({
            **samples[-1], "monotonic_seconds": 115.99,
            "status_received_monotonic_seconds": 116.01, "queue_depth": 0,
        })
        with gzip.open(trial / "trial.json.gz", "wt") as stream:
            json.dump({
                "started_monotonic": 100, "samples": samples,
                "sends": [{"outcome": "success", "server_timing": "queue;dur=4, worker;dur=9"}],
                "warmup_sends": [], "successful": 1, "missed": 0, "failures": {},
                "successful_completions_per_second": 70, "mean_latency_seconds": 0.06,
                "p95_latency_seconds": p95,
            }, stream)

    subprocess.run(
        [sys.executable, "-m", "benchmarks.analyze", "--results", str(tmp_path), "--csv-only"],
        check=True,
    )
    with (tmp_path / "final-summary.csv").open() as stream:
        row, = csv.DictReader(stream)
    assert row["valid_trials"] == "3"
    assert row["p95_latency_ms_min"] == "80"
    assert row["p95_latency_ms_median"] == "90"
    assert row["p95_latency_ms_max"] == "100"
    assert row["latency_met"] == row["failure_rate_met"] == "true"
    assert row["backlog_met"] == row["passed"] == "false"
    assert len(json.loads(row["valid_reports"])) == 3
