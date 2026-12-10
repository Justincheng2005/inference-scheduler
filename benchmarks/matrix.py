"""Run the frozen final benchmark matrix from the inference host."""

import argparse
import fcntl
import gzip
from http.client import HTTPConnection
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import signal
import subprocess
import sys
import time
from types import FrameType
from typing import Any


RESULTS = Path("benchmarks/results")
POLICIES = ("individual", "fixed", "adaptive")
WORKLOADS = ("steady", "bursty")
WORKERS = (1, 2)
RATES = (15, 25, 35, 45, 60, 75, 90, 100, 125, 150)
SEEDS = (701, 719, 743)
QUEUE_CAPACITY = 64
WARMUP = 4
DURATION = 12
P95_LIMIT_MS = 120
FAILURE_LIMIT_PCT = 1

POLICY_ENV = {
    "individual": {"MAX_BATCH_SIZE": "1"},
    "fixed": {"MAX_BATCH_SIZE": "2", "BATCH_TIMEOUT_SECONDS": ".008"},
    "adaptive": {
        "BATCH_POLICY": "adaptive", "MAX_BATCH_SIZE": "4",
        "ADAPTIVE_MAX_WAIT_SECONDS": ".003", "ADAPTIVE_ARRIVAL_ALPHA": ".2",
        "ADAPTIVE_EXECUTION_ALPHA": ".2", "ADAPTIVE_RESERVE_SECONDS": ".005",
    },
}

SOURCE_STATUS = [
    "git", "status", "--porcelain", "--untracked-files=all", "--",
    ":(glob)benchmarks/*.py", "scheduler_service", "pyproject.toml",
]


def trial_path(
    root: Path, policy: str, workload: str, workers: int, rate: int, seed: int
) -> Path:
    section = "qualification" if seed == 72 else "trials"
    return root / section / f"{workers}w-{workload}-{rate}-{seed}-{policy}"


def startup(host: str, port: int, process: subprocess.Popen[bytes]) -> str:
    deadline = time.monotonic() + 310
    while process.poll() is None and time.monotonic() < deadline:
        connection = HTTPConnection(host, port, timeout=1)
        try:
            connection.request("GET", "/benchmark/status")
            response = connection.getresponse()
            if response.status == 200:
                status = json.loads(response.read())
                if status["api_pid"] != process.pid:
                    raise RuntimeError("The benchmark port is occupied by another service")
                return str(status["service_id"])
        except OSError:
            pass
        finally:
            connection.close()
        time.sleep(0.25)
    raise RuntimeError("Service did not become ready. See service.log.")


def backlog_segments(workload: str) -> list[tuple[float, float]]:
    if workload == "steady":
        third = DURATION / 3
        return [(index * third, (index + 1) * third) for index in range(3)]
    return [(quiet, quiet + 1) for quiet in range(1, DURATION, 2)]


def write_status(path: Path, data: dict[str, Any]) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n")
    pending.replace(path)


def read_report(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        report: dict[str, Any] = json.load(stream)
    return report


def stop_service(process: subprocess.Popen[bytes]) -> None:
    try:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        pass
    finally:
        # The API process may have exited while its workers are still running.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def run_trial(
    args: argparse.Namespace, directory: Path, policy: str, workload: str,
    workers: int, rate: int, seed: int,
) -> bool:
    directory.mkdir(parents=True, exist_ok=True)
    previous = sorted(directory.glob("attempt-*"))
    for attempt in previous:
        status = attempt / "status.json"
        if status.exists() and json.loads(status.read_text())["valid"]:
            return True

    for number in range(len(previous) + 1, len(previous) + args.attempts + 1):
        attempt = directory / f"attempt-{number:04d}"
        attempt.mkdir()
        status = attempt / "status.json"
        write_status(status, {"valid": False, "reasons": ["Attempt did not finish"]})
        print(attempt, flush=True)
        settings = {
            "BENCHMARK": "1", "WORKER_COUNT": str(workers),
            "QUEUE_CAPACITY": str(QUEUE_CAPACITY), "REQUEST_TIMEOUT_SECONDS": ".5",
            **POLICY_ENV[policy],
        }
        env = {key: value for key, value in os.environ.items() if not key.startswith("INFERENCE_")}
        env.update({f"INFERENCE_{key}": value for key, value in settings.items()})
        client = [
            args.remote_python, "-m", "benchmarks.cli",
            "--endpoint", f"http://{args.service_ip}:{args.port}/predict",
            "--data-dir", args.data_dir, "--seed", str(seed), "--rate", str(rate),
            "--warmup-seconds", str(WARMUP), "--duration-seconds", str(DURATION),
            "--drain-seconds", "1", "--request-timeout-seconds", ".75",
            "--send-tolerance-seconds", ".05", "--sample-processes",
        ]
        if workload == "bursty":
            client.extend(("--burst", "1", "1"))
        command = f"cd {shlex.quote(args.remote_checkout)} && exec {shlex.join(client)}"
        raw = attempt / "client.stdout"
        reasons: list[str] = []
        try:
            with (attempt / "service.log").open("wb") as log:
                process = subprocess.Popen(
                    [sys.executable, "-m", "uvicorn", "scheduler_service.api:app",
                     "--host", args.service_ip, "--port", str(args.port), "--workers", "1", "--no-access-log"],
                    env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
                try:
                    service_id = startup(args.service_ip, args.port, process)
                    with raw.open("wb") as output, (attempt / "client.stderr").open("wb") as errors:
                        completed = subprocess.run(
                            ["ssh", "-o", "BatchMode=yes", "--", args.generator, command],
                            stdout=output, stderr=errors, timeout=90,
                        )
                    if completed.returncode:
                        reasons.append(f"Load generator exited with status {completed.returncode}")
                    report = json.loads(raw.read_text())
                    reasons.extend(report["invalid_reasons"])
                    samples = report["samples"]
                    if "started_monotonic" not in report or not samples:
                        reasons.append("Missing measurement or health samples")
                    if any(
                        sample["service_id"] != service_id
                        or len(sample["worker_pids"]) != workers
                        or {item["pid"] for item in sample["processes"]}
                        != {sample["api_pid"], *sample["worker_pids"]}
                        for sample in samples
                    ):
                        reasons.append("Incomplete process samples or unexpected service identity")
                    if not reasons:
                        measurement_start = report["started_monotonic"] + WARMUP
                        for begin, end in backlog_segments(workload):
                            if not any(
                                measurement_start + begin <= sample["monotonic_seconds"]
                                <= sample["status_received_monotonic_seconds"] <= measurement_start + end
                                for sample in samples
                            ):
                                reasons.append(f"No queue sample within measurement seconds {begin:g}–{end:g}")
                    with raw.open("rb") as source, gzip.open(attempt / "trial.json.gz", "wb") as output:
                        shutil.copyfileobj(source, output)
                    raw.unlink()
                finally:
                    stop_service(process)
        except (KeyboardInterrupt, SystemExit) as error:
            detail = str(error) or type(error).__name__
            reasons.append(f"Attempt interrupted ({detail})")
            write_status(status, {"valid": False, "reasons": reasons})
            raise
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.TimeoutExpired) as error:
            reasons.append(str(error))
        write_status(status, {"valid": not reasons, "reasons": reasons})
        if not reasons:
            return True
    return False


def terminate(signum: int, _frame: FrameType | None) -> None:
    raise SystemExit(128 + signum)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service-ip", required=True, type=IPv4Address)
    parser.add_argument("--generator", required=True, help="SSH target for the separate load host")
    parser.add_argument("--remote-checkout", required=True)
    parser.add_argument("--remote-python", default=".venv/bin/python")
    parser.add_argument("--data-dir", required=True, help="CIFAR-10 cache on the load host")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--attempts", type=int, default=2, help="Maximum new attempts per trial")
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--qualify-only", action="store_true")
    args = parser.parse_args()
    if not args.service_ip.is_private or args.service_ip.is_loopback or args.service_ip.is_unspecified:
        parser.error("--service-ip must be a non-loopback private service address")
    args.service_ip = str(args.service_ip)
    if args.attempts < 1:
        parser.error("--attempts must be positive")

    args.results.mkdir(parents=True, exist_ok=True)
    lock = os.open(args.results, os.O_RDONLY)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("A matrix process is already writing to this results directory")
        signal.signal(signal.SIGTERM, terminate)
        signal.signal(signal.SIGHUP, terminate)
        run_matrix(args)
    finally:
        os.close(lock)


def run_matrix(args: argparse.Namespace) -> None:
    if subprocess.check_output(SOURCE_STATUS, text=True).strip():
        raise SystemExit("Commit or set aside local benchmark source changes on the inference host")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    remote_checkout = shlex.quote(args.remote_checkout)
    generator_host, generator_revision, *generator_changes = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "--", args.generator,
         f"cd {remote_checkout} && hostname && git rev-parse HEAD && {shlex.join(SOURCE_STATUS)}"],
        text=True, timeout=20,
    ).splitlines()
    if generator_changes:
        raise SystemExit("Commit or set aside local benchmark source changes on the load-generator host")
    if generator_host.casefold() == platform.node().casefold():
        raise SystemExit("The inference and load-generator hosts must be separate")
    if generator_revision != revision:
        raise SystemExit("The inference and load-generator checkouts must be at the same revision")
    manifest = args.results / "hosts.json"
    hosts = {
        "inference_host": platform.node(), "inference_platform": platform.platform(),
        "revision": revision, "service_ip": args.service_ip, "port": args.port,
        "generator_host": generator_host, "generator_checkout": args.remote_checkout,
        "generator_python": args.remote_python, "generator_data_dir": args.data_dir,
        "generator_ssh_target": args.generator,
    }
    if manifest.exists() and json.loads(manifest.read_text()) != hosts:
        raise SystemExit("Use the same revision, hosts, and paths for all trials in this results directory")
    if not manifest.exists():
        write_status(manifest, hosts)

    def execute(policy: str, workload: str, workers: int, rate: int, seed: int) -> None:
        directory = trial_path(args.results, policy, workload, workers, rate, seed)
        if not run_trial(args, directory, policy, workload, workers, rate, seed):
            raise SystemExit(f"No valid trial in {directory}. Inspect diagnostics before resuming.")

    for workload in WORKLOADS:
        execute("fixed", workload, 2, RATES[-1], 72)
    if args.qualify_only:
        return
    for workers in WORKERS:
        for workload in WORKLOADS:
            for rate in RATES:
                for rotation, seed in enumerate(SEEDS):
                    for policy in POLICIES[rotation:] + POLICIES[:rotation]:
                        execute(policy, workload, workers, rate, seed)


if __name__ == "__main__":
    main()
