import argparse
import asyncio
import json
from dataclasses import asdict
from io import BytesIO
from math import isfinite
from pathlib import Path

import httpx2

from .monitor import TrialSample, invalid_reasons, monitor_trial
from .replay import Burst, ReplayReport, ScheduledSend, plan_sends, replay, send_is_late


def positive_number(value: str) -> float:
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return number


def send_tolerance(value: str) -> float:
    number = float(value)
    if not isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return number


async def run(args: argparse.Namespace) -> tuple[ReplayReport | None, list[TrialSample]]:
    from torchvision.datasets import CIFAR10  # type: ignore[import-untyped]

    dataset = CIFAR10(args.data_dir, train=False, download=args.download)
    burst = Burst(*args.burst) if args.burst is not None else None
    measurement = plan_sends(
        rate=args.rate,
        duration_seconds=args.duration_seconds,
        seed=args.seed,
        image_count=len(dataset),
        burst=burst,
    )
    warmup: tuple[ScheduledSend, ...] = ()
    if args.warmup_seconds:
        warmup = plan_sends(
            rate=args.rate, duration_seconds=args.warmup_seconds,
            seed=~args.seed, image_count=len(dataset), burst=burst,
        )
    schedule = warmup + tuple(
        ScheduledSend(send.scheduled_at_seconds + args.warmup_seconds, send.image_index)
        for send in measurement
    )

    images = {}
    for index in {entry.image_index for entry in schedule}:
        image, _ = dataset[index]
        with BytesIO() as encoded:
            image.save(encoded, format="PNG")
            images[index] = encoded.getvalue()

    async with httpx2.AsyncClient(
        limits=httpx2.Limits(max_connections=None),
        timeout=None,
        trust_env=False,
    ) as client:
        async def run_replay() -> ReplayReport:
            return await replay(
                client,
                args.endpoint,
                schedule,
                images,
                duration_seconds=args.duration_seconds,
                request_timeout_seconds=args.request_timeout_seconds,
                send_tolerance_seconds=args.send_tolerance_seconds,
                warmup_seconds=args.warmup_seconds,
                drain_seconds=args.drain_seconds,
                measure_transport=args.benchmark_status,
            )

        samples: list[TrialSample] = []
        if args.benchmark_status:
            report = await monitor_trial(
                client, args.endpoint, run_replay, samples, args.sample_processes,
                args.invalid_service_id,
            )
        else:
            report = await run_replay()
        return report, samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay seeded CIFAR-10 HTTP load.")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/predict")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--download", action="store_true", help="Download missing CIFAR-10 data"
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--rate", type=positive_number, required=True,
        help="Mean offered requests per second across a full workload cycle",
    )
    parser.add_argument("--duration-seconds", type=positive_number, required=True)
    parser.add_argument("--warmup-seconds", type=positive_number, default=0)
    parser.add_argument("--drain-seconds", type=positive_number)
    parser.add_argument(
        "--burst", nargs=2, type=positive_number, metavar=("ON_SECONDS", "OFF_SECONDS"),
        help="Alternate active and quiet intervals instead of steady demand",
    )
    parser.add_argument("--request-timeout-seconds", type=positive_number, default=35)
    parser.add_argument(
        "--send-tolerance-seconds", type=send_tolerance,
        help="Skip sends that are later than this tolerance",
    )
    parser.add_argument("--benchmark-status", action="store_true")
    parser.add_argument("--sample-processes", action="store_true")
    parser.add_argument("--invalid-service-id", help="Require a restart of this invalid service")
    args = parser.parse_args()

    endpoint = httpx2.URL(args.endpoint)
    if endpoint.scheme not in ("http", "https") or not endpoint.host:
        parser.error("--endpoint must be an absolute HTTP or HTTPS URL")
    if args.sample_processes or args.invalid_service_id:
        args.benchmark_status = True

    report, samples = asyncio.run(run(args))
    config = {key: value for key, value in vars(args).items()
              if key not in {"data_dir", "download"}}
    reasons = invalid_reasons(samples, args.invalid_service_id)
    if args.benchmark_status and report is not None:
        warmup_missed = sum(send.outcome == "missed" for send in report.warmup_sends)
        if warmup_missed or report.missed:
            reasons.append(
                f"Missed sends: {warmup_missed} during warmup, {report.missed} during measurement"
            )
        late_writes = 0
        missing_writes = 0
        measurement_end = args.warmup_seconds + args.duration_seconds
        for send in [*report.warmup_sends, *report.sends]:
            if send.outcome == "missed":
                continue
            if send.sent_at_seconds is None or send.body_written_at_seconds is None:
                missing_writes += 1
                continue
            if send_is_late(
                send.scheduled_at_seconds, send.body_written_at_seconds,
                warmup_end=args.warmup_seconds, measurement_end=measurement_end,
                tolerance=args.send_tolerance_seconds,
            ):
                late_writes += 1
        if late_writes or missing_writes:
            reasons.append(f"Unverified sends: {late_writes} late writes, {missing_writes} missing writes")
    print(json.dumps({
        "config": config, **(asdict(report) if report else {}),
        "samples": [asdict(sample) for sample in samples], "invalid_reasons": reasons,
    }, indent=2, allow_nan=False))
    if reasons:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
