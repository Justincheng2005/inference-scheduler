import asyncio
import json
import sys
from argparse import Namespace

import httpx2
import pytest

from benchmarks import cli
from benchmarks.monitor import TrialSample
from benchmarks.replay import ReplayReport, ScheduledSend, replay


def test_replay_sends_the_next_image_before_the_first_response() -> None:
    async def run() -> None:
        next_send = asyncio.Event()
        first_body = b"first image"
        second_body = b"second image"

        async def predict(request: httpx2.Request) -> httpx2.Response:
            assert request.method == "POST"
            assert request.url.path == "/predict"
            assert request.headers["Content-Type"] == "image/png"
            if request.content == first_body:
                await next_send.wait()
            else:
                assert request.content == second_body
                next_send.set()
            return httpx2.Response(200, json={"label": "prediction"})

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(predict)) as client:
            report = await replay(
                client,
                "http://service/predict",
                (ScheduledSend(0, 0), ScheduledSend(0.01, 1)),
                {0: first_body, 1: second_body},
                duration_seconds=1,
                request_timeout_seconds=0.5,
            )

        first, second = report.sends
        assert first.sent_at_seconds is not None
        assert second.sent_at_seconds is not None
        assert first.completed_at_seconds is not None
        assert first.sent_at_seconds < second.sent_at_seconds < first.completed_at_seconds
        assert report.successful == 2
        assert report.successful_completions_per_second == 2

    asyncio.run(run())


def test_replay_reports_rejections_server_timeouts_and_a_client_deadline() -> None:
    async def run() -> None:
        async def predict(request: httpx2.Request) -> httpx2.Response:
            if request.content == b"slow":
                await asyncio.Event().wait()
            if request.content == b"queue-full":
                return httpx2.Response(
                    503,
                    json={"detail": "Inference queue is full"},
                    headers={"X-Inference-Error": "queue_full"},
                )
            if request.content == b"worker-unavailable":
                return httpx2.Response(503, json={"detail": "Inference worker exited"})
            return httpx2.Response(int(request.content), text="server diagnostic")

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(predict)) as client:
            report = await replay(
                client,
                "http://service/predict",
                tuple(ScheduledSend(0, index) for index in range(5)),
                {
                    0: b"queue-full",
                    1: b"worker-unavailable",
                    2: b"504",
                    3: b"slow",
                    4: b"422",
                },
                duration_seconds=1,
                request_timeout_seconds=0.01,
            )

        assert report.failures == {
            "rejected": 1,
            "server_unavailable": 1,
            "server_timeout": 1,
            "client_timeout": 1,
            "http_error": 1,
        }
        assert [result.status_code for result in report.sends] == [503, 503, 504, None, 422]
        assert report.sends[1].error is not None
        assert "Inference worker exited" in report.sends[1].error
        assert report.successful_completions_per_second == 0
        assert report.mean_latency_seconds is None
        assert report.p95_latency_seconds is None

    asyncio.run(run())


def test_replay_records_a_missed_send_without_posting_it() -> None:
    async def run() -> None:
        async def unexpected_request(request: httpx2.Request) -> httpx2.Response:
            raise AssertionError("A missed request was sent")

        async with httpx2.AsyncClient(
            transport=httpx2.MockTransport(unexpected_request)
        ) as client:
            report = await replay(
                client,
                "http://service/predict",
                (ScheduledSend(0, 0),),
                {0: b"image"},
                duration_seconds=1,
                request_timeout_seconds=1,
                send_tolerance_seconds=0,
            )

        assert report.missed == 1
        assert report.failures == {}
        assert report.sends[0].outcome == "missed"
        assert report.sends[0].sent_at_seconds is None

    asyncio.run(run())


def test_late_completion_counts_for_latency_but_not_window_throughput() -> None:
    async def run() -> None:
        async def predict(request: httpx2.Request) -> httpx2.Response:
            await asyncio.sleep(0.25)
            return httpx2.Response(200, json={"label": "prediction"})

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(predict)) as client:
            report = await replay(
                client,
                "http://service/predict",
                (ScheduledSend(0, 0),),
                {0: b"image"},
                duration_seconds=0.2,
                request_timeout_seconds=1,
            )

        assert report.successful == 1
        assert report.successful_completions_per_second == 0
        assert report.mean_latency_seconds is not None
        assert report.mean_latency_seconds >= 0.25
        assert report.p95_latency_seconds == report.mean_latency_seconds

    asyncio.run(run())


def test_warmup_requests_count_in_the_window_when_they_complete() -> None:
    async def run() -> None:
        measurement_started = asyncio.Event()

        async def predict(request: httpx2.Request) -> httpx2.Response:
            if request.content == b"warmup-success":
                await measurement_started.wait()
            elif request.content == b"warmup-timeout":
                await asyncio.Event().wait()
            else:
                measurement_started.set()
            return httpx2.Response(200)

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(predict)) as client:
            report = await replay(
                client,
                "http://service/predict",
                (ScheduledSend(0, 0), ScheduledSend(0, 1), ScheduledSend(0.1, 2)),
                {0: b"warmup-success", 1: b"warmup-timeout", 2: b"measurement"},
                warmup_seconds=0.1,
                duration_seconds=0.2,
                drain_seconds=0.05,
                request_timeout_seconds=1,
            )

        assert [send.outcome for send in report.warmup_sends] == ["success", "drain_timeout"]
        assert report.successful_completions_per_second == 10
        assert report.successful == 1
        assert report.failures == {}
        assert report.drain_outcomes == {"drain_timeout": 1}

    asyncio.run(run())


def test_monitored_cli_rejects_a_late_image_upload(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def run(args: Namespace) -> tuple[ReplayReport, list[TrialSample]]:
        async def predict(request: httpx2.Request) -> httpx2.Response:
            trace = request.extensions["trace"]
            await trace("http11.send_request_headers.complete", {})
            await asyncio.sleep(0.25)
            await trace("http11.send_request_body.complete", {})
            return httpx2.Response(200)

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(predict)) as client:
            report = await replay(
                client, args.endpoint, (ScheduledSend(0, 0),), {0: b"image"},
                duration_seconds=args.duration_seconds,
                request_timeout_seconds=1,
                send_tolerance_seconds=args.send_tolerance_seconds,
                measure_transport=args.benchmark_status,
            )
        return report, []

    monkeypatch.setattr(cli, "run", run)
    monkeypatch.setattr(sys, "argv", [
        "benchmark", "--data-dir", ".", "--seed", "71", "--rate", "10",
        "--duration-seconds", "1", "--send-tolerance-seconds", "0.2", "--benchmark-status",
    ])

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 1
    report = json.loads(capsys.readouterr().out)
    send = report["sends"][0]
    assert send["sent_at_seconds"] < 0.2 < send["body_written_at_seconds"]
    assert report["invalid_reasons"] == ["Unverified sends: 1 late writes, 0 missing writes"]
