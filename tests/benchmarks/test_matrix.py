import argparse
import json
from pathlib import Path
import signal
from unittest.mock import Mock

import pytest

from benchmarks import matrix


def test_stop_service_kills_group_after_api_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    process = Mock(pid=123, **{"poll.return_value": 1})
    kill_group = Mock()
    monkeypatch.setattr(matrix.os, "killpg", kill_group)

    matrix.stop_service(process)

    process.terminate.assert_not_called()
    kill_group.assert_called_once_with(123, signal.SIGKILL)
    process.wait.assert_called_once_with()


@pytest.mark.parametrize("interruption", [KeyboardInterrupt(), SystemExit(143)])
def test_interrupted_trial_records_invalid_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, interruption: BaseException,
) -> None:
    process = Mock()
    stop_service = Mock()
    monkeypatch.setattr(matrix.subprocess, "Popen", Mock(return_value=process))
    monkeypatch.setattr(matrix, "startup", Mock(side_effect=interruption))
    monkeypatch.setattr(matrix, "stop_service", stop_service)
    args = argparse.Namespace(
        attempts=2, remote_python="python", service_ip="192.168.1.10",
        port=8000, data_dir="data", remote_checkout="checkout",
    )

    with pytest.raises(type(interruption)):
        matrix.run_trial(args, tmp_path, "fixed", "steady", 1, 100, 701)

    stop_service.assert_called_once_with(process)
    assert [path.name for path in tmp_path.iterdir()] == ["attempt-0001"]
    status = json.loads((tmp_path / "attempt-0001" / "status.json").read_text())
    assert not status["valid"]
    assert status["reasons"][0].startswith("Attempt interrupted")


@pytest.mark.parametrize(
    ("command_outputs", "host"),
    [([" M benchmarks/matrix.py\n"], "inference"),
     (["", "revision\n", "generator\nrevision\n M benchmarks/replay.py\n"], "load-generator")],
)
def test_matrix_rejects_local_source_edits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command_outputs: list[str], host: str,
) -> None:
    monkeypatch.setattr(matrix.subprocess, "check_output", Mock(side_effect=command_outputs))
    args = argparse.Namespace(generator="generator", remote_checkout="checkout", results=tmp_path)

    with pytest.raises(SystemExit, match=f"source changes on the {host} host"):
        matrix.run_matrix(args)

    assert not list(tmp_path.iterdir())
