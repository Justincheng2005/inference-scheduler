import asyncio
from dataclasses import dataclass

from pydantic import BaseModel


@dataclass(frozen=True)
class ProcessSample:
    pid: int
    cpu_percent: float
    rss_kib: int


class BenchmarkStatus(BaseModel):
    service_id: str
    api_pid: int
    worker_pids: list[int]
    queue_depth: int
    worker_failures: list[str]
    processes: list[ProcessSample] | None = None
    process_error: str | None = None


async def sample_processes(pids: list[int]) -> list[ProcessSample]:
    process = await asyncio.create_subprocess_exec(
        "ps", "-p", ",".join(map(str, pids)), "-o", "pid=,pcpu=,rss=",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await process.communicate()
    samples = []
    for line in stdout.splitlines():
        pid, cpu, rss = line.split()
        samples.append(ProcessSample(int(pid), float(cpu), int(rss)))
    if process.returncode or {sample.pid for sample in samples} != set(pids):
        raise ValueError(f"Missing process samples for {pids}: {stderr.decode().strip()}")
    return samples
