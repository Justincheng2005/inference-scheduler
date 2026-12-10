"""Figures for the frozen policy comparison."""

from __future__ import annotations

from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING

import matplotlib  # type: ignore[import-untyped,import-not-found]

matplotlib.use("Agg")

from matplotlib import pyplot as plt  # type: ignore[import-untyped,import-not-found]

from .matrix import (
    DURATION, FAILURE_LIMIT_PCT, P95_LIMIT_MS, POLICIES, QUEUE_CAPACITY,
    WORKERS, WORKLOADS, backlog_segments,
)


if TYPE_CHECKING:
    from .analyze import Trial


COLORS = dict(zip(POLICIES, ("#334155", "#175cd3", "#a32f40"), strict=True))
MARKERS = dict(zip(POLICIES, ("o", "s", "^"), strict=True))
MATCHED_RATE = 100


def save(figure, output: Path) -> None:
    for suffix in ("svg", "png"):
        figure.savefig(output.with_suffix(f".{suffix}"), dpi=160, facecolor="white")
    plt.close(figure)


def render(
    root: Path,
    groups: dict[tuple[str, str, int, int], list[Trial]],
    passing: set[tuple[str, str, int, int]],
) -> None:
    figure, axes = plt.subplots(4, 3, figsize=(15, 9), sharex=True)
    figure.suptitle("CPU inference under steady and bursty demand", fontsize=22, y=0.98)
    figure.subplots_adjust(left=0.11, bottom=0.14, top=0.87, right=0.98, hspace=0.25, wspace=0.23)
    plotted_metrics = (
        ("throughput_rps", "Throughput (req/s)", None),
        ("p95_latency_ms", "End-to-end p95 (ms)", P95_LIMIT_MS),
        ("failure_pct", "Request failures (%)", FAILURE_LIMIT_PCT),
    )
    upper_limits = {}
    for metric, _, limit in plotted_metrics:
        upper = max(
            (value for trials in groups.values() for trial in trials
             if (value := trial.metrics[metric]) is not None),
            default=0,
        )
        upper_limits[metric] = max(1, limit or 0, upper) * 1.08
    for index, (workers, workload) in enumerate(
        (workers, workload) for workers in WORKERS for workload in WORKLOADS
    ):
        for column, (metric, title, limit) in enumerate(plotted_metrics):
            axis = axes[index, column]
            axis.grid(axis="y", color="#e2e8f0")
            axis.set_axisbelow(True)
            if index == 0:
                axis.set_title(title, fontsize=12)
            if column == 0:
                axis.set_ylabel(f"{workers} {'worker' if workers == 1 else 'workers'}\n{workload.capitalize()}")
            if limit is not None:
                axis.axhline(limit, color="#151515", linestyle="--", linewidth=1)
            for policy_index, policy in enumerate(POLICIES):
                for (group_policy, shape, count, rate), trials in groups.items():
                    if (group_policy, shape, count) != (policy, workload, workers):
                        continue
                    values = [value for trial in trials if (value := trial.metrics[metric]) is not None]
                    if not values:
                        continue
                    center = median(values)
                    passed = (policy, workload, workers, rate) in passing
                    axis.errorbar(
                        rate + (policy_index - 1) * 1.25, center, yerr=[[center - min(values)], [max(values) - center]],
                        fmt=MARKERS[policy], markersize=4, capsize=2, color=COLORS[policy],
                        markerfacecolor=COLORS[policy] if passed else "white",
                    )
            axis.set_ylim(0, upper_limits[metric])
            if index == len(axes) - 1:
                axis.set_xlabel("Mean offered rate (req/s)")
    handles = [
        axes[0, 0].plot([], [], marker=MARKERS[policy], color=COLORS[policy], label=policy.capitalize())[0]
        for policy in POLICIES
    ]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncols=3, frameon=False)
    figure.text(
        0.5, 0.045,
        f"Median and range of valid trials. Filled markers pass all criteria in every trial. "
        f"Dashed lines mark {P95_LIMIT_MS} ms and {FAILURE_LIMIT_PCT}%. Markers are offset for legibility.",
        ha="center", fontsize=11,
    )
    save(figure, root / "policy-comparison")

    figure, axes = plt.subplots(2, 2, figsize=(14, 7.8), sharex=True, sharey=True)
    figure.suptitle(f"Queue depth at {MATCHED_RATE} requests/s mean offered load", fontsize=22, y=0.98)
    figure.subplots_adjust(left=0.08, bottom=0.15, top=0.84, right=0.98, hspace=0.22, wspace=0.11)
    for row, workers in enumerate(WORKERS):
        for column, workload in enumerate(WORKLOADS):
            axis = axes[row, column]
            axis.set(xlim=(0, DURATION), ylim=(-2, QUEUE_CAPACITY + 3), xticks=range(0, DURATION + 1, 2))
            axis.grid(axis="y", color="#e2e8f0")
            axis.set_axisbelow(True)
            axis.set_title(f"{workload.capitalize()} · {workers} {'worker' if workers == 1 else 'workers'}")
            segments = backlog_segments(workload)
            if workload == "bursty":
                for begin, end in segments:
                    axis.axvspan(begin, end, color="#dbeafe", alpha=0.6)
                axis.axhline(2, color="#151515", linestyle="--", linewidth=1)
            else:
                for begin, _ in segments[1:]:
                    axis.axvline(begin, color="#cbd5e1", linestyle="--")
            for policy in POLICIES:
                for trial in groups.get((policy, workload, workers, MATCHED_RATE), []):
                    axis.plot(
                        [(sample.start + sample.end) / 2 for sample in trial.queue],
                        [sample.depth for sample in trial.queue],
                        color=COLORS[policy], linewidth=1.35, marker="o", markersize=2, alpha=0.55,
                    )
            if column == 0:
                axis.set_ylabel("Queued requests")
            if row == len(WORKERS) - 1:
                axis.set_xlabel("Seconds into measurement")
    handles = [
        axes[0, 0].plot([], [], color=COLORS[policy], label=policy.capitalize())[0]
        for policy in POLICIES
    ]
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncols=3, frameon=False)
    figure.text(
        0.5, 0.048,
        "One line per valid trial. Shaded intervals are quiet. Each must have a reading at or below two queued requests.",
        ha="center", fontsize=11,
    )
    save(figure, root / "matched-queue-depth")
