"""Summaries of a run and comparisons between two runs of the same jobs."""

from __future__ import annotations

import math
from collections.abc import Sequence

from .engine import SimResult

_T_95 = {10: 2.262, 20: 2.093, 30: 2.045}  # two-sided 95%, batches - 1 degrees of freedom


def percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(int(q * len(ordered)), len(ordered) - 1)]


def summarize(result: SimResult, skip: int = 0) -> dict[str, float]:
    """Sojourn-time statistics, ignoring the first ``skip`` jobs (warm-up)."""
    values = [r.sojourn for r in result.records[skip:]]
    return {
        "mean": sum(values) / len(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": max(values),
    }


def batch_means(values: Sequence[float], batches: int = 20) -> tuple[float, float]:
    """Mean and standard error from non-overlapping batch means, which copes
    with the correlation between consecutive jobs' sojourn times."""
    size = len(values) // batches
    means = [sum(values[i * size : (i + 1) * size]) / size for i in range(batches)]
    mean = sum(means) / batches
    var = sum((m - mean) ** 2 for m in means) / (batches - 1)
    return mean, math.sqrt(var / batches)


def ci95(values: Sequence[float], batches: int = 20) -> tuple[float, float]:
    mean, se = batch_means(values, batches)
    return mean, _T_95[batches] * se


def compare(result: SimResult, baseline: SimResult, skip: int = 0, eps: float = 1e-9) -> dict[str, float]:
    """The three levels of 'not slower than the baseline', on the same jobs.

    per job: share of jobs that finish later than under the baseline and the
        worst such delay;
    mean and tail: ratios of mean, p95 and p99 sojourn time (below 1 = faster).
    """
    ours, theirs = result.records[skip:], baseline.records[skip:]
    if [r.job.id for r in ours] != [r.job.id for r in theirs]:
        raise ValueError("runs cover different jobs")
    lateness = [a.finish - b.finish for a, b in zip(ours, theirs)]
    a, b = summarize(result, skip), summarize(baseline, skip)
    return {
        "late_share": sum(1 for d in lateness if d > eps) / len(lateness),
        "max_lateness": max(max(lateness), 0.0),
        "mean_ratio": a["mean"] / b["mean"],
        "p95_ratio": a["p95"] / b["p95"],
        "p99_ratio": a["p99"] / b["p99"],
    }
