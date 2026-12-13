"""Workload generators. All randomness comes from the ``random.Random`` passed in."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from random import Random

from .model import Job

WorkSampler = Callable[[Random], float]


def exponential(mean: float) -> WorkSampler:
    return lambda rng: rng.expovariate(1.0 / mean)


def deterministic(value: float) -> WorkSampler:
    return lambda rng: value


def lognormal(mean: float, sigma: float) -> WorkSampler:
    mu = math.log(mean) - sigma * sigma / 2
    return lambda rng: rng.lognormvariate(mu, sigma)


def piecewise_poisson(
    rng: Random,
    segments: Sequence[tuple[float, float]],
    work: WorkSampler | Mapping[str, WorkSampler],
    classes: Mapping[str, float] | None = None,
) -> list[Job]:
    """Poisson arrivals whose rate changes over time.

    segments: (duration, arrival rate) pairs, played in order.
    work: one sampler for every class, or one per class.
    classes: class name -> mixing weight.
    """
    classes = classes or {"default": 1.0}
    names = list(classes)
    weights = [classes[n] for n in names]
    jobs: list[Job] = []
    start = 0.0
    for duration, rate in segments:
        t = start
        while rate > 0:
            t += rng.expovariate(rate)
            if t >= start + duration:
                break
            job_class = rng.choices(names, weights)[0]
            sampler = work[job_class] if isinstance(work, Mapping) else work
            jobs.append(Job(len(jobs), t, job_class, sampler(rng)))
        start += duration
    return jobs


def poisson_jobs(
    rng: Random,
    n: int,
    rate: float,
    work: WorkSampler | Mapping[str, WorkSampler],
    classes: Mapping[str, float] | None = None,
) -> list[Job]:
    """Exactly n jobs arriving as a Poisson process of the given rate."""
    classes = classes or {"default": 1.0}
    names = list(classes)
    weights = [classes[c] for c in names]
    jobs: list[Job] = []
    t = 0.0
    for i in range(n):
        t += rng.expovariate(rate)
        job_class = rng.choices(names, weights)[0]
        sampler = work[job_class] if isinstance(work, Mapping) else work
        jobs.append(Job(i, t, job_class, sampler(rng)))
    return jobs


def noisy_estimates(rng: Random, jobs: Sequence[Job], sigma: float) -> Callable[[Job], float]:
    """Size estimates off by a lognormal factor with median 1."""
    table = {j.id: j.work * rng.lognormvariate(0.0, sigma) if sigma > 0 else j.work for j in jobs}
    return lambda job: table[job.id]


def class_mean_estimates(jobs: Sequence[Job]) -> Callable[[Job], float]:
    """The scheduler knows only the average size of each class, not each job's."""
    totals: dict[str, list[float]] = {}
    for j in jobs:
        totals.setdefault(j.job_class, []).append(j.work)
    means = {c: sum(v) / len(v) for c, v in totals.items()}
    return lambda job: means[job.job_class]


def owner_sessions(
    rng: Random, horizon: float, mean_present: float, mean_away: float, share: float
) -> list[tuple[float, float]]:
    """An owner who comes and goes: exponential stretches away from the device
    and at it, leaving scheduled jobs ``share`` of the device while present.
    Returns the ``owner_load`` schedule for a ``ServerSpec``."""
    schedule = []
    t = rng.expovariate(1.0 / mean_away)
    while t < horizon:
        schedule.append((t, share))
        t += rng.expovariate(1.0 / mean_present)
        schedule.append((t, 1.0))
        t += rng.expovariate(1.0 / mean_away)
    return schedule
