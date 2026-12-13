"""Parameter sweeps over the simulator.

    python -m fjotur_sim.experiments [name ...] [--out DIR]

Time is measured in mean service times of the fast device (rate 1, mean job
size 1), so an arrival rate of 0.9 means the fast device alone is 90% busy.
No device speed here is measured: ratios, loads, join costs and estimate
noise are swept, not predicted for any particular pair of machines.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from random import Random

from .analytic import two_server_threshold
from .engine import SimResult, Simulator
from .metrics import compare, summarize
from .model import Job, ServerSpec
from .policies import (
    ActivateAt,
    ActivateOnQueue,
    BindOnArrival,
    Hedge,
    HomeFirstHedge,
    SingleServer,
    Threshold,
    earliest_completion,
    idle_else_random,
    shortest_expected_delay,
    shortest_queue,
)
from .workload import (
    class_mean_estimates,
    exponential,
    lognormal,
    noisy_estimates,
    owner_sessions,
    piecewise_poisson,
    poisson_jobs,
)

N_JOBS = 12_000
WARMUP = 1_000
SEED = 2026


def two_devices(ratio: float, **slow_kwargs) -> list[ServerSpec]:
    return [
        ServerSpec("fast", {"default": 1.0}),
        ServerSpec("slow", {"default": ratio}, **slow_kwargs),
    ]


def versus(result: SimResult, baseline: SimResult, skip: int = WARMUP) -> dict:
    out = compare(result, baseline, skip)
    out["slow_share"] = sum(1 for r in result.records[skip:] if r.server != baseline.records[0].server) / len(
        result.records[skip:]
    )
    return {k: round(v, 4) for k, v in out.items()}


def guarantee() -> tuple[dict, list[dict]]:
    """Which policies keep 'not slower than the fast device alone', at the
    per-job, mean and tail level, when everything is known exactly."""
    config = {"n_jobs": N_JOBS, "warmup": WARMUP, "seed": SEED, "sizes": "exponential, mean 1"}
    rows = []
    for ratio in (0.1, 0.25, 0.5, 0.8):
        for load in (0.3, 0.6, 0.9):
            jobs = poisson_jobs(Random(SEED), N_JOBS, load, exponential(1.0))
            servers = two_devices(ratio)
            baseline = Simulator(servers, SingleServer("fast")).run(jobs)
            _, best = two_server_threshold(load, 1.0, ratio)
            if math.isinf(best):
                raise ValueError(f"no finite optimal threshold at ratio {ratio}, load {load}")
            policies = {
                "overflow (earliest completion)": BindOnArrival(earliest_completion),
                "threshold 1": Threshold(["fast", "slow"]),
                f"threshold optimal": Threshold(["fast", "slow"], {"slow": int(best)}),
                "SED": BindOnArrival(shortest_expected_delay),
                "JSQ": BindOnArrival(shortest_queue),
                "JIQ": BindOnArrival(idle_else_random(Random(SEED + 1))),
            }
            for name, policy in policies.items():
                row = {"ratio": ratio, "load": load, "policy": name}
                if name == "threshold optimal":
                    row["threshold"] = int(best)
                row.update(versus(Simulator(servers, policy).run(jobs), baseline))
                rows.append(row)
    return config, rows


def noise() -> tuple[dict, list[dict]]:
    """How the overflow policy degrades when job sizes are only estimated."""
    config = {"n_jobs": N_JOBS, "warmup": WARMUP, "seed": SEED, "sizes": "exponential, mean 1",
              "noise": "estimate = true size x lognormal(0, sigma); 'unknown' = class mean"}
    rows = []
    for ratio in (0.25, 0.5):
        for load in (0.6, 0.9):
            jobs = poisson_jobs(Random(SEED), N_JOBS, load, exponential(1.0))
            servers = two_devices(ratio)
            baseline = Simulator(servers, SingleServer("fast")).run(jobs)
            estimators: dict[str, Callable[[Job], float]] = {
                str(sigma): noisy_estimates(Random(SEED + 2), jobs, sigma) for sigma in (0.0, 0.25, 0.5, 1.0)
            }
            estimators["unknown"] = class_mean_estimates(jobs)
            for label, estimate in estimators.items():
                result = Simulator(servers, BindOnArrival(earliest_completion), estimate_work=estimate).run(jobs)
                rows.append({"ratio": ratio, "load": load, "sigma": label, **versus(result, baseline)})
    return config, rows


def batching() -> tuple[dict, list[dict]]:
    """Devices that run several jobs at once at reduced per-job speed. The
    baseline is the fast device at whichever concurrency serves it best."""
    alpha, cap = 0.3, 4
    factor = lambda n: 1.0 / (1 + alpha * (n - 1))
    config = {"n_jobs": N_JOBS, "warmup": WARMUP, "seed": SEED, "max_concurrency": cap,
              "speed_factor": f"1 / (1 + {alpha} (n - 1))", "sizes": "exponential, mean 1"}
    rows = []
    for ratio in (0.25, 0.5):
        servers = [
            ServerSpec("fast", {"default": 1.0}, max_concurrency=cap, speed_factor=factor),
            ServerSpec("slow", {"default": ratio}, max_concurrency=cap, speed_factor=factor),
        ]
        for load in (0.6, 1.2, 1.8):
            jobs = poisson_jobs(Random(SEED), N_JOBS, load, exponential(1.0))
            singles = {c: Simulator(servers, SingleServer("fast", c)).run(jobs) for c in range(1, cap + 1)}
            best_c = min(singles, key=lambda c: summarize(singles[c], WARMUP)["mean"])
            baseline = singles[best_c]
            policies = {
                f"overflow, fast {best_c} / slow 1": {"fast": best_c, "slow": 1},
                f"overflow, fast {best_c} / slow {cap}": {"fast": best_c, "slow": cap},
            }
            for name, concurrency in policies.items():
                result = Simulator(servers, BindOnArrival(earliest_completion, concurrency)).run(jobs)
                rows.append({"ratio": ratio, "load": load, "baseline_concurrency": best_c, "policy": name,
                             **versus(result, baseline)})
            threshold = Threshold(["fast", "slow"], concurrency={"fast": best_c, "slow": cap})
            rows.append({"ratio": ratio, "load": load, "baseline_concurrency": best_c,
                         "policy": f"threshold 1, fast {best_c} / slow {cap}",
                         **versus(Simulator(servers, threshold).run(jobs), baseline)})
    return config, rows


def equivalence() -> tuple[dict, list[dict]]:
    """Is overflow-by-predicted-completion the same thing as a queue-length
    threshold? Mean sojourn of each, next to the exact optimum over threshold
    policies (which do not know job sizes)."""
    config = {"n_jobs": 40_000, "warmup": 4_000, "seed": SEED, "sizes": "exponential, mean 1"}
    rows = []
    for ratio in (0.1, 0.25, 0.5):
        for load in (0.5, 0.8):
            jobs = poisson_jobs(Random(SEED), config["n_jobs"], load, exponential(1.0))
            servers = two_devices(ratio)
            exact, best = two_server_threshold(load, 1.0, ratio)

            def mean(policy, estimate=None) -> tuple[float, float]:
                result = Simulator(servers, policy, estimate_work=estimate).run(jobs)
                records = result.records[config["warmup"]:]
                slow = sum(1 for r in records if r.server == "slow") / len(records)
                return round(summarize(result, config["warmup"])["mean"], 4), round(slow, 4)

            rows.append({
                "ratio": ratio, "load": load,
                "fast_alone_exact": round(1 / (1 - load), 4),
                "optimal_threshold": int(best), "optimal_threshold_exact": round(exact, 4),
                "optimal_threshold_sim": mean(Threshold(["fast", "slow"], {"slow": int(best)}))[0],
                "overflow_sizes_unknown": mean(BindOnArrival(earliest_completion), class_mean_estimates(jobs)),
                "overflow_sizes_known": mean(BindOnArrival(earliest_completion)),
            })
    return config, rows


def join() -> tuple[dict, list[dict]]:
    """When to let a helper join, given a one-time join cost.

    Working definition of regret (to be confirmed): the policy's mean sojourn
    time minus that of the best member of a comparator class on the same jobs.
    The comparator class is 'never join' plus 'join at time t' for t on a grid.
    """
    quiet, burst_load, ratio = 0.3, 1.5, 0.5
    grid = [0, 100, 180, 200, 210, 220, 240, 260, 300, 350, 400, 500]
    seeds = [SEED + i for i in range(5)]
    config = {"seeds": seeds, "helper_ratio": ratio, "comparator_join_times": grid,
              "workload": f"load {quiet} for 200, then {burst_load} for the burst, then {quiet} for 300",
              "dispatch": "overflow (earliest completion), exact sizes"}
    rows = []
    for burst in (20, 100, 400):
        for cost in (5, 50, 500):
            for drag in (1.0, 0.5, 0.0):
                servers = [
                    ServerSpec("fast", {"default": 1.0}),
                    ServerSpec("slow", {"default": ratio}, join_cost=cost, join_drag=drag, initially_active=False),
                ]
                totals: dict[str, float] = {}
                regrets: dict[str, float] = {}
                best_labels = []
                for seed in seeds:
                    jobs = piecewise_poisson(
                        Random(seed), [(200, quiet), (burst, burst_load), (300, quiet)], exponential(1.0)
                    )

                    def mean(wrap) -> float:
                        policy = wrap(BindOnArrival(earliest_completion))
                        return summarize(Simulator(servers, policy).run(jobs))["mean"]

                    comparators = {"never": mean(lambda inner: inner)}
                    comparators.update({f"at {t}": mean(lambda inner, t=t: ActivateAt(inner, {"slow": t})) for t in grid})
                    # On a tie (the helper was never used) prefer the join time, so
                    # 'never' is reported as best only when joining strictly hurts.
                    best = min(reversed(comparators), key=lambda k: round(comparators[k], 9))
                    best_labels.append(best)
                    online = {
                        "never": comparators["never"],
                        "at start": comparators["at 0"],
                        "queue >= 5": mean(lambda inner: ActivateOnQueue(inner, "slow", 5)),
                        "queue >= 20": mean(lambda inner: ActivateOnQueue(inner, "slow", 20)),
                    }
                    for name, value in online.items():
                        totals[name] = totals.get(name, 0.0) + value / len(seeds)
                        regrets[name] = regrets.get(name, 0.0) + (value - comparators[best]) / len(seeds)
                rows.append({
                    "burst": burst, "join_cost": cost, "join_drag": drag,
                    "hindsight_best": max(set(best_labels), key=best_labels.count),
                    "never_is_best_in": f"{best_labels.count('never')}/{len(seeds)}",
                    **{f"regret[{k}]": round(v, 3) for k, v in regrets.items()},
                    "mean[never]": round(totals["never"], 3),
                })
    return config, rows


def classes() -> tuple[dict, list[dict]]:
    """Two job classes: 'small' fits both devices and is faster on the GPU;
    'large' does not fit the GPU at all. Rates are illustrative, not measured.

    Each class is compared with its own baseline: the fastest device that can
    run it, serving that class alone.
    """
    rates = {"gpu": {"small": 1.0}, "mac": {"small": 0.4, "large": 0.4}}
    config = {"n_jobs": N_JOBS, "warmup": WARMUP, "seed": SEED, "rates": rates,
              "sizes": "exponential, mean 1 for both classes",
              "baseline": "per class: fastest feasible device serving only that class"}
    servers = [ServerSpec(name, r) for name, r in rates.items()]
    rows = []
    for small_load, large_load in ((0.6, 0.1), (0.9, 0.1), (0.9, 0.25), (1.2, 0.1)):
        total = small_load + large_load
        jobs = poisson_jobs(Random(SEED), N_JOBS, total, exponential(1.0),
                            classes={"small": small_load, "large": large_load})
        baseline_finish: dict[int, float] = {}
        for job_class, device in (("small", "gpu"), ("large", "mac")):
            subset = [j for j in jobs if j.job_class == job_class]
            for record in Simulator(servers, SingleServer(device)).run(subset).records:
                baseline_finish[record.job.id] = record.finish
        policies = {
            "overflow (earliest completion)": BindOnArrival(earliest_completion),
            "threshold 1, gpu first": Threshold(["gpu", "mac"]),
            "no sharing (small on gpu, large on mac)": None,
        }
        for name, policy in policies.items():
            if policy is None:
                finish = dict(baseline_finish)
            else:
                finish = {r.job.id: r.finish for r in Simulator(servers, policy).run(jobs).records}
            for job_class in ("small", "large"):
                kept = [j for j in jobs[WARMUP:] if j.job_class == job_class]
                ours = [finish[j.id] - j.arrival for j in kept]
                theirs = [baseline_finish[j.id] - j.arrival for j in kept]
                late = [finish[j.id] - baseline_finish[j.id] for j in kept]
                rows.append({
                    "small_rate": small_load, "large_rate": large_load, "policy": name, "class": job_class,
                    "late_share": round(sum(1 for d in late if d > 1e-9) / len(late), 4),
                    "max_lateness": round(max(max(late), 0.0), 3),
                    "mean_ratio": round(sum(ours) / sum(theirs), 4) if sum(theirs) < math.inf else None,
                })
    return config, rows


def hedging() -> tuple[dict, list[dict]]:
    """Per-job guarantee when job sizes are unknown: run copies on the slow
    device while jobs keep their place in the fast device's line.

    wasted: work done by cancelled copies, as a share of all the work the
    jobs needed (the duplicate compute paid for the guarantee).
    """
    config = {"n_jobs": N_JOBS, "warmup": WARMUP, "seed": SEED,
              "estimates": "class mean only (sizes unknown to every policy)"}
    samplers = {"exponential": exponential(1.0), "lognormal sigma 1.5": lognormal(1.0, 1.5)}
    rows = []
    for sizes, ratio, load in [
        *(("exponential", r, l) for r in (0.1, 0.25, 0.5) for l in (0.3, 0.6, 0.9)),
        *(("lognormal sigma 1.5", 0.25, l) for l in (0.3, 0.6, 0.9)),
    ]:
        jobs = poisson_jobs(Random(SEED), N_JOBS, load, samplers[sizes])
        total_work = sum(j.work for j in jobs)
        servers = two_devices(ratio)
        estimate = class_mean_estimates(jobs)
        baseline = Simulator(servers, SingleServer("fast")).run(jobs)
        _, best = two_server_threshold(load, 1.0, ratio)
        policies = {
            "hedge, copy newest": Hedge("fast", ["slow"], pick="last"),
            "hedge, copy next in line": Hedge("fast", ["slow"], pick="first"),
            "hedge, copy newest, cancel copy at turn": Hedge("fast", ["slow"], pick="last", keep_copy=False),
            "hedge, copy newest when 3 wait": Hedge("fast", ["slow"], pick="last", min_waiting=3),
            "overflow (no copies)": BindOnArrival(earliest_completion),
            "threshold, mean-optimal for exponential (no copies)": Threshold(["fast", "slow"], {"slow": int(best)}),
        }
        for name, policy in policies.items():
            result = Simulator(servers, policy, estimate_work=estimate).run(jobs)
            rows.append({"sizes": sizes, "ratio": ratio, "load": load, "policy": name,
                         **versus(result, baseline), "wasted": round(result.wasted_work / total_work, 4),
                         **device_time(result, baseline)})
    return config, rows


def hedging_batched() -> tuple[dict, list[dict]]:
    """Hedging held to the stronger baseline: the fast device running several
    jobs at once at its best concurrency. Sizes are unknown to every policy."""
    alpha, cap = 0.3, 4
    factor = lambda n: 1.0 / (1 + alpha * (n - 1))
    config = {"n_jobs": N_JOBS, "warmup": WARMUP, "seed": SEED, "max_concurrency": cap,
              "speed_factor": f"1 / (1 + {alpha} (n - 1))",
              "estimates": "class mean only (sizes unknown to every policy)"}
    samplers = {"exponential": exponential(1.0), "lognormal sigma 1.5": lognormal(1.0, 1.5)}
    rows = []
    for sizes, ratio, load in [
        *(("exponential", r, l) for r in (0.25, 0.5) for l in (0.6, 1.2, 1.8)),
        *(("lognormal sigma 1.5", 0.25, l) for l in (0.6, 1.2, 1.8)),
    ]:
        servers = [
            ServerSpec("fast", {"default": 1.0}, max_concurrency=cap, speed_factor=factor),
            ServerSpec("slow", {"default": ratio}, max_concurrency=cap, speed_factor=factor),
        ]
        jobs = poisson_jobs(Random(SEED), N_JOBS, load, samplers[sizes])
        total_work = sum(j.work for j in jobs)
        estimate = class_mean_estimates(jobs)
        singles = {c: Simulator(servers, SingleServer("fast", c)).run(jobs) for c in range(1, cap + 1)}
        best_c = min(singles, key=lambda c: summarize(singles[c], WARMUP)["mean"])
        baseline = singles[best_c]
        both = {"fast": best_c, "slow": cap}
        policies = {
            "hedge, slow 1 slot, cancel copy at turn": Hedge("fast", ["slow"], keep_copy=False,
                                                              concurrency={"fast": best_c, "slow": 1}),
            f"hedge, slow {cap} slots, cancel copy at turn": Hedge("fast", ["slow"], keep_copy=False, concurrency=both),
            f"hedge, slow {cap} slots, keep copy": Hedge("fast", ["slow"], concurrency=both),
            "overflow (no copies)": BindOnArrival(earliest_completion, both),
            "threshold 1 (no copies)": Threshold(["fast", "slow"], concurrency=both),
        }
        for name, policy in policies.items():
            result = Simulator(servers, policy, estimate_work=estimate).run(jobs)
            rows.append({"sizes": sizes, "ratio": ratio, "load": load, "baseline_concurrency": best_c,
                         "policy": name, **versus(result, baseline),
                         "wasted": round(result.wasted_work / total_work, 4),
                         **device_time(result, baseline)})
    return config, rows


def hedging_patience() -> tuple[dict, list[dict]]:
    """How far a slower helper should be held back from copying a waiting job.

    A copy is of use only if it is whole before the job's turn comes on the fast device (the helper's copy is
    cancelled at that turn, as the pool does it). A slow helper that copies every waiting job is busy much of
    the time for little: here it is held back two ways, and each is set against copying at once.

    patience p: it copies a job only if (jobs ahead of it) + 1 is at least (how many times slower it is) / p.
    after a: it copies a job only once the job has waited a times what a job takes on the helper.

    mean_ratio: mean time in the system against the fast device alone (below 1 is faster; no job is ever later).
    wasted: work done by copies that were thrown away, as a share of all the work the jobs needed.
    helper_busy: the share of the time the helper spent computing, used or not.
    """
    config = {"n_jobs": N_JOBS, "warmup": WARMUP, "seed": SEED, "copy cancelled at the job's turn": True,
              "estimates": "class mean only (sizes unknown to every policy)"}
    samplers = {"exponential": exponential(1.0), "lognormal sigma 1.5": lognormal(1.0, 1.5)}
    ways = {"at once": {}, "patience 2": {"patience": 2.0}, "patience 1": {"patience": 1.0}, "patience 0.5": {"patience": 0.5},
            "after 0.25": {"after": 0.25}, "after 0.5": {"after": 0.5}, "after 1": {"after": 1.0}}
    rows = []
    for sizes in samplers:
        for slower in (1, 2, 3, 4, 8):
            for load in (0.3, 0.6, 0.9):
                jobs = poisson_jobs(Random(SEED), N_JOBS, load, samplers[sizes])
                total_work = sum(j.work for j in jobs)
                servers = two_devices(1 / slower)
                estimate = class_mean_estimates(jobs)
                baseline = Simulator(servers, SingleServer("fast")).run(jobs)
                for name, more in ways.items():
                    result = Simulator(servers, Hedge("fast", ["slow"], keep_copy=False, **more), estimate_work=estimate).run(jobs)
                    against = versus(result, baseline)
                    rows.append({"sizes": sizes, "slower": slower, "load": load, "copies": name, "mean_ratio": against["mean_ratio"],
                                 "late_share": against["late_share"], "wasted": round(result.wasted_work / total_work, 4),
                                 "helper_busy": device_time(result, baseline)["helper_busy"]})
    return config, rows


def hedging_give() -> tuple[dict, list[dict]]:
    """Batch jobs given to a slower helper outright, beside interactive jobs that are only ever copied.

    Half the jobs are interactive (each promised to end no later than on the fast device alone) and half are batch
    (held to their average). A helper s times slower is given a batch job only if the jobs ahead of it, plus two,
    come to at least s times the margin. Each kind is set against the fast device serving everything alone.

    late: the share of that kind's jobs that ended later than on the fast device alone.
    mean_ratio: that kind's mean time in the system against the fast device alone (below 1 is faster).
    """
    config = {"n_jobs": N_JOBS, "warmup": WARMUP, "seed": SEED, "kinds": "half interactive, half batch, the same sizes",
              "copies": "patience 2, cancelled at the job's turn", "estimates": "class mean only (sizes unknown to every policy)"}
    samplers = {"exponential": exponential(1.0), "lognormal sigma 1.5": lognormal(1.0, 1.5)}
    ways = {"copies only": {}, "give, margin 1": {"give": ["batch"], "give_margin": 1.0},
            "give, margin 1.5": {"give": ["batch"], "give_margin": 1.5}, "give, margin 2": {"give": ["batch"], "give_margin": 2.0}}
    rows = []
    for sizes in samplers:
        for slower in (1, 2, 4, 8):
            for load in (0.3, 0.6, 0.9, 1.05):
                servers = [ServerSpec("fast", {"interactive": 1.0, "batch": 1.0}), ServerSpec("slow", {"interactive": 1 / slower, "batch": 1 / slower})]
                jobs = poisson_jobs(Random(SEED), N_JOBS, load, samplers[sizes], classes={"interactive": 0.5, "batch": 0.5})
                estimate = class_mean_estimates(jobs)
                alone = {r.job.id: r.finish for r in Simulator(servers, SingleServer("fast")).run(jobs).records}
                for name, more in ways.items():
                    result = Simulator(servers, Hedge("fast", ["slow"], keep_copy=False, patience=2.0, **more), estimate_work=estimate).run(jobs)
                    finish = {r.job.id: r.finish for r in result.records}
                    row = {"sizes": sizes, "slower": slower, "load": load, "batch jobs": name}
                    for kind in ("interactive", "batch"):
                        kept = [j for j in jobs[WARMUP:] if j.job_class == kind]
                        row[f"{kind} late"] = round(sum(finish[j.id] - alone[j.id] > 1e-9 for j in kept) / len(kept), 4)
                        row[f"{kind} mean_ratio"] = round(sum(finish[j.id] - j.arrival for j in kept) / sum(alone[j.id] - j.arrival for j in kept), 4)
                    rows.append(row)
    return config, rows



def measured_sharing(points: dict[int, float]) -> Callable[[int], float]:
    """Each job's speed as a share of its speed alone, from measured (jobs at once -> share) points, straight
    between them and flat past the last."""
    at = sorted(points)

    def factor(n: int) -> float:
        if n <= at[0]:
            return points[at[0]]
        for a, b in zip(at, at[1:]):
            if n <= b:
                return points[a] + (points[b] - points[a]) * (n - a) / (b - a)
        return points[at[-1]]
    return factor


# Measured 2026-12-02 with the integer engine, 1.5B, jobs sharing passes (docs/cores.md): the mini's processor wrote
# 116, 327 and 522 tokens a second at 1, 4 and 16 jobs; the PC's processor 23.5, 82 and 192.
MINI_SHARING = {1: 1.0, 4: 327 / 4 / 116, 16: 522 / 16 / 116}
PC_SHARING = {1: 1.0, 4: 82 / 4 / 23.5, 16: 192 / 16 / 23.5}


def hedging_give_seats() -> tuple[dict, list[dict]]:
    """Batch jobs given to a helper that takes several at once, as it does when it has its own concurrency curve.

    The primary shares passes over 4 jobs (what the pool reads off the mini's curve). The helper is s times slower
    with one job alone and takes 1 or k jobs at once on the PC's curve. Half the jobs are interactive, half batch;
    each kind is set against the primary serving everything alone at its 4 seats. The load is a share of what the
    primary writes in all with its 4 seats taken.

    give by: how much slower the helper is, as the rule for giving reckons it: "alone" sets one job alone on each
    against the other; "at seats" each job with every seat taken on each.
    """
    seats_main = 4
    fast_factor, slow_factor = measured_sharing(MINI_SHARING), measured_sharing(PC_SHARING)
    config = {"n_jobs": N_JOBS, "warmup": WARMUP, "seed": SEED, "kinds": "half interactive, half batch, the same sizes",
              "primary": f"{seats_main} seats, sharing as the mini's 1.5B", "helper": "sharing as the PC processor's 1.5B",
              "copies": "patience 2, cancelled at the job's turn", "give_margin": 1.5,
              "estimates": "class mean only (sizes unknown to every policy)"}
    capacity = seats_main * fast_factor(seats_main)
    rows = []
    for slower in (1, 2, 4):
        for load in (0.3, 0.6, 0.9, 1.05):
            servers = [ServerSpec("fast", {"interactive": 1.0, "batch": 1.0}, max_concurrency=16, speed_factor=fast_factor),
                       ServerSpec("slow", {"interactive": 1 / slower, "batch": 1 / slower}, max_concurrency=16, speed_factor=slow_factor)]
            jobs = poisson_jobs(Random(SEED), N_JOBS, load * capacity, exponential(1.0), classes={"interactive": 0.5, "batch": 0.5})
            estimate = class_mean_estimates(jobs)
            alone = {r.job.id: r.finish for r in Simulator(servers, SingleServer("fast", seats_main)).run(jobs).records}
            ways = {"helper 1 seat": (1, False)}
            for k in (4, 8):
                ways[f"helper {k} seats, give by alone"] = (k, False)
                ways[f"helper {k} seats, give by at seats"] = (k, True)
            for name, (k, at_seats) in ways.items():
                policy = Hedge("fast", ["slow"], keep_copy=False, patience=2.0, give=["batch"], give_margin=1.5,
                               give_at_seats=at_seats, concurrency={"fast": seats_main, "slow": k})
                result = Simulator(servers, policy, estimate_work=estimate).run(jobs)
                finish = {r.job.id: r.finish for r in result.records}
                row = {"slower": slower, "load": load, "way": name}
                for kind in ("interactive", "batch"):
                    kept = [j for j in jobs[WARMUP:] if j.job_class == kind]
                    row[f"{kind} late"] = round(sum(finish[j.id] - alone[j.id] > 1e-9 for j in kept) / len(kept), 4)
                    row[f"{kind} mean_ratio"] = round(sum(finish[j.id] - j.arrival for j in kept) / sum(alone[j.id] - j.arrival for j in kept), 4)
                rows.append(row)
    return config, rows


def device_time(result: SimResult, baseline: SimResult, helper: str = "slow") -> dict:
    """Machine-time cost of a run, next to the work-based ``wasted`` share.

    helper_busy: share of the run during which the helper had something running.
    helper_discarded: share of the helper's work that was thrown away.
    device_time_ratio: device-seconds with something running, summed over all
        devices, relative to the single-device baseline (1.0 = no extra
        machine time).
    """
    usage = result.devices[helper]
    return {
        "helper_busy": round(usage.busy_time / result.end_time, 4),
        "helper_discarded": round(usage.discarded_share, 4),
        "device_time_ratio": round(result.busy_time / baseline.busy_time, 4),
    }


def owned() -> tuple[dict, list[dict]]:
    """The scheduler owns every device: all work goes through it.

    Two classes as in ``classes``: 'small' fits both devices and is faster on
    the GPU; 'large' runs only on the Mac (a model that does not fit the GPU,
    or a resident service). Each class is held to its own baseline, its home
    device serving it alone. Sizes are unknown to every policy. Rates are
    illustrative, not measured.
    """
    rates = {"gpu": {"small": 1.0}, "mac": {"small": 0.4, "large": 0.4}}
    home = {"small": "gpu", "large": "mac"}
    config = {"n_jobs": N_JOBS, "warmup": WARMUP, "seed": SEED, "rates": rates, "home": home,
              "sizes": "exponential, mean 1 for both classes; unknown to the policies",
              "baseline": "per class: its home device serving only that class"}
    servers = [ServerSpec(name, r) for name, r in rates.items()]
    rows = []
    for small_load, large_load in ((0.6, 0.1), (0.9, 0.1), (0.9, 0.25), (0.9, 0.35)):
        jobs = poisson_jobs(Random(SEED), N_JOBS, small_load + large_load, exponential(1.0),
                            classes={"small": small_load, "large": large_load})
        estimate = class_mean_estimates(jobs)
        alone: dict[int, float] = {}
        for job_class, device in home.items():
            subset = [j for j in jobs if j.job_class == job_class]
            for record in Simulator(servers, SingleServer(device)).run(subset).records:
                alone[record.job.id] = record.finish
        policies = {
            "home-first hedge (copies give way)": HomeFirstHedge(home),
            "overflow (no copies)": BindOnArrival(earliest_completion),
            "threshold 1, gpu first (no copies)": Threshold(["gpu", "mac"]),
        }
        for name, policy in policies.items():
            result = Simulator(servers, policy, estimate_work=estimate).run(jobs)
            finish = {r.job.id: r.finish for r in result.records}
            mac = result.devices["mac"]
            for job_class in ("small", "large"):
                kept = [j for j in jobs[WARMUP:] if j.job_class == job_class]
                late = [finish[j.id] - alone[j.id] for j in kept]
                rows.append({
                    "small_rate": small_load, "large_rate": large_load, "policy": name, "class": job_class,
                    "late_share": round(sum(1 for d in late if d > 1e-9) / len(late), 4),
                    "max_lateness": round(max(max(late), 0.0), 3),
                    "mean_ratio": round(sum(finish[j.id] - j.arrival for j in kept)
                                        / sum(alone[j.id] - j.arrival for j in kept), 4),
                    "mac_busy": round(mac.busy_time / result.end_time, 4),
                    "mac_discarded": round(mac.discarded_share, 4),
                })
    return config, rows


def borrowed() -> tuple[dict, list[dict]]:
    """The scheduler only borrows the helper: its owner uses it for work the
    scheduler does not see, leaving 30% of it to scheduled jobs while present.

    intrusion: share of the owner's time during which scheduled jobs were
    running on the device alongside the owner. The fast device has no owner
    load, so the baseline is unchanged. One job at a time per device.
    """
    present, share = 30.0, 0.3
    config = {"n_jobs": N_JOBS, "warmup": WARMUP, "seed": SEED, "sizes": "exponential, mean 1, unknown",
              "owner": f"sessions of mean length {present}; scheduled jobs get {share} of the device meanwhile"}
    rows = []
    for ratio in (0.25, 0.5):
        for load in (0.6, 0.9):
            jobs = poisson_jobs(Random(SEED), N_JOBS, load, exponential(1.0))
            # The fast device has no owner, so the baseline does not depend on the
            # owner's schedule; ending the schedule where the baseline ends keeps
            # every share below measured over the same stretch of time.
            baseline = Simulator(two_devices(ratio), SingleServer("fast")).run(jobs)
            horizon = baseline.end_time
            for duty in (0.0, 0.3, 0.6):
                schedule = [
                    event
                    for event in (
                        owner_sessions(Random(SEED + 3), horizon, present, present * (1 - duty) / duty, share)
                        if duty else ()
                    )
                    if event[0] < horizon
                ]
                servers = two_devices(ratio, owner_load=schedule)
                policies = {
                    "hedge, ignores the owner": Hedge("fast", ["slow"], keep_copy=False),
                    "hedge, leaves when the owner arrives": Hedge("fast", ["slow"], keep_copy=False,
                                                                  respect_owner=True),
                    "overflow (no copies)": BindOnArrival(earliest_completion),
                    "threshold 1 (no copies)": Threshold(["fast", "slow"]),
                }
                for name, policy in policies.items():
                    if not duty and "leaves" in name:
                        continue
                    result = Simulator(servers, policy, estimate_work=class_mean_estimates(jobs)).run(jobs)
                    usage = result.devices["slow"]
                    rows.append({
                        "ratio": ratio, "load": load, "owner_duty": duty, "policy": name,
                        **{k: v for k, v in versus(result, baseline).items()
                           if k in ("late_share", "max_lateness", "mean_ratio", "p99_ratio")},
                        "intrusion": round(usage.intrusion_time / usage.owner_time, 4) if usage.owner_time else 0.0,
                        "owner_share": round(usage.owner_time / horizon, 4),
                        "helper_busy": round(usage.busy_time / horizon, 4),
                        "helper_discarded": round(usage.discarded_share, 4),
                    })
    return config, rows


EXPERIMENTS: dict[str, Callable[[], tuple[dict, list[dict]]]] = {
    "guarantee": guarantee,
    "noise": noise,
    "batching": batching,
    "equivalence": equivalence,
    "join": join,
    "classes": classes,
    "hedging": hedging,
    "hedging_batched": hedging_batched,
    "hedging_patience": hedging_patience,
    "hedging_give": hedging_give,
    "hedging_give_seats": hedging_give_seats,
    "owned": owned,
    "borrowed": borrowed,
}


def markdown(rows: Sequence[dict]) -> str:
    columns = list(dict.fromkeys(k for row in rows for k in row))
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(" --- " for _ in columns) + "|"]
    lines += ["| " + " | ".join(str(row.get(c, "")) for c in columns) + " |" for row in rows]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", choices=[*EXPERIMENTS, []], help="default: all")
    parser.add_argument("--out", type=Path, default=Path("results/sim"))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.names or EXPERIMENTS:
        config, rows = EXPERIMENTS[name]()
        (args.out / f"{name}.json").write_text(
            json.dumps({"experiment": name, "config": config, "rows": rows}, indent=1, ensure_ascii=False) + "\n"
        )
        print(f"\n## {name}\n\n{markdown(rows)}")


if __name__ == "__main__":
    main()
