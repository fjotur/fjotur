"""The simulator must reproduce results that are known exactly."""

import math
from random import Random

import pytest

from fjotur_sim.analytic import mm1_sojourn, mmc_sojourn, two_server_threshold
from fjotur_sim.engine import Simulator
from fjotur_sim.metrics import batch_means, compare
from fjotur_sim.model import ServerSpec
from fjotur_sim.policies import BindOnArrival, Hedge, HomeFirstHedge, SingleServer, Threshold, earliest_completion
from fjotur_sim.workload import (
    class_mean_estimates,
    deterministic,
    exponential,
    lognormal,
    owner_sessions,
    poisson_jobs,
)

N_JOBS = 60_000
WARMUP = 5_000


def sojourn_estimate(servers, policy, lam, seed):
    jobs = poisson_jobs(Random(seed), N_JOBS, lam, exponential(1.0))
    result = Simulator(servers, policy).run(jobs)
    return batch_means([r.sojourn for r in result.records[WARMUP:]])


def assert_matches(estimate, exact):
    mean, se = estimate
    assert abs(mean - exact) < 3 * se, f"simulated {mean:.4f} ± {se:.4f}, exact {exact:.4f}"
    assert se < 0.05 * exact  # the check must be tight enough to mean something


def test_mm1():
    servers = [ServerSpec("s", {"default": 1.0})]
    assert_matches(sojourn_estimate(servers, SingleServer("s"), 0.7, seed=11), mm1_sojourn(0.7, 1.0))


def test_mmc():
    servers = [ServerSpec(f"s{i}", {"default": 1.0}) for i in range(3)]
    policy = Threshold(["s0", "s1", "s2"])
    assert_matches(sojourn_estimate(servers, policy, 2.1, seed=12), mmc_sojourn(2.1, 1.0, 3))


def test_two_identical_servers_agree_with_erlang_c():
    exact, _ = two_server_threshold(1.2, 1.0, 1.0, threshold=1)
    assert exact == pytest.approx(mmc_sojourn(1.2, 1.0, 2), rel=1e-6)


@pytest.mark.parametrize("threshold", [1, 3, 6])
def test_threshold_policy_matches_markov_chain(threshold):
    lam, mu_slow = 0.8, 0.25
    servers = [ServerSpec("fast", {"default": 1.0}), ServerSpec("slow", {"default": mu_slow})]
    policy = Threshold(["fast", "slow"], {"slow": threshold})
    exact, _ = two_server_threshold(lam, 1.0, mu_slow, threshold=threshold)
    assert_matches(sojourn_estimate(servers, policy, lam, seed=20 + threshold), exact)


def test_optimal_threshold_from_value_iteration_wins_in_simulation():
    lam, mu_slow = 0.8, 0.25
    best_exact, best = two_server_threshold(lam, 1.0, mu_slow)
    assert 1 < best < math.inf
    servers = [ServerSpec("fast", {"default": 1.0}), ServerSpec("slow", {"default": mu_slow})]
    jobs = poisson_jobs(Random(31), N_JOBS, lam, exponential(1.0))

    def mean(threshold):
        result = Simulator(servers, Threshold(["fast", "slow"], {"slow": threshold})).run(jobs)
        return batch_means([r.sojourn for r in result.records[WARMUP:]])[0]

    means = {t: mean(t) for t in (1, int(best), int(best) + 6)}
    assert means[int(best)] == min(means.values())
    for t in (1, int(best) + 6):
        assert two_server_threshold(lam, 1.0, mu_slow, threshold=t)[0] > best_exact


def test_optimal_threshold_rises_as_the_slow_server_gets_slower():
    # With exponential sizes a long enough queue always justifies the slow
    # server, so the threshold stays finite and grows roughly like the speed ratio.
    thresholds = [two_server_threshold(0.3, 1.0, mu)[1] for mu in (0.5, 0.2, 0.05, 0.02)]
    assert thresholds == sorted(thresholds)
    assert thresholds[0] < thresholds[-1] < math.inf


@pytest.mark.parametrize("work", [exponential(1.0), deterministic(1.0), lognormal(1.0, 1.0)])
@pytest.mark.parametrize("lam,ratio", [(0.3, 0.1), (0.7, 0.5), (0.95, 0.25), (1.3, 0.8)])
def test_earliest_completion_with_exact_sizes_never_delays_a_job(work, lam, ratio):
    """With one slot per device, exact sizes and no join cost, no job finishes
    later than it would on the fastest device alone."""
    servers = [ServerSpec("fast", {"default": 1.0}), ServerSpec("slow", {"default": ratio})]
    jobs = poisson_jobs(Random(41), 4_000, lam, work)
    baseline = Simulator(servers, SingleServer("fast")).run(jobs)
    pooled = Simulator(servers, BindOnArrival(earliest_completion)).run(jobs)
    outcome = compare(pooled, baseline)
    assert outcome["late_share"] == 0.0
    assert outcome["mean_ratio"] <= 1.0


@pytest.mark.parametrize("pick,min_waiting,keep_copy", [("last", 1, True), ("first", 1, True), ("last", 3, True), ("last", 1, False)])
@pytest.mark.parametrize("work", [exponential(1.0), lognormal(1.0, 1.5)])
@pytest.mark.parametrize("lam,ratio", [(0.3, 0.1), (0.7, 0.5), (0.95, 0.25), (1.3, 0.8)])
def test_hedging_never_delays_a_job_without_knowing_sizes(work, lam, ratio, pick, min_waiting, keep_copy):
    servers = [ServerSpec("fast", {"default": 1.0}), ServerSpec("slow", {"default": ratio})]
    jobs = poisson_jobs(Random(43), 3_000, lam, work)
    baseline = Simulator(servers, SingleServer("fast")).run(jobs)
    policy = Hedge("fast", ["slow"], pick=pick, min_waiting=min_waiting, keep_copy=keep_copy)
    hedged = Simulator(servers, policy, estimate_work=class_mean_estimates(jobs)).run(jobs)
    outcome = compare(hedged, baseline)
    assert outcome["late_share"] == 0.0
    assert outcome["mean_ratio"] <= 1.0
    assert 0.0 <= hedged.wasted_work


@pytest.mark.parametrize("held_back", [{"patience": 2.0}, {"patience": 0.5}, {"after": 0.5}, {"after": 1.0, "after_of": "primary"}])
@pytest.mark.parametrize("work", [exponential(1.0), lognormal(1.0, 1.5)])
@pytest.mark.parametrize("lam,ratio", [(0.3, 0.125), (0.7, 0.5), (0.95, 0.25)])
def test_a_helper_held_back_from_hopeless_copies_delays_no_job_and_wastes_less(work, lam, ratio, held_back):
    """Fewer copies start no job later than the fast device alone would; what they save is the helper's time."""
    servers = [ServerSpec("fast", {"default": 1.0}), ServerSpec("slow", {"default": ratio})]
    jobs = poisson_jobs(Random(43), 3_000, lam, work)
    estimate = class_mean_estimates(jobs)
    baseline = Simulator(servers, SingleServer("fast")).run(jobs)
    at_once = Simulator(servers, Hedge("fast", ["slow"], keep_copy=False), estimate_work=estimate).run(jobs)
    patient = Simulator(servers, Hedge("fast", ["slow"], keep_copy=False, **held_back), estimate_work=estimate).run(jobs)
    outcome = compare(patient, baseline)
    assert outcome["late_share"] == 0.0 and outcome["mean_ratio"] <= 1.0
    assert patient.wasted_work <= at_once.wasted_work


@pytest.mark.parametrize("work", [exponential(1.0), lognormal(1.0, 1.5)])
@pytest.mark.parametrize("lam,slower", [(0.3, 2), (0.6, 1), (0.9, 4), (0.95, 8), (1.05, 2)])
def test_batch_jobs_given_to_a_helper_delay_no_interactive_job_and_are_faster_on_average(work, lam, slower):
    """Giving batch jobs away only ever shortens the line an interactive job waits in; the batch jobs
    themselves keep what they are held to, their average."""
    rates = lambda rate: {"interactive": rate, "batch": rate}
    servers = [ServerSpec("fast", rates(1.0)), ServerSpec("slow", rates(1.0 / slower))]
    jobs = poisson_jobs(Random(43), 4_000, lam, work, classes={"interactive": 0.5, "batch": 0.5})
    estimate = class_mean_estimates(jobs)
    alone = {r.job.id: r.finish for r in Simulator(servers, SingleServer("fast")).run(jobs).records}
    policy = Hedge("fast", ["slow"], keep_copy=False, patience=2.0, give=["batch"], give_margin=1.5)
    finish = {r.job.id: r.finish for r in Simulator(servers, policy, estimate_work=estimate).run(jobs).records}
    interactive, batch = ([j for j in jobs if j.job_class == kind] for kind in ("interactive", "batch"))
    assert all(finish[j.id] <= alone[j.id] + 1e-9 for j in interactive)
    assert sum(finish[j.id] - j.arrival for j in batch) <= sum(alone[j.id] - j.arrival for j in batch)


@pytest.mark.parametrize("helper_slots,keep_copy", [(1, True), (4, True), (1, False), (4, False)])
@pytest.mark.parametrize("work", [exponential(1.0), lognormal(1.0, 1.5)])
@pytest.mark.parametrize("lam,ratio", [(0.6, 0.25), (1.2, 0.5), (1.8, 0.25), (1.9, 0.8)])
def test_hedging_never_delays_a_job_against_a_batching_primary(work, lam, ratio, helper_slots, keep_copy):
    """Same guarantee when the baseline is the fast device running several
    jobs at once, each slower the more run together."""
    factor = lambda n: 1.0 / (1 + 0.3 * (n - 1))
    servers = [
        ServerSpec("fast", {"default": 1.0}, max_concurrency=4, speed_factor=factor),
        ServerSpec("slow", {"default": ratio}, max_concurrency=4, speed_factor=factor),
    ]
    jobs = poisson_jobs(Random(47), 3_000, lam, work)
    baseline = Simulator(servers, SingleServer("fast", concurrency=4)).run(jobs)
    policy = Hedge("fast", ["slow"], keep_copy=keep_copy, concurrency={"fast": 4, "slow": helper_slots})
    hedged = Simulator(servers, policy, estimate_work=class_mean_estimates(jobs)).run(jobs)
    outcome = compare(hedged, baseline)
    assert outcome["late_share"] == 0.0, outcome
    assert outcome["mean_ratio"] <= 1.0


@pytest.mark.parametrize("slots", [1, 4])
@pytest.mark.parametrize("work", [exponential(1.0), lognormal(1.0, 1.5)])
@pytest.mark.parametrize("small,large", [(0.6, 0.1), (0.9, 0.1), (0.9, 0.25), (0.5, 0.3)])
def test_home_first_hedging_delays_no_job_of_any_class(work, small, large, slots):
    """Every class is held to its own baseline: its home device serving only
    that class. Copies of the other class must not cost it anything."""
    factor = lambda n: 1.0 / (1 + 0.3 * (n - 1))
    servers = [
        ServerSpec("gpu", {"small": 1.0}, max_concurrency=slots, speed_factor=factor),
        ServerSpec("mac", {"small": 0.4, "large": 0.4}, max_concurrency=slots, speed_factor=factor),
    ]
    home = {"small": "gpu", "large": "mac"}
    jobs = poisson_jobs(Random(53), 3_000, small + large, work, classes={"small": small, "large": large})
    alone = {}
    for job_class, device in home.items():
        subset = [j for j in jobs if j.job_class == job_class]
        for record in Simulator(servers, SingleServer(device, slots)).run(subset).records:
            alone[record.job.id] = record.finish
    policy = HomeFirstHedge(home, concurrency={"gpu": slots, "mac": slots})
    result = Simulator(servers, policy, estimate_work=class_mean_estimates(jobs)).run(jobs)
    late = [r.job.id for r in result.records if r.finish > alone[r.job.id] + 1e-9]
    assert not late
    assert sum(r.finish for r in result.records) < sum(alone.values())


@pytest.mark.parametrize("respect_owner", [False, True])
@pytest.mark.parametrize("lam,ratio", [(0.7, 0.5), (0.95, 0.25)])
def test_hedging_delays_no_job_when_the_helper_has_an_owner(lam, ratio, respect_owner):
    jobs = poisson_jobs(Random(59), 3_000, lam, exponential(1.0))
    horizon = jobs[-1].arrival * 2
    servers = [
        ServerSpec("fast", {"default": 1.0}),
        ServerSpec("slow", {"default": ratio}, owner_load=owner_sessions(Random(61), horizon, 20.0, 20.0, 0.3)),
    ]
    baseline = Simulator(servers, SingleServer("fast")).run(jobs)
    hedged = Simulator(servers, Hedge("fast", ["slow"], respect_owner=respect_owner)).run(jobs)
    assert compare(hedged, baseline)["late_share"] == 0.0
    usage = hedged.devices["slow"]
    assert usage.owner_time > 0
    assert (usage.intrusion_time == 0.0) == respect_owner
