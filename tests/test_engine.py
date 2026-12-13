import math
from random import Random

import pytest

from fjotur_sim.engine import PolicyError, Simulator, StarvationError
from fjotur_sim.model import Cancel, Job, ServerSpec, Start, WakeAt
from fjotur_sim.policies import (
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
from fjotur_sim.workload import exponential, piecewise_poisson, poisson_jobs


def jobs_of(*specs):
    return [Job(i, arrival, cls, work) for i, (arrival, work, cls) in enumerate(specs)]


def test_single_slot_is_first_come_first_served():
    jobs = jobs_of((0.0, 2.0, "a"), (0.5, 1.0, "a"), (10.0, 4.0, "a"))
    result = Simulator([ServerSpec("s", {"a": 2.0})], SingleServer("s")).run(jobs)
    assert [(r.start, r.finish) for r in result.records] == [(0.0, 1.0), (1.0, 1.5), (10.0, 12.0)]


def test_shared_speed_at_concurrency_two():
    # Two jobs together each run at half speed; alone a job runs at full speed.
    server = ServerSpec("s", {"a": 1.0}, max_concurrency=2, speed_factor=lambda n: 1.0 / n)
    jobs = jobs_of((0.0, 2.0, "a"), (1.0, 0.5, "a"))
    result = Simulator([server], SingleServer("s", concurrency=2)).run(jobs)
    assert [r.finish for r in result.records] == pytest.approx([2.5, 2.0])


def test_work_is_conserved_under_load_dependent_speed():
    rng = Random(3)
    jobs = poisson_jobs(rng, 400, 0.9, exponential(1.0))
    factor = lambda n: 1.0 / (1 + 0.3 * (n - 1))
    server = ServerSpec("s", {"default": 1.0}, max_concurrency=4, speed_factor=factor)
    result = Simulator([server], SingleServer("s", concurrency=4)).run(jobs)
    # Total throughput never exceeds 4 * factor(4), never drops below 1 while busy.
    busy_lower_bound = sum(j.work for j in jobs) / (4 * factor(4))
    assert result.end_time >= busy_lower_bound
    assert all(r.finish - r.start >= r.job.work - 1e-9 for r in result.records)
    assert len(result.records) == len(jobs)


def test_concurrency_one_matches_plain_server_exactly():
    jobs = poisson_jobs(Random(5), 500, 0.8, exponential(1.0))
    plain = Simulator([ServerSpec("s", {"default": 1.0})], SingleServer("s")).run(jobs)
    capped = Simulator(
        [ServerSpec("s", {"default": 1.0}, max_concurrency=4, speed_factor=lambda n: 0.7**n)],
        SingleServer("s", concurrency=1),
    ).run(jobs)
    scale = 0.7  # speed_factor(1)
    assert [r.finish - r.start for r in capped.records] == pytest.approx(
        [(r.finish - r.start) / scale for r in plain.records]
    )


def test_infeasible_class_never_runs_on_that_device():
    servers = [ServerSpec("gpu", {"small": 4.0}), ServerSpec("mac", {"small": 1.0, "large": 1.0})]
    jobs = poisson_jobs(Random(1), 300, 1.5, exponential(1.0), classes={"small": 1, "large": 1})
    for policy in (
        Threshold(["gpu", "mac"]),
        BindOnArrival(earliest_completion),
        BindOnArrival(shortest_queue),
        BindOnArrival(shortest_expected_delay),
        BindOnArrival(idle_else_random(Random(2))),
    ):
        result = Simulator(servers, policy).run(jobs)
        assert all(r.server == "mac" for r in result.records if r.job.job_class == "large")
        assert any(r.server == "gpu" for r in result.records)


def test_starting_on_a_device_that_cannot_run_the_job_is_an_error():
    class Wrong:
        def decide(self, view):
            return [Start(j.id, "gpu") for j in view.waiting]

    servers = [ServerSpec("gpu", {"small": 1.0})]
    with pytest.raises(PolicyError):
        Simulator(servers, Wrong()).run(jobs_of((0.0, 1.0, "large")))


def test_jobs_left_unstarted_are_reported():
    servers = [ServerSpec("gpu", {"small": 1.0})]
    with pytest.raises(StarvationError):
        Simulator(servers, SingleServer("gpu")).run(jobs_of((0.0, 1.0, "large")))


def test_join_cost_delays_availability():
    servers = [
        ServerSpec("fast", {"a": 1.0}),
        ServerSpec("helper", {"a": 1.0}, join_cost=5.0, initially_active=False),
    ]
    jobs = jobs_of((0.0, 10.0, "a"), (1.0, 1.0, "a"))
    policy = ActivateAt(Threshold(["fast", "helper"]), {"helper": 2.0})
    result = Simulator(servers, policy).run(jobs)
    assert result.activations == {"helper": (2.0, 7.0)}
    assert (result.records[1].server, result.records[1].start, result.records[1].finish) == ("helper", 7.0, 8.0)


def test_never_activated_device_is_never_used():
    servers = [
        ServerSpec("fast", {"a": 1.0}),
        ServerSpec("helper", {"a": 5.0}, initially_active=False),
    ]
    jobs = poisson_jobs(Random(4), 200, 0.8, exponential(1.0), classes={"a": 1})
    for policy in (Threshold(["helper", "fast"]), BindOnArrival(earliest_completion)):
        result = Simulator(servers, policy).run(jobs)
        assert {r.server for r in result.records} == {"fast"}


def test_join_drag_slows_the_others_while_warming():
    servers = [
        ServerSpec("fast", {"a": 1.0}),
        ServerSpec("helper", {"a": 1.0}, join_cost=4.0, join_drag=0.5, initially_active=False),
    ]
    policy = ActivateAt(SingleServer("fast"), {"helper": 1.0})
    result = Simulator(servers, policy).run(jobs_of((0.0, 6.0, "a")))
    # 1 unit before the join, 2 units during the 4 s at half speed, 3 units after.
    assert result.records[0].finish == pytest.approx(8.0)


def test_join_drag_zero_pauses_the_others():
    servers = [
        ServerSpec("fast", {"a": 1.0}),
        ServerSpec("helper", {"a": 1.0}, join_cost=4.0, join_drag=0.0, initially_active=False),
    ]
    policy = ActivateAt(SingleServer("fast"), {"helper": 0.0})
    result = Simulator(servers, policy).run(jobs_of((0.0, 2.0, "a")))
    assert result.records[0].finish == pytest.approx(6.0)


def test_activate_on_queue_joins_once_the_backlog_builds():
    servers = [
        ServerSpec("fast", {"default": 1.0}),
        ServerSpec("helper", {"default": 1.0}, join_cost=1.0, initially_active=False),
    ]
    jobs = piecewise_poisson(Random(9), [(50.0, 0.2), (50.0, 3.0)], exponential(1.0))
    policy = ActivateOnQueue(Threshold(["fast", "helper"]), "helper", queue_length=5)
    result = Simulator(servers, policy).run(jobs)
    requested, ready = result.activations["helper"]
    assert requested > 50.0 and ready == pytest.approx(requested + 1.0)
    assert any(r.server == "helper" for r in result.records)


def test_estimates_reach_the_policy_but_not_the_engine():
    servers = [ServerSpec("fast", {"a": 1.0}), ServerSpec("slow", {"a": 0.5})]
    jobs = jobs_of((0.0, 1.0, "a"), (0.0, 1.0, "a"))
    # The policy believes the first job is huge, so it sends the second to the slow device.
    estimate = lambda job: 100.0 if job.id == 0 else 1.0
    result = Simulator(servers, BindOnArrival(earliest_completion), estimate_work=estimate).run(jobs)
    assert [(r.server, r.finish) for r in result.records] == [("fast", 1.0), ("slow", 2.0)]
    assert math.isclose(result.end_time, 2.0)


def test_first_copy_to_finish_completes_the_job_and_the_other_is_cancelled():
    servers = [ServerSpec("fast", {"a": 1.0}), ServerSpec("slow", {"a": 0.5})]
    # Job 0 occupies the fast device for 4 s; job 1 (2 units) is copied to the
    # slow device at t=0 and would finish there at t=4, exactly when its turn
    # on the fast device comes; job 2 keeps the line non-trivial.
    jobs = jobs_of((0.0, 4.0, "a"), (0.0, 1.0, "a"), (0.0, 6.0, "a"))
    result = Simulator(servers, Hedge("fast", ["slow"], pick="first")).run(jobs)
    by_id = {r.job.id: r for r in result.records}
    assert (by_id[1].server, by_id[1].finish) == ("slow", 2.0)
    # Job 2 is copied to the slow device at t=2, reaches the fast one at t=4
    # and finishes there at t=10 (the slow copy would need until t=14).
    assert (by_id[2].server, by_id[2].start, by_id[2].finish) == ("fast", 4.0, 10.0)
    assert result.wasted_work == pytest.approx(4.0)  # 8 s on the slow device at 0.5


def test_cancelling_the_helper_copy_frees_the_helper():
    servers = [ServerSpec("fast", {"a": 1.0}), ServerSpec("slow", {"a": 0.5})]
    jobs = jobs_of((0.0, 4.0, "a"), (0.0, 6.0, "a"), (4.5, 1.0, "a"))
    result = Simulator(servers, Hedge("fast", ["slow"], keep_copy=False)).run(jobs)
    by_id = {r.job.id: r for r in result.records}
    # Job 1's copy on the slow device is dropped at t=4 when it reaches the
    # fast one, so the slow device is free to copy job 2 when it arrives.
    assert (by_id[1].server, by_id[1].finish) == ("fast", 10.0)
    assert (by_id[2].server, by_id[2].start, by_id[2].finish) == ("slow", 4.5, 6.5)
    assert result.wasted_work == pytest.approx(2.0)


def test_a_cancelled_job_goes_back_to_waiting():
    class StartThenCancel:
        def __init__(self):
            self.cancelled = False

        def decide(self, view):
            if view.servers["slow"].running:
                assert not view.waiting
                if view.now >= 1.0 and not self.cancelled:
                    self.cancelled = True
                    return [Cancel(0, "slow")]
                return []
            if view.servers["fast"].running or not view.waiting:
                return []
            return [Start(0, "fast")] if self.cancelled else [Start(0, "slow"), WakeAt(1.0)]

    servers = [ServerSpec("fast", {"a": 1.0}), ServerSpec("slow", {"a": 0.5})]
    result = Simulator(servers, StartThenCancel()).run(jobs_of((0.0, 3.0, "a")))
    assert (result.records[0].server, result.records[0].start, result.records[0].finish) == ("fast", 1.0, 4.0)
    assert result.wasted_work == pytest.approx(0.5)


def test_a_second_copy_on_the_same_device_is_an_error():
    class Twice:
        def decide(self, view):
            return [Start(0, "s")] if view.now == 0 and len(view.servers["s"].running) < 2 else []

    servers = [ServerSpec("s", {"a": 1.0}, max_concurrency=2)]
    with pytest.raises(PolicyError):
        Simulator(servers, Twice()).run(jobs_of((0.0, 1.0, "a")))


def test_device_time_is_recorded_per_device():
    servers = [ServerSpec("fast", {"a": 1.0}), ServerSpec("slow", {"a": 0.5})]
    jobs = jobs_of((0.0, 4.0, "a"), (0.0, 6.0, "a"), (4.5, 1.0, "a"))
    result = Simulator(servers, Hedge("fast", ["slow"], keep_copy=False)).run(jobs)
    fast, slow = result.devices["fast"], result.devices["slow"]
    # fast: job 0 on [0, 4], job 1 on [4, 10]. slow: a copy of job 1 on [0, 4]
    # (cancelled when job 1 reaches the fast device), then job 2 on [4.5, 6.5].
    assert (fast.busy_time, fast.useful_work, fast.wasted_work) == pytest.approx((10.0, 10.0, 0.0))
    assert (slow.busy_time, slow.useful_work, slow.wasted_work) == pytest.approx((6.0, 1.0, 2.0))
    assert slow.wasted_copy_time == pytest.approx(4.0)
    assert slow.discarded_share == pytest.approx(2.0 / 3.0)
    assert result.busy_time == pytest.approx(16.0)
    assert result.wasted_work == pytest.approx(2.0)


def test_busy_time_counts_a_device_once_however_many_jobs_it_runs():
    server = ServerSpec("s", {"a": 1.0}, max_concurrency=2, speed_factor=lambda n: 1.0 / n)
    result = Simulator([server], SingleServer("s", concurrency=2)).run(jobs_of((0.0, 2.0, "a"), (1.0, 0.5, "a")))
    usage = result.devices["s"]
    assert (usage.busy_time, usage.useful_work, usage.wasted_work) == pytest.approx((2.5, 2.5, 0.0))


def test_owner_load_slows_jobs_and_is_accounted():
    # The owner takes the device from t=1 to t=3, leaving a quarter of it.
    server = ServerSpec("s", {"a": 1.0}, owner_load=[(1.0, 0.25), (3.0, 1.0)])
    result = Simulator([server], SingleServer("s")).run(jobs_of((0.0, 2.0, "a")))
    # 1 unit before, 0.5 during the 2 s the owner is there, 0.5 after.
    assert result.records[0].finish == pytest.approx(3.5)
    usage = result.devices["s"]
    assert (usage.owner_time, usage.intrusion_time) == pytest.approx((2.0, 2.0))


def test_owner_time_is_counted_even_when_nothing_is_scheduled():
    server = ServerSpec("s", {"a": 1.0}, owner_load=[(1.0, 0.0), (4.0, 1.0)])
    result = Simulator([server], SingleServer("s")).run(jobs_of((5.0, 1.0, "a")))
    usage = result.devices["s"]
    assert (usage.owner_time, usage.intrusion_time) == pytest.approx((3.0, 0.0))


def test_hedge_that_respects_the_owner_leaves_when_the_owner_arrives():
    servers = [
        ServerSpec("fast", {"a": 1.0}),
        ServerSpec("slow", {"a": 0.5}, owner_load=[(1.0, 0.5), (20.0, 1.0)]),
    ]
    jobs = jobs_of((0.0, 4.0, "a"), (0.0, 3.0, "a"))
    polite = Simulator(servers, Hedge("fast", ["slow"], respect_owner=True)).run(jobs)
    rude = Simulator(servers, Hedge("fast", ["slow"])).run(jobs)
    assert polite.devices["slow"].intrusion_time == 0.0
    assert polite.devices["slow"].wasted_work == pytest.approx(0.5)  # 1 s at 0.5 before the owner came
    assert polite.records[1].finish == pytest.approx(7.0)  # as on the fast device alone
    assert rude.devices["slow"].intrusion_time > 0.0


def test_guest_copies_give_way_to_home_work():
    servers = [ServerSpec("gpu", {"small": 1.0}), ServerSpec("mac", {"small": 0.5, "large": 0.5})]
    # Two small jobs at t=0: one runs on the gpu, the mac copies the other.
    # A large job arrives at t=1; the mac must drop the copy and take it at once.
    jobs = jobs_of((0.0, 4.0, "small"), (0.0, 4.0, "small"), (1.0, 1.0, "large"))
    policy = HomeFirstHedge({"small": "gpu", "large": "mac"})
    result = Simulator(servers, policy).run(jobs)
    by_id = {r.job.id: r for r in result.records}
    assert (by_id[2].server, by_id[2].start, by_id[2].finish) == ("mac", 1.0, 3.0)
    assert by_id[1].finish <= 8.0  # no later than on the gpu alone
    # The copy is dropped at t=1 (0.5 done), restarted from scratch at t=3 once
    # the large job is finished, and dropped again at t=4 when its job reaches the gpu.
    assert result.devices["mac"].wasted_work == pytest.approx(1.0)
