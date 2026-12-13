"""Model chunks loaded into device memory, and one copy taking over from another."""

from random import Random

import pytest

from fjotur_sim.engine import PolicyError, Simulator
from fjotur_sim.model import (
    Activate,
    Assign,
    Cancel,
    Job,
    Load,
    LoadSpec,
    ServerSpec,
    Slot,
    Start,
    Unload,
    WakeAt,
    isolated,
)
from fjotur_sim.policies import Composed, SingleServer
from fjotur_sim.workload import exponential, poisson_jobs


class Script:
    """Issue fixed actions at fixed times: {time: [actions]}. A step waits
    until the jobs it names have arrived: arrivals at the same instant are
    handled one at a time, each followed by a consultation."""

    def __init__(self, steps):
        self._steps = dict(steps)
        self._asked = False

    def decide(self, view):
        if not self._asked:
            self._asked = True
            return [WakeAt(t) for t in self._steps if t > view.now]
        known = {j.id for j in view.waiting} | {r.id for s in view.servers.values() for r in s.running}
        step = self._steps.get(view.now, [])
        if known and all(a.job_id in known for a in step if isinstance(a, (Start, Cancel))):
            return self._steps.pop(view.now, [])
        return []


def usage(result, name):
    return result.devices[name]


def test_a_job_runs_on_the_chunk_it_names_not_its_class():
    server = ServerSpec("s", {"big": 2.0})
    jobs = [Job(0, 0.0, "interactive", 4.0, chunk="big")]
    result = Simulator([server], SingleServer("s")).run(jobs)
    assert result.records[0].finish == 2.0


def test_loading_takes_time_and_work_cannot_start_before_it_is_done():
    server = ServerSpec("s", {"m": 1.0}, load={"m": LoadSpec(seconds=3.0)}, initially_loaded=frozenset())
    jobs = [Job(0, 0.0, "m", 2.0)]
    result = Simulator([server], Script({0.0: [Load("m", "s")], 3.0: [Start(0, "s")]})).run(jobs)
    assert result.records[0].start == 3.0
    assert result.loads == (("s", "m", 0.0, 3.0),)
    with pytest.raises(PolicyError, match="not loaded"):
        Simulator([server], Script({0.0: [Load("m", "s")], 2.0: [Start(0, "s")]})).run(jobs)


def test_memory_limits_what_can_be_loaded_together():
    server = ServerSpec(
        "s",
        {"a": 1.0, "b": 1.0},
        memory=10.0,
        load={"a": LoadSpec(memory=6.0), "b": LoadSpec(memory=6.0)},
        initially_loaded=frozenset({"a"}),
    )
    jobs = [Job(0, 0.0, "x", 1.0, chunk="b")]
    with pytest.raises(PolicyError, match="not enough memory"):
        Simulator([server], Script({0.0: [Load("b", "s")]})).run(jobs)
    swap = Script({0.0: [Unload("a", "s"), Load("b", "s"), Start(0, "s")]})
    assert Simulator([server], swap).run(jobs).records[0].finish == 1.0


def test_memory_counts_chunks_still_loading():
    server = ServerSpec(
        "s",
        {"a": 1.0, "b": 1.0},
        memory=10.0,
        load={"a": LoadSpec(memory=6.0, seconds=5.0), "b": LoadSpec(memory=6.0)},
        initially_loaded=frozenset(),
    )
    with pytest.raises(PolicyError, match="not enough memory"):
        Simulator([server], Script({0.0: [Load("a", "s")], 1.0: [Load("b", "s")]})).run([Job(0, 0.0, "a", 1.0)])


def test_a_chunk_in_use_cannot_be_unloaded():
    server = ServerSpec("s", {"a": 1.0})
    with pytest.raises(PolicyError, match="work is running"):
        Simulator([server], Script({0.0: [Start(0, "s"), Unload("a", "s")]})).run([Job(0, 0.0, "a", 1.0)])


def test_loading_can_slow_work_on_the_same_device():
    server = ServerSpec(
        "s",
        {"a": 1.0, "b": 1.0},
        load={"b": LoadSpec(seconds=4.0, drag_self=0.5)},
        initially_loaded=frozenset({"a"}),
    )
    other = ServerSpec("o", {"a": 1.0})
    jobs = [Job(0, 0.0, "a", 4.0), Job(1, 0.0, "a", 4.0)]
    script = Script({0.0: [Start(0, "s"), Start(1, "o"), Load("b", "s")]})
    result = Simulator([server, other], script).run(jobs)
    # On s: 4 s at half speed does 2 of the 4, the rest at full speed. o is untouched.
    assert [r.finish for r in result.records] == pytest.approx([6.0, 4.0])


def test_loading_can_slow_the_other_devices_instead():
    server = ServerSpec(
        "s",
        {"a": 1.0, "b": 1.0},
        load={"b": LoadSpec(seconds=4.0, drag_others=0.5)},
        initially_loaded=frozenset({"a"}),
    )
    other = ServerSpec("o", {"a": 1.0})
    jobs = [Job(0, 0.0, "a", 4.0), Job(1, 0.0, "a", 4.0)]
    script = Script({0.0: [Start(0, "s"), Start(1, "o"), Load("b", "s")]})
    result = Simulator([server, other], script).run(jobs)
    assert [r.finish for r in result.records] == pytest.approx([4.0, 6.0])


def test_joining_a_device_loads_all_its_chunks_in_one_step():
    server = ServerSpec("s", {"a": 1.0, "b": 1.0}, join_cost=2.0, initially_active=False)
    seen = []

    class Watch:
        def decide(self, view):
            seen.append((view.now, view.servers["s"].state, sorted(view.servers["s"].loaded)))
            if view.now == 0.0 and view.servers["s"].state == "inactive":
                return [Activate("s")]
            if view.servers["s"].can_run("b") and view.waiting:
                return [Start(view.waiting[0].id, "s")]
            return []

    result = Simulator([server], Watch()).run([Job(0, 0.0, "b", 1.0)])
    assert result.records[0].start == 2.0
    assert result.activations == {"s": (0.0, 2.0)}
    assert (2.0, "active", ["a", "b"]) in seen
    assert not any(loaded == ["a"] or loaded == ["b"] for _, _, loaded in seen)


def takeover_servers(read_rate):
    return [
        ServerSpec("fast", {"m": 1.0}, read_rates={"m": read_rate}),
        ServerSpec("helper", {"m": 0.5}),
    ]


# Job 0 occupies the fast device until t=4. Job 1 (10 units) arrives at 0.
# Alone, the fast device would finish job 1 at t=14.
TAKEOVER_JOBS = [Job(0, 0.0, "m", 4.0), Job(1, 0.0, "m", 10.0)]


def test_taking_over_rereads_then_continues_from_where_the_other_copy_was():
    script = Script(
        {
            0.0: [Start(0, "fast"), Start(1, "helper")],
            4.0: [Start(1, "fast", resume_from="helper"), Cancel(1, "helper")],
        }
    )
    result = Simulator(takeover_servers(read_rate=4.0), script).run(TAKEOVER_JOBS)
    # Helper wrote 2 units by t=4. Fast re-reads them in 0.5 s, then writes the other 8.
    assert result.records[1].finish == pytest.approx(12.5)
    assert result.records[1].server == "fast"
    assert usage(result, "fast").reread_time == pytest.approx(0.5)
    assert usage(result, "helper").useful_work == pytest.approx(2.0)
    assert usage(result, "helper").wasted_work == 0.0
    assert usage(result, "fast").useful_work == pytest.approx(4.0 + 8.0)


def test_taking_over_is_slower_than_alone_when_reading_is_slower_than_writing():
    script = Script(
        {
            0.0: [Start(0, "fast"), Start(1, "helper")],
            4.0: [Start(1, "fast", resume_from="helper"), Cancel(1, "helper")],
        }
    )
    result = Simulator(takeover_servers(read_rate=0.1), script).run(TAKEOVER_JOBS)
    # Re-reading 2 units at 0.1/s takes 20 s: 4 + 20 + 8, against 14 alone.
    assert result.records[1].finish == pytest.approx(32.0)
    assert result.records[1].finish > 14.0


def test_the_copy_taken_over_from_keeps_running_until_it_is_cancelled():
    script = Script({0.0: [Start(0, "fast"), Start(1, "helper")], 4.0: [Start(1, "fast", resume_from="helper")]})
    result = Simulator(takeover_servers(read_rate=4.0), script).run(TAKEOVER_JOBS)
    assert result.records[1].finish == pytest.approx(12.5)
    # The helper went on to 6.25 units; only the 2 that were taken over counted.
    assert usage(result, "helper").useful_work == pytest.approx(2.0)
    assert usage(result, "helper").wasted_work == pytest.approx(4.25)


def test_work_taken_over_is_wasted_if_the_copy_that_took_it_is_dropped():
    script = Script(
        {
            0.0: [Start(0, "fast"), Start(1, "helper")],
            4.0: [Start(1, "fast", resume_from="helper")],
            6.5: [Cancel(1, "fast")],
        }
    )
    result = Simulator(takeover_servers(read_rate=4.0), script).run(TAKEOVER_JOBS)
    assert result.records[1].server == "helper"
    assert result.records[1].finish == pytest.approx(20.0)
    assert usage(result, "helper").useful_work == pytest.approx(10.0)
    # Fast wrote 2 units of its own after 0.5 s of re-reading; all of it is discarded.
    assert usage(result, "fast").wasted_work == pytest.approx(2.0)
    assert usage(result, "fast").useful_work == pytest.approx(4.0)


def test_a_paused_device_makes_no_progress_on_its_reread():
    servers = [
        ServerSpec("fast", {"m": 1.0}, read_rates={"m": 4.0}),
        ServerSpec("helper", {"m": 0.5, "x": 1.0}, load={"x": LoadSpec(seconds=3.0, drag_others=0.0)},
                   initially_loaded=frozenset({"m"})),
    ]
    script = Script(
        {
            0.0: [Start(0, "fast"), Start(1, "helper")],
            4.0: [Start(1, "fast", resume_from="helper"), Cancel(1, "helper"), Load("x", "helper")],
        }
    )
    result = Simulator(servers, script).run(TAKEOVER_JOBS)
    # Everything else stands still for the 3 s the helper loads: 12.5 becomes 15.5.
    assert result.records[1].finish == pytest.approx(15.5)
    assert usage(result, "fast").reread_time == pytest.approx(0.5)


def test_work_is_conserved_across_two_takeovers_in_a_row():
    servers = [
        ServerSpec("a", {"m": 0.5}),
        ServerSpec("b", {"m": 1.0}, read_rates={"m": 4.0}),
        ServerSpec("c", {"m": 2.0}, read_rates={"m": 8.0}),
    ]
    script = Script(
        {
            0.0: [Start(0, "a")],
            4.0: [Start(0, "b", resume_from="a"), Cancel(0, "a")],
            6.5: [Start(0, "c", resume_from="b")],
        }
    )
    result = Simulator(servers, script).run([Job(0, 0.0, "m", 10.0)])
    # a wrote 2 by t=4; b re-read them by 4.5 and wrote 2 more by 6.5;
    # c re-reads 4 in 0.5 s and writes the last 6 in 3 s.
    assert result.records[0].server == "c"
    assert result.records[0].finish == pytest.approx(10.0)
    assert [usage(result, n).useful_work for n in "abc"] == pytest.approx([2.0, 2.0, 6.0])
    # b kept writing until c finished: 3.5 more units, discarded.
    assert usage(result, "b").wasted_work == pytest.approx(3.5)
    assert usage(result, "a").wasted_work == 0.0


def test_taking_over_needs_a_copy_to_take_over_and_a_read_rate():
    with pytest.raises(PolicyError, match="no copy"):
        Simulator(takeover_servers(4.0), Script({0.0: [Start(1, "fast", resume_from="helper")]})).run(TAKEOVER_JOBS)
    script = Script({0.0: [Start(1, "fast"), Start(1, "helper", resume_from="fast")]})
    with pytest.raises(PolicyError, match="cannot re-read"):
        Simulator(takeover_servers(4.0), script).run(TAKEOVER_JOBS)


def test_the_view_shows_what_a_decision_needs():
    server = ServerSpec(
        "s",
        {"a": 1.0, "b": 1.0},
        memory=10.0,
        load={"a": LoadSpec(memory=4.0), "b": LoadSpec(memory=3.0, seconds=2.0)},
        initially_loaded=frozenset({"a"}),
        read_rates={"a": 5.0},
    )
    seen = {}

    class Look:
        def decide(self, view):
            s = view.servers["s"]
            seen[view.now] = (s.loaded, dict(s.loading), s.memory_free, s.can_take_over("a"), s.can_take_over("b"))
            if view.now == 0.0 and not s.loading and view.waiting:
                return [Load("b", "s"), Start(0, "s")]
            return []

    Simulator([server], Look()).run([Job(0, 0.0, "a", 3.0)])
    assert seen[0.0] == (frozenset({"a"}), {"b": 2.0}, 3.0, True, False)
    assert seen[2.0][0] == frozenset({"a", "b"})


class EverythingEverywhere:
    """One slot per device holding every chunk the device can run."""

    def place(self, view):
        return {name: [Slot("0", s.max_concurrency, None, frozenset(s.est_rates))] for name, s in view.servers.items()}


class HelperThenTakeOver:
    """The primary serves in arrival order. The helper starts on the oldest
    job nobody runs; when the primary is free it takes that job over."""

    def dispatch(self, view):
        primary, helper = view.servers["fast"], view.servers["helper"]
        if not primary.running and primary.can_run("m"):
            if helper.running:
                job = helper.running[0]
                return [Start(job.id, "fast", resume_from="helper"), Cancel(job.id, "helper")]
            if view.waiting:
                return [Start(view.waiting[0].id, "fast")]
        if primary.running and not helper.running and helper.can_run("m") and view.waiting:
            return [Start(view.waiting[0].id, "helper")]
        return []


def test_placement_and_dispatch_are_decided_separately():
    servers = [
        ServerSpec("fast", {"m": 1.0}, load={"m": LoadSpec(seconds=1.0)}, initially_loaded=frozenset(), read_rates={"m": 8.0}),
        ServerSpec("helper", {"m": 0.4}, load={"m": LoadSpec(seconds=2.0)}, initially_loaded=frozenset()),
    ]
    jobs = poisson_jobs(Random(7), 300, 0.8, exponential(1.0), {"m": 1.0})
    result = Simulator(servers, Composed(EverythingEverywhere(), HelperThenTakeOver())).run(jobs)
    assert len(result.records) == 300
    assert usage(result, "fast").reread_time > 0
    # Every unit of every job was produced exactly once by a copy that counted.
    useful = sum(d.useful_work for d in result.devices.values())
    assert useful == pytest.approx(sum(j.work for j in jobs))


def test_dispatch_may_not_touch_the_table():
    class Oversteps:
        def dispatch(self, view):
            return [Load("b", "s")] if view.waiting else []

    server = ServerSpec("s", {"a": 1.0, "b": 1.0}, initially_loaded=frozenset({"a"}))
    with pytest.raises(PolicyError, match="dispatch may not issue"):
        Simulator([server], Composed(EverythingAsIs(), Oversteps())).run([Job(0, 0.0, "a", 1.0)])


class EverythingAsIs:
    def place(self, view):
        return {}


class Fixed:
    """Placement that wants one table from the start and another from a given time."""

    def __init__(self, first, later=None, at=None):
        self._first, self._later, self._at = first, later, at
        self.calls = 0

    def place(self, view):
        self.calls += 1
        return self._later if self._at is not None and view.now >= self._at else self._first


class OldestFirst:
    """Start waiting jobs wherever their chunk is assigned, loaded and has room."""

    def dispatch(self, view):
        for job in view.waiting:
            for name, server in view.servers.items():
                if server.free_in(job.chunk) > 0:
                    return [Start(job.id, name)]
        return []


def two_chunk_device(**kwargs):
    return ServerSpec(
        "s",
        {"a": 1.0, "b": 1.0},
        memory=10.0,
        load={"a": LoadSpec(memory=6.0, seconds=1.0), "b": LoadSpec(memory=6.0, seconds=2.0)},
        initially_loaded=frozenset({"a"}),
        max_concurrency=4,
        **kwargs,
    )


def row(*chunks, name="0", concurrency=4, memory=None):
    return {"s": [Slot(name, concurrency, memory, frozenset(chunks))]}


def test_the_same_table_again_changes_nothing():
    placement = Fixed(row("a"))
    result = Simulator([two_chunk_device()], Composed(placement, OldestFirst())).run([Job(0, 0.0, "a", 2.0)])
    assert result.records[0].finish == 2.0
    assert result.loads == ()
    assert placement.calls < 20  # asked after each event, never in a loop


def test_swapping_an_idle_chunk_frees_its_memory_at_once():
    placement = Fixed(row("a"), row("b"), at=1.0)
    jobs = [Job(0, 1.0, "x", 1.0, chunk="b")]
    result = Simulator([two_chunk_device()], Composed(placement, OldestFirst())).run(jobs)
    assert result.loads == (("s", "b", 1.0, 3.0),)
    assert result.records[0].start == 3.0


def test_a_chunk_in_use_drains_and_the_next_load_waits_for_its_memory():
    seen = []

    class Watch(OldestFirst):
        def dispatch(self, view):
            s = view.servers["s"]
            seen.append((view.now, sorted(s.draining), s.can_run("a")))
            return super().dispatch(view)

    placement = Fixed(row("a"), row("b"), at=1.0)
    jobs = [Job(0, 0.0, "a", 5.0), Job(1, 1.0, "x", 1.0, chunk="b")]
    result = Simulator([two_chunk_device()], Composed(placement, Watch())).run(jobs)
    # a keeps its running job until t=5; only then is there room to load b (2 s).
    assert result.records[0].finish == 5.0
    assert result.loads == (("s", "b", 5.0, 7.0),)
    assert result.records[1].start == 7.0
    assert (1.0, ["a"], False) in seen


def test_work_cannot_start_on_a_chunk_that_is_draining():
    script = Script(
        {
            0.0: [Start(0, "s")],
            1.0: [Assign("s", (Slot("0", 4, None, frozenset({"b"})),)), Start(1, "s")],
        }
    )
    jobs = [Job(0, 0.0, "a", 5.0), Job(1, 1.0, "a", 1.0)]
    with pytest.raises(PolicyError, match="being unloaded"):
        Simulator([two_chunk_device()], script).run(jobs)


def test_a_chunk_listed_again_before_it_left_is_not_reloaded():
    script = Script(
        {
            0.0: [Start(0, "s")],
            1.0: [Assign("s", (Slot("0", 4, None, frozenset()),))],
            2.0: [Assign("s", (Slot("0", 4, None, frozenset({"a"})),)), Start(1, "s")],
        }
    )
    jobs = [Job(0, 0.0, "a", 5.0), Job(1, 1.5, "a", 1.0)]
    result = Simulator([two_chunk_device()], script).run(jobs)
    assert result.loads == ()
    assert result.records[1].start == 2.0


def test_a_chunk_dropped_while_loading_finishes_loading_then_leaves():
    server = ServerSpec(
        "s",
        {"a": 1.0, "b": 1.0},
        memory=10.0,
        load={"a": LoadSpec(memory=6.0, seconds=4.0), "b": LoadSpec(memory=6.0, seconds=1.0)},
        initially_loaded=frozenset(),
    )
    script = Script(
        {
            0.0: [Assign("s", (Slot("0", 1, None, frozenset({"a"})),))],
            1.0: [Assign("s", (Slot("0", 1, None, frozenset({"b"})),))],
            5.0: [Start(0, "s")],
        }
    )
    result = Simulator([server], script).run([Job(0, 0.0, "x", 1.0, chunk="b")])
    # a holds its memory until it finishes loading at t=4; b loads after that.
    assert result.loads == (("s", "a", 0.0, 4.0), ("s", "b", 4.0, 5.0))


def test_a_table_must_fit_the_device_and_each_slot():
    device = two_chunk_device()
    job = [Job(0, 0.0, "a", 1.0)]

    def assign(*slots):
        return Simulator([device], Script({0.0: [Assign("s", slots)]})).run(job)

    with pytest.raises(PolicyError, match="not enough memory on the device"):
        assign(Slot("0", 4, None, frozenset({"a", "b"})))
    with pytest.raises(PolicyError, match="not enough memory on the device"):
        assign(Slot("0", 2, 6.0, frozenset({"a"})), Slot("1", 2, 6.0, frozenset()))
    with pytest.raises(PolicyError, match="not enough memory in slot"):
        assign(Slot("0", 4, 5.0, frozenset({"a"})))
    with pytest.raises(PolicyError, match="in two slots"):
        assign(Slot("0", 2, None, frozenset({"a"})), Slot("1", 2, None, frozenset({"a"})))
    with pytest.raises(PolicyError, match="cannot run"):
        assign(Slot("0", 4, None, frozenset({"z"})))


def two_slot_device(**kwargs):
    return ServerSpec(
        "s", {"a": 1.0, "b": 1.0}, max_concurrency=4, speed_factor=lambda n: 1.0 / n, **kwargs
    )


TWO_SLOTS = {"s": [Slot("left", 1, None, frozenset({"a"})), Slot("right", 3, None, frozenset({"b"}))]}


def test_each_slot_takes_only_as_many_jobs_as_the_table_gives_it():
    jobs = [Job(0, 0.0, "a", 1.0), Job(1, 0.0, "a", 1.0), Job(2, 0.0, "x", 1.0, chunk="b")]
    result = Simulator([two_slot_device()], Composed(Fixed(TWO_SLOTS), OldestFirst())).run(jobs)
    starts = [r.start for r in result.records]
    assert starts[0] == 0.0 and starts[2] == 0.0
    assert starts[1] > 0.0  # the second job on a waited for the one seat in its slot


def test_slots_slow_each_other_unless_the_device_keeps_them_apart():
    jobs = [Job(0, 0.0, "a", 2.0), Job(1, 0.0, "x", 2.0, chunk="b")]

    def finishes(device, table=TWO_SLOTS):
        result = Simulator([device], Composed(Fixed(table), OldestFirst())).run(jobs)
        return [r.finish for r in result.records]

    apart = two_slot_device(sharing=isolated(lambda n: 1.0 / n))
    assert finishes(two_slot_device()) == pytest.approx([4.0, 4.0])
    assert finishes(apart) == pytest.approx([2.0, 2.0])
    # Kept apart means apart from other slots: two chunks in one slot still share.
    one_slot = {"s": [Slot("only", 4, None, frozenset({"a", "b"}))]}
    assert finishes(apart, one_slot) == pytest.approx([4.0, 4.0])


def test_a_slot_cannot_be_shrunk_below_what_it_is_running():
    script = Script(
        {
            0.0: [Start(0, "s"), Start(1, "s")],
            1.0: [Assign("s", (Slot("0", 1, None, frozenset({"a"})),))],
        }
    )
    jobs = [Job(0, 0.0, "a", 5.0), Job(1, 0.0, "a", 5.0)]
    with pytest.raises(PolicyError, match="already runs more"):
        Simulator([two_chunk_device()], script).run(jobs)


def test_a_placement_naming_a_device_that_is_not_there_is_an_error():
    class Elsewhere:
        def place(self, view):
            return {"nowhere": [Slot("0", 1)]}

    with pytest.raises(PolicyError, match="not there"):
        Simulator([two_chunk_device()], Composed(Elsewhere(), OldestFirst())).run([Job(0, 0.0, "a", 1.0)])
