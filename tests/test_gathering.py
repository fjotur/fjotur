"""Jobs that ask at about the same time share a pass; a job that is late is not waited for."""
import threading
import time

import pytest

from fjotur.engines.gathering import Gathering

LONG = 30.0  # a wait no test lasts as long as: whoever waits it is waiting for an ask, not for time
QUIET = 1.0  # a wait that is meant to run out: long beside how late a thread may be on a machine with much else to do


class Passes:
    """What computes: keeps which jobs each pass served, and answers each with what it asked with, doubled."""

    def __init__(self):
        self.served, self.began = [], []

    def __call__(self, key, wants):
        self.began.append(time.perf_counter())
        self.served.append(set(wants))
        return {job: self.answer(job, want) for job, want in wants.items()}

    def answer(self, job, want):
        return 2 * want


def asking(gathering, job, want, key="chunk"):
    """A thread in which the job asks once: joined, it gives the answer (or raises what the job was answered with)."""
    told = {}

    def ask():
        try:
            told["answer"] = gathering.ask(key, job, want)
        except BaseException as error:
            told["error"] = error

    thread = threading.Thread(target=ask)
    thread.start()

    def answer():
        thread.join(10)
        assert not thread.is_alive(), f"{job} was not answered"
        if "error" in told:
            raise told["error"]
        return told["answer"]

    return answer


def until(said, within=10.0):
    ends = time.perf_counter() + within
    while not said():
        assert time.perf_counter() < ends
        time.sleep(0.001)


def together(gathering, passes, jobs, key="chunk"):
    """One pass that served all of ``jobs``: opened, and expected by the pass their first leads."""
    for job in jobs:
        gathering.open(key, job)
    gathering._expected[key] = set(jobs)
    answers = [asking(gathering, job, at, key) for at, job in enumerate(jobs)]
    assert [answer() for answer in answers] == [2 * at for at in range(len(jobs))]
    assert passes.served[-1] == set(jobs)


def test_a_job_alone_is_answered_at_once_and_jobs_of_the_pass_before_are_waited_for():
    passes = Passes()
    gathering = Gathering(passes, quiet_seconds=LONG)
    gathering.open("chunk", "a")
    assert gathering.ask("chunk", "a", 3) == 6 and passes.served == [{"a"}]  # nobody was in a pass before: nobody is waited for
    together(gathering, passes, ["a", "b", "c"])
    # Each asks again when its reader has taken the token: the first to ask leads, and waits for the other two.
    first = asking(gathering, "b", 10)
    until(lambda: "chunk" in gathering._led)
    time.sleep(0.05)
    assert len(passes.served) == 2
    second, third = asking(gathering, "a", 20), asking(gathering, "c", 30)
    assert (first(), second(), third()) == (20, 40, 60) and passes.served[2:] == [{"a", "b", "c"}]
    assert gathering.pass_sizes == {1: 1, 3: 2}


def test_a_job_that_has_stopped_writing_is_not_waited_for():
    passes = Passes()
    gathering = Gathering(passes, quiet_seconds=LONG)
    together(gathering, passes, ["a", "b", "c"])
    first = asking(gathering, "a", 1)
    until(lambda: "chunk" in gathering._led)
    gathering.close("chunk", "c")  # its writing ended while the pass waited for it
    second = asking(gathering, "b", 2)
    assert (first(), second()) == (2, 4) and passes.served[-1] == {"a", "b"}


def test_a_job_whose_reader_is_slow_misses_the_pass_and_is_not_waited_for_again_until_it_has_been_in_one():
    passes = Passes()
    gathering = Gathering(passes, quiet_seconds=QUIET)
    together(gathering, passes, ["a", "b", "slow"])
    began = time.perf_counter()
    first, second = asking(gathering, "a", 1), asking(gathering, "b", 2)
    assert (first(), second()) == (2, 4) and passes.served[-1] == {"a", "b"}
    assert passes.began[-1] - began >= 0.9 * QUIET  # nobody asked for so long: the pass went without it
    # It was not in that pass, so the next does not wait for it: the two that were are all it waits for.
    began = time.perf_counter()
    first, second = asking(gathering, "a", 3), asking(gathering, "b", 4)
    assert (first(), second()) == (6, 8) and passes.served[-1] == {"a", "b"}
    assert passes.began[-1] - began < 0.5 * QUIET
    # When it asks, it is in the next pass, with whoever else has asked; and expected in the one after.
    late = asking(gathering, "slow", 5)
    assert late() == 10 and passes.served[-1] == {"slow"}
    assert gathering._expected["chunk"] == {"slow"}


def test_the_wait_is_for_as_long_as_jobs_keep_asking_not_for_so_long_in_all():
    """Many jobs ask again one after another: the last of them later than any wait that is short enough for a slow
    reader. Each that asks is a reason to wait for the next."""
    passes = Passes()
    gathering = Gathering(passes, quiet_seconds=QUIET)
    jobs = [f"job {at}" for at in range(8)]
    together(gathering, passes, jobs)
    began, answers = time.perf_counter(), []
    for at, job in enumerate(jobs):  # a fifth of the wait apart: the last asks later than the wait after the first, and is in the pass
        answers.append(asking(gathering, job, at))
        time.sleep(0.2 * QUIET)
    assert [answer() for answer in answers] == [2 * at for at in range(8)]
    assert passes.served[-1] == set(jobs) and passes.began[-1] - began >= 1.3 * QUIET


def test_an_error_that_is_a_jobs_own_is_its_own_and_a_pass_that_fails_fails_for_each():
    class Failing(Passes):
        def answer(self, job, want):
            return ValueError(f"{job} cannot go on") if want < 0 else 2 * want

    passes = Failing()
    gathering = Gathering(passes, quiet_seconds=LONG)
    for job in ("a", "b"):
        gathering.open("chunk", job)
    gathering._expected["chunk"] = {"a", "b"}
    good, bad = asking(gathering, "a", 1), asking(gathering, "b", -1)
    assert good() == 2
    with pytest.raises(ValueError, match="b cannot go on"):
        bad()

    def broken(key, wants):
        raise RuntimeError("no pass")

    gathering = Gathering(broken, quiet_seconds=LONG)
    for job in ("a", "b"):
        gathering.open("chunk", job)
    gathering._expected["chunk"] = {"a", "b"}
    for answer in [asking(gathering, "a", 1), asking(gathering, "b", 2)]:
        with pytest.raises(RuntimeError, match="no pass"):
            answer()
    gathering.close("chunk", "b")
    with pytest.raises(RuntimeError, match="no pass"):  # and the chunk's next pass is led as any other
        gathering.ask("chunk", "a", 1)


def test_a_pass_is_carried_out_where_the_gathering_is_told():
    """An engine that computes each chunk in a thread of its own has the whole pass done there, its wait included:
    the job that leads only waits for its answer, as the others do."""
    passes, done_in, handed = Passes(), [], []

    def in_a_thread_of_its_own(key, a_pass):
        def there():
            done_in.append(threading.current_thread().name)
            a_pass()

        handed.append(key)
        threading.Thread(target=there, name=f"the thread of {key}").start()

    gathering = Gathering(passes, quiet_seconds=LONG, carry=in_a_thread_of_its_own)
    together(gathering, passes, ["a", "b"])
    assert handed == ["chunk"] and done_in == ["the thread of chunk"]
    first = asking(gathering, "a", 5)
    until(lambda: len(handed) == 2)  # handed on, and waiting there for b: the leader's own thread is not what waits
    second = asking(gathering, "b", 6)
    assert (first(), second()) == (10, 12) and passes.served[-1] == {"a", "b"} and len(handed) == 2


def test_chunks_are_gathered_apart():
    passes = Passes()
    gathering = Gathering(passes, quiet_seconds=LONG)
    together(gathering, passes, ["a", "b"], key="one")
    gathering.open("other", "a")
    waiting = asking(gathering, "a", 1, key="one")  # waits for b, of its own chunk
    until(lambda: "one" in gathering._led)
    assert gathering.ask("other", "a", 7) == 14  # another chunk's pass does not wait for it
    last = asking(gathering, "b", 2, key="one")
    assert (waiting(), last()) == (2, 4)
