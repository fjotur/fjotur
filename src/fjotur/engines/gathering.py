"""Jobs that ask for their next step at about the same time are answered by one pass.

Each job writing on a chunk asks for its next token when its reader has taken the last one. The first to ask
leads the next pass: it waits until every job of the pass before has asked again, then has all that have asked
computed together and hands each its answer. One pass of a chunk at a time, so that a pass still being computed
is not taken for jobs that have stopped asking.

The jobs of a pass ask again one after another, a fraction of a millisecond apart, as their threads wake: the
more jobs, and the busier the machine, the longer until the last has (measured with 32 jobs: 2 to 3 ms, 5 to 13
on a busy machine). A job whose reader is slow asks much later than that, and waiting for it holds every other
job to its pace: where one reader of four took 17 ms, a wait of up to 50 ms left the other three a third of
their tokens a second. So the leader waits for as long as jobs keep asking, and no longer: once none has asked
for ``quiet_seconds``, those still missing miss the pass. They are in the next one they ask in time for, and not
waited for again until they have been in one.

What computes is given: ``compute(key, wants)`` takes what each job asked with and gives, for each, its answer
or the error that is its own. Nothing here knows what a pass is made of. Where a pass is carried out is given
too: ``carry(key, a_pass)`` has it done, the wait for its jobs included; not said, the job that leads does it in
its own thread. (An engine whose chunks are each computed by one thread of their own hands it to that thread:
done by the leader, every pass would cost two more turns from thread to thread.)
"""

from __future__ import annotations

import threading
from collections import Counter
from concurrent.futures import Future


class Gathering:
    def __init__(self, compute, quiet_seconds: float = 0.002, carry=None) -> None:
        self._compute, self._quiet = compute, quiet_seconds
        self._carry = carry if carry is not None else (lambda key, a_pass: a_pass())
        self._asked = threading.Condition()
        self._wants: dict = {}  # key -> job -> (what it asked with, where its answer goes)
        self._open: dict = {}  # key -> jobs that are writing
        self._expected: dict = {}  # key -> jobs of the pass before
        self._led: set = set()  # keys whose next pass has a leader already
        self._turns: dict = {}  # key -> one pass at a time
        self.pass_sizes: Counter[int] = Counter()  # how many jobs a pass served -> passes

    def open(self, key, job) -> None:
        with self._asked:
            self._open.setdefault(key, set()).add(job)
            self._turns.setdefault(key, threading.Lock())

    def close(self, key, job) -> None:
        with self._asked:
            self._open.get(key, set()).discard(job)
            self._asked.notify_all()  # a pass waiting for this job need not wait any more

    def ask(self, key, job, want):
        """The job's answer, from a pass it may share with others."""
        answer: Future = Future()
        with self._asked:
            self._wants.setdefault(key, {})[job] = (want, answer)
            self._asked.notify_all()
            leads = key not in self._led
            if leads:
                self._led.add(key)
        if leads:
            self._carry(key, lambda: self._pass(key))
        return answer.result()

    def _pass(self, key) -> None:
        with self._turns[key]:
            with self._asked:
                wants = self._wants[key]

                def missing() -> set:  # jobs of the pass before that are still writing and have not asked again
                    return (self._expected.get(key, set()) & self._open.get(key, set())) - wants.keys()

                while missing():  # for as long as jobs keep asking
                    asked = len(wants)
                    if not self._asked.wait_for(lambda asked=asked: len(wants) > asked or not missing(), self._quiet):
                        break
                self._wants[key] = {}
                self._led.discard(key)
                self._expected[key] = set(wants)
            try:
                answers = self._compute(key, {job: want for job, (want, _) in wants.items()})
            except BaseException as error:  # the pass's own failure is every job's
                answers = dict.fromkeys(wants, error)
            self.pass_sizes[len(wants)] += 1
            for job, (_, answer) in wants.items():
                given = answers[job]
                if isinstance(given, BaseException):
                    answer.set_exception(given)
                else:
                    answer.set_result(given)
