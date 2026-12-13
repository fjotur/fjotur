"""Jobs that ask for their next step at about the same time are answered by one pass.

Each job writing on a chunk asks for its next token when its reader has taken the last one. The first to ask
leads the next pass: it waits until every job of the pass before has asked again (or a short while, for those
whose readers are slow: they simply miss the pass), then has all that have asked computed together and hands
each its answer. One pass of a chunk at a time, so that a pass still being computed is not taken for jobs that
have stopped asking.

What computes is given: ``compute(key, wants)`` takes what each job asked with and gives, for each, its answer
or the error that is its own. Nothing here knows what a pass is made of.
"""

from __future__ import annotations

import threading
from collections import Counter
from concurrent.futures import Future


class Gathering:
    def __init__(self, compute, wait_seconds: float = 0.05) -> None:
        self._compute, self._wait = compute, wait_seconds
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
            self._pass(key)
        return answer.result()

    def _pass(self, key) -> None:
        with self._turns[key]:
            with self._asked:
                wants = self._wants[key]
                self._asked.wait_for(lambda: (self._expected.get(key, set()) & self._open.get(key, set())) <= wants.keys(), self._wait)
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
