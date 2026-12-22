"""Several models over the same devices: who holds which rows of a device's table.

A device has one table, and assigning it replaces all of it. When more than
one model is served, each is planned, surveyed and laid out by itself, as if
it had the devices alone, through a ``Share`` of each device: the share's
table is that model's rows only, assigning through it leaves the other
models' rows where they are, and the room it reports is what is left once
the others have what was planned for them.

"What was planned" and not "what is loaded": a model's plan counts what its
jobs will remember at full context, which is not in memory until the jobs
come, and a chunk may still be loading. So every model's planned bytes per
device are kept here, and the others see the device without them.

Models take room in the order they were first laid out. One that comes
later gets what is left; none takes room back from another.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence

from .contract import Slot


class Book:
    def __init__(self) -> None:
        self.lock = threading.RLock()  # over what is recorded here; never held while a device is asked anything
        self._changing: dict[str, threading.Lock] = {}  # device -> held while its table is on the way to it (``changing``)
        self._order: list[str] = []
        self._rows: dict[str, dict[str, tuple[Slot, ...]]] = {}  # device -> model -> its rows
        self._planned: dict[str, dict[str, int]] = {}  # model -> device -> bytes its layout counts on
        self._lines: dict[str, frozenset[str]] = {}  # model -> the devices of its main line

    def share(self, name: str, agent, model: str) -> Share:
        """This model's part of a device."""
        with self.lock:
            if model not in self._order:
                self._order.append(model)
        return Share(agent, name, model, self)

    @contextlib.contextmanager
    def changing(self, name: str) -> Iterator[Callable[[], bool]]:
        """Held while one device is given its table. A change sends the device its whole table, so two changes of
        one device go one after the other, each with what the one before recorded. Changes of other devices, and
        everything read here, do not wait for it: a device given a large model takes minutes to answer, and one
        that ended on the way may not answer at all.

        Nor does what comes back under a name wait for a table still on its way to the one that went: ``forget``
        begins the device's turns anew. What is given is whether the turn taken is still the device's: a change
        that fails after the device was forgotten takes nothing back, since what is recorded now is of what came
        since. (Should the same process come back while a table is still on its way to it, the two reach it in the
        order they were sent on their connections, which is not held here: the device may then hold rows that
        nothing records until it is next given a table. Waiting for the first would keep the front from looking at
        any device for as long as that one does not answer.)"""
        while True:
            with self.lock:
                turn = self._changing.setdefault(name, threading.Lock())

            def still() -> bool:
                with self.lock:
                    return self._changing.get(name) is turn

            with turn:
                if still():  # else: it was forgotten while this one waited; the turns begun since are taken
                    yield still
                    return

    def forget(self, name: str) -> None:
        """A device has gone, or come back as another process: nothing is recorded as being on it."""
        with self.lock:
            self._rows.pop(name, None)
            for planned in self._planned.values():
                planned.pop(name, None)
            self._changing.pop(name, None)  # a table still on its way to it is not waited for by what comes back

    def bring_in_line(self, name: str, agent) -> None:
        """Give a device the table recorded for it here, whatever it holds. A device that was given up and comes
        back as the same process (it was frozen, or cut off for a while) still holds the rows it had, which
        nothing here records any more: they would count as nobody's, and as room that is not there."""
        with self.changing(name):
            agent.assign(self.whole_table(name))

    def laid_out(self, model: str, planned: Mapping[str, int], line: Collection[str]) -> None:
        """A model's layout stands: the bytes it counts on per device, and the devices of its main line."""
        with self.lock:
            self._planned[model], self._lines[model] = dict(planned), frozenset(line)

    def not_served(self, model: str) -> None:
        with self.lock:
            self._planned.pop(model, None)
            self._lines.pop(model, None)

    def lines_of_others(self, model: str) -> frozenset[str]:
        """Devices on the main line of another model: they are not to help or guess for this one."""
        with self.lock:
            return frozenset(name for other, line in self._lines.items() if other != model for name in line)

    def rows(self, name: str, model: str) -> tuple[Slot, ...]:
        with self.lock:
            return self._rows.get(name, {}).get(model, ())

    def whole_table(self, name: str) -> list[Slot]:
        with self.lock:
            held = self._rows.get(name, {})
            return [slot for model in self._order for slot in held.get(model, ())]

    def kept_for_others(self, name: str, model: str, loaded: Mapping) -> int:
        """Bytes of this device that other models' layouts count on and that are not in memory yet."""
        with self.lock:
            kept = 0
            for other, planned in self._planned.items():
                if other == model or name not in planned:
                    continue
                theirs = {ref for slot in self._rows.get(name, {}).get(other, ()) for ref in slot.chunks}
                kept += max(planned[name] - sum(size for ref, size in loaded.items() if ref in theirs), 0)
            return kept


class Share:
    """One model's part of a device. Everything not about the table or the
    room goes to the device as it is."""

    def __init__(self, agent, name: str, model: str, book: Book) -> None:
        self._agent, self.name, self._model, self._book = agent, name, model, book

    @property
    def table(self) -> tuple[Slot, ...]:
        self._agent.table  # the device is asked all the same: this is also how one finds out that it has gone
        return self._book.rows(self.name, self._model)

    def assign(self, slots: Sequence[Slot]) -> None:
        book = self._book
        while True:
            with book.changing(self.name) as still:
                with book.lock:
                    if not still():  # forgotten as this turn came: its rows would be recorded as of what comes back
                        continue
                    before = book.rows(self.name, self._model)
                    book._rows.setdefault(self.name, {})[self._model] = tuple(slots)
                    whole = book.whole_table(self.name)
                try:
                    self._agent.assign(whole)
                except BaseException:
                    with book.lock:
                        if still():  # not forgotten meanwhile (it went): then nothing of this is on what is there now
                            book._rows.setdefault(self.name, {})[self._model] = before
                    raise
                return

    def live(self) -> dict:
        real = self._agent.live()
        mine = {ref for slot in self._book.rows(self.name, self._model) for ref in slot.chunks}
        kept = self._book.kept_for_others(self.name, self._model, real["loaded"])
        own = real.get("device_room_bytes")  # all the device holds: what other models hold or count on is not this one's
        theirs = sum(size for ref, size in real["loaded"].items() if ref not in mine)
        return {**real, "loaded": {ref: size for ref, size in real["loaded"].items() if ref in mine},
                "free_memory_bytes": real["free_memory_bytes"] - kept,
                "device_room_bytes": None if own is None else own - theirs - kept,
                # (and where the device says what that figure is made of, this is a part of it: or the figure fell
                # as another model warmed, and none of the parts it named had grown)
                **({"device_room_parts": {**real["device_room_parts"], "other_models": theirs + kept}} if real.get("device_room_parts") else {}),
                # each length's room, less what the other models hold or count on, as the room for any length is
                "device_room_by_context": {weights: {length: room - theirs - kept for length, room in said.items()}
                                           for weights, said in (real.get("device_room_by_context") or {}).items()} or None}

    def __getattr__(self, attribute):
        return getattr(self._agent, attribute)
