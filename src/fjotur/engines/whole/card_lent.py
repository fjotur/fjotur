"""Layers that are the processor's, computed on a card for the passes long enough to gain by it.

A card whose own memory cannot hold all of a model holds some of its layers for good; the rest are the
processor's. A long text is read far faster on the card than by the processor, so for such a pass the processor's
layers are lent to the card one after another: a few places are kept on the card, each the tensors of one layer, and
a layer is written into the place of its shapes just before the pass goes through it (layers of the same shapes take
turns in one place). The layer goes through the card's core as itself, with its own whole numbers, on those tensors.
Between lent layers the stream stays on the card. What each layer remembers of the pass is brought back to the
processor's job, which remembers it as if it had computed the pass: a short pass after it (a token written) is the
processor's again, with nothing moved to the card.

The numbers are the processor's own, to the bit, or the layers are not lent: every lent layer is passed once as
this is made, on a stream at its limits, each way the stream can come to it, and set against the processor's.

What is on the card for it: the places (as many as the lent layers have different shapes), and while a pass is
read, one layer's memory of the job and the room its pass works in. No pass of a lent layer is kept to be played
again: one of every layer would hold more than the layers do.
"""

from __future__ import annotations

import collections
import concurrent.futures
import re
import threading

import numpy as np


def tensors_of(held, is_tensor, where: str = "kept"):
    """Every tensor of what a card's core holds of a layer, with where in it each lies."""
    if is_tensor(held):
        yield where, held
    elif isinstance(held, dict):
        for key, value in held.items():
            yield from tensors_of(value, is_tensor, f"{where}.{key}")
    elif isinstance(held, (list, tuple)):
        for n, value in enumerate(held):
            yield from tensors_of(value, is_tensor, f"{where}[{n}]")


def with_tensors(held, there, is_tensor, where: str = "kept"):
    """What a card's core holds of a layer, its tensors those of ``there`` (by where each lies), all else its own."""
    if is_tensor(held):
        return there[where]
    if isinstance(held, dict):
        return {key: with_tensors(value, there, is_tensor, f"{where}.{key}") for key, value in held.items()}
    if isinstance(held, (list, tuple)):
        return type(held)(with_tensors(value, there, is_tensor, f"{where}[{n}]") for n, value in enumerate(held))
    return held


class Copies:
    """Where the lent layers' numbers are while they are not on the card: each layer's tensors, as the card's core
    lays them out, copied once into the machine's ordinary memory (which the system may page out, as it may a
    mapped file's). ``fill`` writes a layer's into the tensors a place is sent from."""

    def __init__(self) -> None:
        self._kept: dict = {}

    def keep(self, number: int, tensors: dict) -> None:
        self._kept[number] = {where: each.detach().cpu().clone() for where, each in tensors.items()}

    def fill(self, number: int, into: dict) -> None:
        for where, each in self._kept[number].items():
            into[where].copy_(each)

    @property
    def nbytes(self) -> int:
        return sum(each.numel() * each.element_size() for one in self._kept.values() for each in one.values())


class FromFile(Copies):
    """The same, with no copy kept of what the model's file already holds: a tensor that is, byte for byte, arrays of
    the file one after another (a layer's experts, as a card's core joins them, are most of a layer) is kept as
    which arrays those are, and a place is filled from the file's own pages each time. Mapped, those pages are the
    file's and not this process's: the system keeps them while it has room and reads them again when it has not.
    What a card's core made of the file's numbers by some step is kept as ``Copies`` keeps it.

    ``arrays``: the model's numbers by name, as they lie in its file (mapped, for the above to hold). ``threads``:
    how many fill a place at once. Tensors of fewer than ``least`` bytes are copied: not worth the looking."""

    def __init__(self, arrays, threads: int = 4, least: int = 1 << 20) -> None:
        super().__init__()
        self._arrays, self._least = arrays, least
        self._of_file: dict = {}
        self._filling = concurrent.futures.ThreadPoolExecutor(threads)
        self.from_file = 0  # bytes of the lent layers' tensors that are the file's own

    def _one_after_another(self, number: int) -> dict:
        """The arrays of layer ``number`` that could lie one after another in a tensor, by how many bytes they
        make together: each array alone, and those that differ only in which expert they are of, in the experts'
        order."""
        named = [name for name in self._arrays.keys() if name.startswith(f"{number}.")]
        runs = [[name] for name in named]
        of_experts = collections.defaultdict(list)
        for name in named:
            found = re.fullmatch(rf"({number}\.(?:.*\.)?e)(\d+)(\..+)", name)
            if found:
                of_experts[found.group(1), found.group(3)].append((int(found.group(2)), name))
        runs += [[name for _, name in sorted(several)] for several in of_experts.values() if len(several) > 1]
        by_size = collections.defaultdict(list)
        for names in runs:
            pieces = [np.asarray(self._arrays[name]) for name in names]
            if all(piece.flags.c_contiguous for piece in pieces):
                by_size[sum(piece.nbytes for piece in pieces)].append(pieces)
        return by_size

    def keep(self, number: int, tensors: dict) -> None:
        by_size, kept, of_file = self._one_after_another(number), {}, {}
        for where, each in tensors.items():
            mine = np.ascontiguousarray(each.detach().cpu().numpy())
            flat = mine.reshape(-1).view(np.uint8)
            for pieces in by_size.get(mine.nbytes, ()) if mine.nbytes >= self._least else ():
                at, same = 0, True
                for piece in pieces:
                    same = same and np.array_equal(flat[at:at + piece.nbytes], piece.reshape(-1).view(np.uint8))
                    at += piece.nbytes
                if same:
                    of_file[where] = pieces
                    self.from_file += mine.nbytes
                    break
            else:
                kept[where] = each.detach().cpu().clone()
        self._kept[number], self._of_file[number] = kept, of_file

    def fill(self, number: int, into: dict) -> None:
        def written(flat, pieces):
            at = 0
            for piece in pieces:
                flat[at:at + piece.nbytes] = piece.reshape(-1).view(np.uint8)
                at += piece.nbytes

        filling = [self._filling.submit(written, into[where].numpy().reshape(-1).view(np.uint8), pieces) for where, pieces in self._of_file[number].items()]
        super().fill(number, into)
        for one in filling:
            one.result()


class _Place:
    """A layer's tensors on the card, written over by each layer of those shapes in its turn. ``sent_from``: as many
    in the machine's memory (pinned where the card is one), which a layer is copied into and sent from.
    ``lies``: the layer whose numbers are in the place now (None: none whole)."""

    def __init__(self, tensors: dict, sent_from: dict, lies: int) -> None:
        self.tensors, self.sent_from, self.lies = tensors, sent_from, lies

    @property
    def nbytes(self) -> int:
        return sum(each.numel() * each.element_size() for each in self.tensors.values())


class Lent:
    """Layers ``first`` up to ``last`` of a model, the processor's (``own``, as ``forward.Whole`` has them), with the
    passes of ``least`` positions or more computed on a card: by ``lender``, the same model as a card's core opened
    it, none of these layers held there yet and no pass of it kept. To whoever passes jobs through a part of a model
    it is ``own``: its jobs are ``own``'s, and all but ``part`` is ``own``'s.

    ``copies``: what keeps the lent layers' numbers while they are not on the card (``Copies``, or anything with its
    ``keep`` and ``fill``). ``went``: how many passes went each way, and why one that could have gone by the card did
    not (whoever measures reads it: a pass that fell back to the processor gives the same numbers, slower).

    Raises ``ValueError`` for layers that cannot be lent (a layer a table is read before: its rows are found by the
    tokens), ``MemoryError`` where the card has no room for the places, and ``RuntimeError`` where a lent layer does
    not give the processor's numbers on this card."""

    def __init__(self, own, lender, first: int, last: int, least: int, copies) -> None:
        if not 0 <= first < last <= own.layers or lender.layers != own.layers or lender.stream_width != own.stream_width:
            raise ValueError(f"no such layers to lend of a model of {own.layers} layers: {first} to {last}")
        if least < 1:
            raise ValueError("a pass is lent from some number of positions on: at least one")
        reads = getattr(own, "table_before", None)
        if reads is not None and first <= reads[0] < last:
            raise ValueError(f"layer {reads[0]} is the one a table is read before: its rows are found by the tokens, and it is not lent")
        self.own, self.lender, self.first, self.last, self.least, self.copies = own, lender, first, last, least, copies
        self.went: collections.Counter = collections.Counter()
        self.last_refused = None  # what the card said when it last had no room for a pass
        self._one_at_a_time = threading.Lock()  # the places are one job's while its pass goes through them
        self._place: dict = {}
        self._lay_out()
        self._check()

    def __getattr__(self, name):  # (all that is not said here is the processor's)
        if name == "own":  # (not made yet: nothing to ask)
            raise AttributeError(name)
        return getattr(self.own, name)

    # -- the places

    def _lay_out(self) -> None:
        """Every lent layer held on the card once, its tensors copied for later; the first of each shapes stays as
        the place of those shapes, the others give their room back and are known to the card's core as lying there."""
        lender, t = self.lender, self.lender.card.t
        # A card's tensors are in the card's memory. A core computing in the machine's own may hold the very arrays
        # the model was opened from, which the processor's layers read too: a place there is a copy of its own.
        on_a_card = lender.card.device.type != "cpu"
        places, known = {}, {}
        for number in range(self.first, self.last):
            lender.hold(number)
            here = dict(tensors_of(lender.kept[number], t.is_tensor))
            self.copies.keep(number, here)
            shapes = tuple((where, tuple(each.shape), str(each.dtype)) for where, each in here.items())
            if shapes in places:
                held = lender.kept[number]
                lender.let_go(number)
                known[number] = with_tensors(held, places[shapes].tensors, t.is_tensor)
                del held, here
            else:
                sent_from = {where: t.empty(each.shape, dtype=each.dtype) for where, each in here.items()}
                if not on_a_card:
                    here = {where: each.clone() for where, each in here.items()}
                places[shapes] = _Place(here, {where: each.pin_memory() for where, each in sent_from.items()} if on_a_card else sent_from, number)
                known[number] = lender.kept[number] if on_a_card else with_tensors(lender.kept[number], here, t.is_tensor)
            self._place[number] = places[shapes]
        for number, held in known.items():  # each by its own whole numbers, on its place's tensors
            lender.kept[number] = held
        self.places = tuple(places.values())

    def _lie(self, number: int) -> None:
        """Layer ``number``'s numbers in its place. The card is waited for first: the layer before may still be
        read there by a pass the card has not finished."""
        place = self._place[number]
        if place.lies == number:
            return
        self.copies.fill(number, place.sent_from)  # (in the machine's memory: the card may go on meanwhile)
        self.lender.card.maker.wait()
        place.lies = None
        for where, each in place.sent_from.items():
            place.tensors[where].copy_(each)
        place.lies = number
        self.went["layers written into their places"] += 1

    # -- a pass

    def _one_layer(self, number: int, stream, room: int, read: int, before=None):
        """``stream`` through layer ``number`` on the card, after ``read`` positions of which the layer remembers
        ``before`` (as a job's ``layer`` gives it): the stream it leaves, on the card, and what it remembers then."""
        self._lie(number)
        memory = self.lender.job(room, number, number + 1, False, False)
        try:
            if read:
                memory.put(number, *before, read)
                memory.stands_at(read)
            stream = self.lender.part(memory, hidden=stream, stays=True)
            return stream, memory.layer(number)  # (brought to the machine's memory: the card has done the layer by then)
        finally:
            memory.forget()

    def _on_the_card(self, job, hidden):
        """The pass through every lent layer on the card. Nothing of ``job`` is changed here: what the layers
        remember after it is given beside the stream, for the job to take once all of them have gone through."""
        t, device = self.lender.card.t, self.lender.card.device
        read, stream, remembered = job.read, hidden, []
        for number in range(self.first, self.last):
            stream, kept = self._one_layer(number, stream, job.room, read, job.layer(number) if read else None)
            if not (t.is_tensor(stream) and stream.dtype == t.int32 and stream.device.type == device.type):
                raise RuntimeError(f"the stream layer {number} left is not 32-bit whole numbers on the card")
            remembered.append((number, kept))
        return np.ascontiguousarray(stream.cpu().numpy(), dtype=np.int32), remembered

    def part(self, job, tokens=None, hidden=None, **how):
        """One pass of ``job`` (a job of ``own``'s for these layers) through them, as ``forward.Whole.part``: by the
        card where it is of ``least`` positions or more, the processor's otherwise, the same numbers either way."""
        lends = (tokens is None and hidden is not None and len(hidden) >= self.least and (job.first, job.last) == (self.first, self.last)
                 and not how.get("to_take_back") and not how.get("left") and job.read + len(hidden) <= job.room)
        if not lends:
            self.went["by the processor"] += 1
            return self.own.part(job, tokens=tokens, hidden=hidden, **how)
        with self._one_at_a_time:
            try:
                stream, remembered = self._on_the_card(job, hidden)
            except MemoryError as error:  # the card has no room for it now: nothing of the job was touched, and the processor reads it
                self.went["by the processor, the card having no room"] += 1
                self.last_refused = str(error)
                return self.own.part(job, tokens=tokens, hidden=hidden, **how)
            read = job.read + len(hidden)
            for number, kept in remembered:
                job.put(number, *kept, read)
            job.stands_at(read)
            self.went["by the card"] += 1
            return stream

    # -- that the numbers are the processor's

    def _check(self) -> None:
        """Every lent layer once: written into its place, it lies there number for number as it is kept; and on a
        stream at its limits and in between, a few positions and then a few more after them, the processor, the
        card with the stream given from the machine's memory, and the card with the stream given where it lies on
        the card (32-bit numbers) all leave the same stream and remember the same. (A few positions go through a
        few of a layer's experts: that the others' numbers are theirs is what the first of the two says.)"""
        own, lender, t = self.own, self.lender, self.lender.card.t
        most, width = lender.most, own.stream_width
        drawn = np.random.default_rng(11)
        rows = np.stack([np.full(width, most), np.full(width, -most), np.zeros(width, dtype=np.int64), drawn.integers(-most, most + 1, width),
                         np.where(np.arange(width) % 2 == 0, most, -most), drawn.integers(-most, most + 1, width) // 4096, drawn.integers(-most, most + 1, width)]).astype(np.int64)
        halves = (rows[:4], rows[4:])
        room = len(rows)
        for number in range(self.first, self.last):
            self._lie(number)
            place = self._place[number]
            kept_as = {where: t.empty(each.shape, dtype=each.dtype) for where, each in place.sent_from.items()}
            self.copies.fill(number, kept_as)
            if not all(t.equal(place.tensors[where].cpu(), each) for where, each in kept_as.items()):
                raise RuntimeError(f"layer {number} does not lie in its place on this card as its numbers are kept")
            del kept_as
            theirs = own.job(room, number, number + 1, False, False)
            read, before = 0, None
            for part in halves:
                want = np.asarray(own.part(theirs, hidden=part))
                want_kept = [np.array(numbers) for numbers in theirs.layer(number)]  # (copied: the job goes on, and what it gave may be its own memory)
                for on_the_card in (False, True):
                    given = t.from_numpy(part.astype(np.int32)).to(lender.card.device) if on_the_card else part
                    got, kept = self._one_layer(number, given, room, read, before)
                    same = np.array_equal(got.cpu().numpy(), want) and len(kept) == len(want_kept) and all(
                        np.asarray(one).dtype == np.asarray(other).dtype and np.array_equal(one, other) for one, other in zip(kept, want_kept))
                    if not same:
                        raise RuntimeError(f"on this card layer {number}, lent, does not give what the processor gives "
                                           f"(the stream given {'where it lies on the card' if on_the_card else 'from the memory of the machine'})")
                read, before = read + len(part), want_kept
        self.went.clear()
