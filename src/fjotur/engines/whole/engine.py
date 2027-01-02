"""The whole-number model as an engine of the pool.

Every number is a whole number and every step is the reference's own, so two devices that hold the same model
file compute the same thing bit for bit, whatever their processors: a model cut between them gives what the
whole one gives, a job handed over goes on exactly where it stood, and one device can check another's answer
by computing it again.

Jobs writing on a whole model may share their passes (``generate(shared=True)``): those that ask for their next
token at about the same time are computed in one pass (a card does it, and so does a processor). What a job is
given does not depend on what it shares a pass with: it is what it would be given alone, to the bit, so an
answer written in shared passes is checked by another device like any other.

A token is the best-scoring one (temperature 0), or, with a temperature and a seed, drawn by chance: by a number
that depends on the seed and the position alone, from weights made of the whole-number scores by whole numbers
(``chance``). So the token drawn is the same on every machine, in a pass of the job's own or one it shares, and
when another device reads the answer again.

What it does not do, and says so when asked: train.

What computes is a core, given when the engine is made: the processor's (``forward.Processor``, C code) or a
graphics card's (``card.Card``). The engine keeps the pool's side of things (which chunks are loaded, whose
jobs, what crosses to other devices, and in which form) and is the same over either; the cores give the same
whole numbers.

The model is named as the original one is (its tokenizer goes by that name); the file of whole numbers made
from it is found by ``locate``. Which file it is shows in ``numerics``: two engines computing from files with
the same contents say the same, and from different exports of one model they do not.
"""

from __future__ import annotations

import pathlib
import threading
import time
import warnings
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field

from ...contract import Allowed, Array, ChosenState, ChunkRef, JobState, LayerState, MatrixState, Output, Sampling, TableState
from ...engine import CannotTakeBack, EngineError, NoRoom, allowed_fit, last_fits, read_fits, taken_back_fits, tokens_fit, written_fits
from . import chance
from .drafts import Drafting, remembered
from ..gathering import Gathering
from ..guessing import Costs, FromItsLayer, FromTheText
from ..layout import pieces, same_weights
from .shifts import ARITHMETIC, MATRIX


def computed_as(holds: str) -> str:
    """What an engine says of a model besides its kind: what the model's file holds, and by which arithmetic it is
    computed. Two devices that say the same compute the same whole numbers; of two builds whose arithmetic
    differs, the same file is two things."""
    return f"{holds}; arithmetic {ARITHMETIC}"

# How the core lays out a head's matrix in a job's memory (``forward.Job``), as a state that crosses to another device
# says it. Changed with the core's layout, so that a state from a core that lays it out otherwise is refused rather than
# read in the wrong places (a matrix as wide in keys as in values has the same shape either way).
MATRIX_LAYOUT = "heads, values, keys"
# What goes with a matrix, as ``rounding.h`` keeps it: its share, of this (``all_of_it``), and how often it can have been halved (``coarsest``).
ALL_OF_A_MATRIX, MOST_HALVED = 1 << 31, 12
# The most a number of a matrix is either way (``matrix_limit``: what a position writes is cut off there), and the
# most one that entered the layer is (a product's sum is cut off at 16 bits, the same either way). So the least
# number 32 bits hold, and the least 16 bits hold, are in no state a core left; and the first is the one number of
# a matrix whose size 32 bits do not hold, which steps that take a size in 32 bits would not halve as the others do.
# Every other number of a matrix is brought within its room where the next position begins, by the same steps in
# every core, however coarse the matrix stands.
MATRIX_MOST, ENTERED_MOST = (1 << 31) - 1, (1 << 15) - 1

SCORES_AFTER_THE_POINT = 12  # a score is a whole number of 2^-12ths
GUESSING = (0, "entering", "table", "scores")  # the pieces of a layer for guessing, in the order they are held
SETS_KEPT = 16  # sets of allowed tokens kept as read (each the tokens' numbers: for a quarter of a million tokens, two megabytes)


def guessing_beside(numbers: pathlib.Path) -> pathlib.Path:
    """Where the layer a model carries for guessing at tokens to come is kept, in whole numbers
    (``reference/guessing_layer_spec.py`` writes it): next to the file of the model's."""
    return numbers.with_suffix(".guessing.npz")


def lengths_read(positions: int, first: int = 2048) -> list[int]:
    """The lengths of text a device's room is said for, of a model that reads ``positions`` at most: ``first``,
    twice that, and so on while the model reads so many; and last the most it reads, so that every length it reads
    has one no shorter."""
    lengths = []
    while first < positions:
        lengths.append(first)
        first *= 2
    return [*lengths, positions]


@dataclass
class _Model:
    """One file of whole numbers, opened; in memory only the pieces its ``users`` say."""

    path: pathlib.Path
    whole: object  # the core's model: pieces held, parts read
    arrays: object  # the opened file
    users: dict = field(default_factory=dict)  # piece -> how many loaded chunks need it
    # The layer the model carries for guessing at tokens to come, where its file lies beside the model's and the core
    # computes one: as the core opened it (its pieces held while a loaded chunk gives scores: ``drafting`` such
    # chunks), its opened file, and which model's numbers it says it was written for.
    layer: object = None
    layer_arrays: object = None
    layer_of: str = ""
    drafting: int = 0

    def close(self) -> None:
        self.without_layer()
        close = getattr(self.whole, "close", None)  # a model that has something of its own open
        if close is not None:
            close()
        self.arrays.close()

    def without_layer(self) -> None:
        if self.layer_arrays is not None:
            self.layer_arrays.close()
        self.layer = self.layer_arrays = None


@dataclass
class _Chunk:
    source: _Model
    pieces: list
    first: int
    last: int
    reads_tokens: bool
    gives_scores: bool
    layer: object = None  # the model's layer for guessing, where this chunk gives scores and the model has one here
    jobs: dict = field(default_factory=dict)  # job -> what the core remembers of it
    drafting: dict = field(default_factory=dict)  # job -> its guesses by that layer, kept in step with what it reads (``drafts.Drafting``)
    written: dict = field(default_factory=dict)  # job -> the tokens it has written, where penalties go by them (``chance.Written``)

    def keeping(self) -> list[int]:
        """Its layers that keep a matrix (``MatrixState``) rather than look back over every position: a job on them can
        be taken back whole or not at all, or, on a core that keeps what that takes (``stands_whole``), as far as
        the last positions of the pass it read last."""
        kinds = getattr(self.source.whole, "kinds", None)
        return [n for n in range(self.first, self.last) if kinds is not None and kinds[n] == MATRIX]

    def choosing(self) -> list[int]:
        """Its layers whose attention looks only at positions chosen for it, on a core that chooses: each keeps the
        groups' keys (``ChosenState``) beside its keys and values, and a job on them is taken back as one on layers
        that keep a matrix is (``keeping``)."""
        whole = self.source.whole
        kinds = getattr(whole, "kinds", None)
        if not getattr(whole, "chooses", None) or kinds is None:
            return []
        return [n for n in range(self.first, self.last) if kinds[n] != MATRIX]

    def last_only(self) -> list[int]:
        """Its layers that look at their last positions only, on a core whose jobs then keep those and a few more
        (not every position's keys and values): a job on them goes back as far as what is kept allows, which is at
        least the positions of a pass that the core gives back."""
        said = getattr(self.source.whole, "last_only", None)
        return said(self.first, self.last) if said is not None else []

    def keeps_last(self) -> dict[int, int]:
        """Those layers, each with the most positions a job keeps of it however long its text."""
        said = getattr(self.source.whole, "keeps_last", None)
        return said(self.first, self.last) if said is not None else {}

    def given_back(self) -> int | None:
        """How many of the last positions of a pass a job on it can be given back, the pass read for that: None,
        any number (every layer keeps each position's own); where a layer keeps something as it stands only, or
        its last positions only, as many as the core says it gives back (``gives_back``), which may be none."""
        stands_only = bool(self.keeping() or self.choosing() or WholeEngine._table_before(self) is not None)
        if not (stands_only or self.last_only()):
            return None
        return int(getattr(self.source.whole, "gives_back", 0)) if stands_only else self._kept_beyond()

    def _kept_beyond(self) -> int:
        """How many positions its layers that keep their last positions only keep beyond those they look at: what
        the core says (``kept_beyond``), or as many as it gives back of a pass."""
        whole = self.source.whole
        return int(getattr(whole, "kept_beyond", getattr(whole, "gives_back", 0)))

    def goes_back(self) -> int | None:
        """How many of the tokens it has read a job at rest on it can be taken back, from the furthest it has read:
        None, any number; 0 where a layer keeps something as it stands only (what such a layer gives back is of
        the pass just read); else what the layers that keep their last positions keep beyond those."""
        if self.keeping() or self.choosing() or WholeEngine._table_before(self) is not None:
            return 0
        return self._kept_beyond() if self.last_only() else None

    def stands_whole(self) -> bool:
        """Whether a job on it can only be taken back whole."""
        return self.given_back() == 0


class WholeEngine:
    chooses_within = True  # ``run`` takes ``allowed`` and chooses among those tokens (on every core)
    draws_narrowed = True  # a draw keeps to the best few tokens, to a share of the chance, and goes by penalties, where ``sampling`` says so
    def __init__(self, locate: Callable[[str], pathlib.Path], core, room: int = 2048, guesses=FromTheText(),
                 layer_at: Callable[[pathlib.Path], pathlib.Path] | None = guessing_beside) -> None:
        """``locate`` turns the name of a model into the file of whole numbers made from it. ``core``: what
        computes (``open(arrays)`` gives a model whose pieces it holds and whose parts it reads; ``close()``).
        A core may keep a model laid out for itself next to the file and open that; such a model says what the
        numbers it was laid out from hold (``holds``), and ``numerics`` says the same.
        ``room``: tokens a job can read at most (never more than the model's file has positions for), where the
        lanes it is placed on do not say (``place``).
        ``guesses``: what a job writing alone guesses its next tokens with, so that a pass may write several
        (``of(tokens, costs)`` gives the guessing for one text, whose ``offer`` says what to read and what that is
        expected to bring: see ``engines.guessing``); None: nothing is looked up in the text.
        ``layer_at``: where the layer a model carries for guessing at tokens to come is kept, given the file of the
        model's numbers. Where one lies there and the core computes such a layer (``core.guessing``), the chunk of
        that model that gives scores drafts (``guesses_itself``, ``run``'s ``draft``), and a job writing alone on
        it reads those guesses too; a file that is no such layer, or was written for other numbers than the
        model's, is said and not used. None: no model drafts."""
        self._locate, self._core, self._room, self._guesses = locate, core, room, guesses  # core.open(arrays, beside=the file) gives a model
        self._layer_at = layer_at
        self._one = threading.RLock()  # one call computes at a time (a call that is several steps holds it across them)
        self.lanes: dict[str, frozenset[ChunkRef]] = {}  # as last placed: lane -> its chunks
        self.rooms: dict[str, int] = {}  # as last placed: lane -> positions a job started there may fill at most
        self._chunks: dict[ChunkRef, _Chunk] = {}
        self._models: dict[tuple, _Model] = {}
        self._digests: dict[tuple, str] = {}  # (path, size, time written) -> what the file holds
        self._gathering = Gathering(self._write_together)
        self.pass_sizes = self._gathering.pass_sizes  # how many jobs asked together -> times
        self.together_sizes: Counter[int] = Counter()  # how many jobs were computed in one pass -> passes
        self.apart = 0  # times jobs that were to be computed in one pass were each computed alone instead
        self.halved = 0  # times a pass was computed as two smaller ones: the core had no memory for one that large
        # tokens a job writing with guesses has read past the last token its caller was given. Whoever else looks at
        # the job or changes it finds it as if it had been written a token at a time: they are taken back first.
        self._ahead: dict[tuple[ChunkRef, str], int] = {}
        # the sets of allowed tokens read last, by their bytes: a front says the same set again at every step of a string
        self._sets: dict[tuple[int, bytes], object] = {}
        self._pass_costs: dict[ChunkRef, Costs] = {}  # what passes of so many positions have taken, by what they were of
        self._layer_held: dict[ChunkRef, list[float]] = {}  # how often the guesses of a chunk's layer for guessing have held (``FromItsLayer``'s ``known``)
        # of jobs writing alone: "passes", "tokens" written, tokens "guessed", guesses that "held"; and of those, the
        # guesses "of_the_layer" a model carries for guessing, and "of_the_layer_held"
        self.guessed: Counter[str] = Counter()

    def close(self) -> None:
        with self._one:
            for model in self._models.values():
                model.close()
            self._chunks.clear()
            self._models.clear()
            self._core.close()

    # -- which model

    def _path(self, ref: ChunkRef) -> pathlib.Path:
        if ref.quantization or ref.compute_dtype:
            raise EngineError(f"{ref.weights}: this engine computes one thing from a model's file of whole numbers; "
                              f"it was asked for {ref.quantization or ref.compute_dtype!r}")
        if ref.version != "base":
            raise EngineError(f"{ref.weights}: version {ref.version} is not held here; this engine does not train")
        try:
            path = pathlib.Path(self._locate(ref.weights))
            path.stat()
        except OSError as error:
            raise EngineError(f"{ref.weights}: no file of whole numbers for it here ({error})") from None
        return path

    def _source(self, ref: ChunkRef) -> _Model:
        key = same_weights(ref)
        if key not in self._models:
            import numpy as np

            path = self._path(ref)
            arrays = np.load(path)
            try:
                whole = self._core.open(arrays, beside=path)
                # A model the core opened from a file of its own computes that file's numbers: what they hold is
                # what it says. If the file of numbers was read for it before and holds something else, the
                # core's file is of other numbers than the one this model is named by: not served.
                said, read = getattr(whole, "holds", ""), self._digests.get(self._seen(path))
                if said and read is not None and read != said:
                    whole.close()
                    warnings.warn(f"{ref.weights}: what the core keeps laid out for it was laid out from other numbers than {path.name} holds "
                                  f"({said}, not {read}): it is loaded from {path.name}", stacklevel=2)
                    whole = self._core.open(arrays, mapped_from=path)  # (not what lies laid out beside it; a table is still mapped from the file)
            except Exception as error:  # a file this core does not compute from, or cannot here
                arrays.close()
                raise EngineError(f"{ref.weights}: {error}") from None
            for what, why in getattr(whole, "goes_without", {}).items():  # a core that has faster steps this model does not take says so
                warnings.warn(f"{ref.weights}: it is computed more slowly here, without {what}: {'; '.join(why)}", stacklevel=2)
            self._models[key] = _Model(path, whole, arrays)
            self._open_layer(self._models[key], ref.weights)
        return self._models[key]

    def _open_layer(self, model: _Model, name: str) -> None:
        """Open the layer the model carries for guessing, where its file lies and the core computes one; nothing of
        it is in memory yet. A file that cannot be used never keeps the model from being served: it is said."""
        opener = getattr(self._core, "guessing", None)
        # (A core that gives no positions of a pass back cannot keep such a layer in step with a text that is taken
        # back, nor have its guesses read and checked: none is opened on it.)
        if not getattr(model.whole, "gives_back", 0):
            opener = None
        path = self._layer_at(model.path) if self._layer_at is not None and opener is not None else None
        if path is None or not path.exists():
            return
        import numpy as np

        arrays = None
        try:
            arrays = np.load(path)
            model.layer_of = bytes(np.asarray(arrays["of"], dtype=np.uint8)).decode()
            model.layer, model.layer_arrays = opener(arrays, model.whole, model.arrays, beside=path), arrays
        except Exception as error:  # not such a layer, not one this core computes, not of a model laid out as this one
            if arrays is not None:
                arrays.close()
            warnings.warn(f"{name}: the layer for guessing in {path.name} is not used ({error}): the model writes without its drafts", stacklevel=3)
            return
        self._layer_is_its(model, name)

    def _layer_is_its(self, model: _Model, name: str) -> None:
        """Where what the model's file holds is known (``numerics`` read it, or the core's own file says), a layer
        written for other numbers is not the model's: said, and let go of unless a loaded chunk is using it (then
        once that chunk is unloaded). Its guesses would be of another model's text: fewer would hold, and nothing
        written would differ."""
        known = getattr(model.whole, "holds", "") or self._digests.get(self._seen(model.path))
        if model.layer is None or not known or model.layer_of == known:
            return
        using = "; the chunk loaded with it goes on drafting by it, and few of its drafts will hold" if model.drafting else ""
        warnings.warn(f"{name}: its layer for guessing was written for other numbers than {model.path.name} holds "
                      f"({model.layer_of}, not {known}): it is not used{using}", stacklevel=3)
        if not model.drafting:
            model.without_layer()

    def _forget(self, key: tuple) -> None:
        self._models.pop(key).close()

    @staticmethod
    def _seen(path: pathlib.Path) -> tuple:
        seen = path.stat()
        return str(path), seen.st_size, seen.st_mtime_ns

    def numerics(self, ref: ChunkRef) -> tuple[str, str]:
        path = self._path(ref)
        key = self._seen(path)
        opened = self._models.get(same_weights(ref))
        if opened is None and key not in self._digests:
            with self._one:  # the core may keep the model laid out in a file that says it: then nothing is read through
                opened = self._source(ref)
        said = getattr(opened.whole, "holds", "") if opened is not None else ""
        if said:  # computed from a file the core keeps laid out, which says what its numbers hold
            return "whole numbers", computed_as(said)
        if key not in self._digests:
            import numpy as np

            from . import holds, stored
            from .forward import run_of

            with np.load(path) as arrays:
                try:
                    run_of(arrays)  # a file no core computes any more is not said to be a model that is computed here
                except ValueError as error:
                    raise EngineError(f"{ref.weights}: {error}") from None
                found = stored.where_they_lie(path)
                through = found.read_through() if found is not None else None  # (read from the file a piece at a time: neither brought into memory nor mapped)
                if through is None:
                    self._digests[key] = holds.of(arrays)
                else:
                    with through:
                        self._digests[key] = holds.of(arrays, through)
            if opened is not None:
                with self._one:
                    self._layer_is_its(opened, ref.weights)
        return "whole numbers", computed_as(self._digests[key])

    # -- memory

    def load(self, ref: ChunkRef, progress=None) -> int:
        """``progress``, if given, is called as each of the chunk's pieces comes to be in memory: with the bytes of
        its pieces that are (a piece another chunk holds already counts at once) and the bytes of them all. Opening
        the model's file comes before the first call; a core that times itself on the first whole model it holds
        does so after the last."""
        with self._one:
            if ref in self._chunks:
                raise EngineError(f"chunk is already loaded: {ref}")
            source = self._source(ref)
            whole = source.whole
            # The chunk that gives scores holds the model's layer for guessing with them, where there is one. The
            # layer reads the token table where the model holds it, so such a chunk holds the table too.
            layer = source.layer if ref.part.gives_scores else None
            needed = pieces(ref, whole.layers, whole.tied or layer is not None)
            added, new = 0, []
            steps = [(whole, piece, bool(source.users.get(piece))) for piece in needed]
            steps += [(layer, piece, bool(source.drafting)) for piece in GUESSING] if layer is not None else []  # (after the table and the scores it reads)
            sizes = [of.room_for(piece) for of, piece, _ in steps] if progress is not None else []
            try:
                for at, (of, piece, held) in enumerate(steps):
                    if not held:
                        new.append((of, piece))
                        of.hold(piece)
                        added += of.held(piece)
                    if progress is not None:
                        progress(sum(sizes[:at + 1]), sum(sizes))
            except Exception as error:  # no room for it, or the core will not serve it: nothing of this chunk stays
                for of, piece in reversed(new):
                    of.let_go(piece)
                if not source.users:
                    self._forget(same_weights(ref))
                raise EngineError(f"{ref.weights}: could not be loaded: {error}") from None
            for piece in needed:
                source.users[piece] = source.users.get(piece, 0) + 1
            source.drafting += layer is not None
            numbers = [piece for piece in needed if isinstance(piece, int)]
            part = ref.part
            first = part.first_layer
            last = whole.layers if part.last_layer is None else part.last_layer
            self._chunks[ref] = _Chunk(source, needed, first if numbers else last, last, part.reads_tokens, part.gives_scores, layer)
            settle = getattr(self._core, "settle", None)  # a core that times itself does so on the first model it holds whole
            if settle is not None and part.reads_tokens and part.gives_scores and first == 0 and last == whole.layers:
                settle(whole)
                for model in self._models.values():  # models opened before it knew, and their layers for guessing
                    for opened in (model.whole, model.layer):
                        use = getattr(opened, "use", None)
                        if use is not None:
                            use(*self._core.threads)
            return added

    def unload(self, ref: ChunkRef) -> None:
        with self._one:
            chunk = self._chunk(ref)
            del self._chunks[ref]
            source = chunk.source
            if chunk.layer is not None:  # before the table and the scores, which it reads
                source.drafting -= 1
                if not source.drafting:
                    for piece in reversed(GUESSING):
                        chunk.layer.let_go(piece)
                    self._layer_is_its(source, ref.weights)  # (one found meanwhile to be another model's is not held again)
            for piece in chunk.pieces:
                source.users[piece] -= 1
            for piece in sorted(chunk.pieces, key=lambda piece: piece == "table"):  # the table last: the scores may read through it
                if not source.users[piece]:
                    del source.users[piece]
                    source.whole.let_go(piece)

    def room_bytes(self) -> int | None:
        return self._core.room_bytes()  # not under ``_one``: it is what the core last found, and never waits

    def room_by_length(self) -> dict[str, dict[int, int]] | None:
        # (As ``room_bytes``, not under ``_one``. A model stays open when its chunks are unloaded, so one a device
        # has tried and let go is still said for when the layout is made. Asked anew each time: what a pass takes
        # is found as passes are made. Only a core that says its room is asked, and its models say what a read takes.)
        if self._core.room_bytes() is None:
            return None
        return {key[0]: {length: self._core.room_bytes(model.whole.reading_takes(length), model.whole.passes_to_come(length)) for length in lengths_read(model.whole.positions)}
                for key, model in self._models.copy().items()}

    def used_bytes(self) -> int:
        # Asked from the thread of whoever asks the device, while another loads a chunk or opens a model: the
        # models open and the pieces of each in use are taken as they stood at one moment (a copy), never walked
        # over as they change.
        models = list(self._models.copy().values())
        return (sum(source.whole.held(piece) for source in models for piece in source.users.copy())
                + sum(source.layer.held(piece) for source in models if source.drafting for piece in GUESSING))

    def bytes_together(self, refs: Collection[ChunkRef]) -> int:
        """A chunk that gives scores is counted with its model's layer for guessing, where there is one here: the
        layer's own numbers, and the token table it reads (the model's, counted once with any chunk that reads tokens)."""
        with self._one:
            wanted: dict[tuple, tuple[_Model, set, set]] = {}
            for ref in refs:
                source = self._source(ref)
                layer = source.layer if ref.part.gives_scores else None
                of_model, of_layer = wanted.setdefault(same_weights(ref), (source, set(), set()))[1:]
                of_model.update(pieces(ref, source.whole.layers, source.whole.tied or layer is not None))
                of_layer.update(GUESSING if layer is not None else ())
            return sum(sum(source.whole.room_for(piece) for piece in of_model) + sum(source.layer.room_for(piece) for piece in of_layer)
                       for source, of_model, of_layer in wanted.values())

    def job_holds_by_layer(self, ref: ChunkRef) -> dict[int, tuple[int, ...]]:
        """By the model's own word (``a_job_holds``), which is what its core makes a job by."""
        with self._one:
            whole = self._source(ref).whole
            return {length: tuple(whole.a_job_holds(length)) for length in lengths_read(whole.positions)}

    def place(self, lanes: Mapping[str, Collection[ChunkRef]], running: Mapping[tuple[ChunkRef, str], str] | None = None,
              rooms: Mapping[str, int] | None = None) -> None:
        """Nothing computes at the same time here, whatever the lanes. ``rooms`` is kept, with the lanes, for the
        jobs started from now on (``_room_for``); a job already started keeps the room it has."""
        self.lanes, self.rooms = {name: frozenset(refs) for name, refs in lanes.items()}, dict(rooms or {})

    def _chunk(self, ref: ChunkRef) -> _Chunk:
        try:
            return self._chunks[ref]
        except KeyError:
            raise EngineError(f"chunk is not loaded: {ref}") from None

    # -- one pass

    def _room_for(self, chunk: _Chunk, job: str) -> int:
        """Positions a job that starts on this chunk may fill at most. Each lane the chunk lies in, as last placed,
        may say how many a job started there may (``place``): the most of those, since whoever planned the lanes
        counted on it. Where none says, this engine's own number, and no more than the model's file has positions
        for. A lane that says more than the file has is refused in words: its jobs were planned to read further
        than this model can here, and would fail at that position with nothing to say why it differs by device."""
        refs = {ref for ref, held in self._chunks.items() if held is chunk}
        said = [room for lane, room in self.rooms.items() if self.lanes.get(lane, frozenset()) & refs]
        positions = chunk.source.whole.positions
        if not said:
            return min(self._room, positions)
        if max(said) > positions:
            raise EngineError(f"{job}: a job on its lane may fill {max(said)} positions, and this model's file has {positions}: "
                              "write the file with as many positions, or give the pool a context the file has")
        return max(said)

    def _job(self, chunk: _Chunk, job: str):
        # A job its core has let go (a card with no memory even for what a job starts with: its room is none) is
        # not kept under its name to be refused for ever: the name asked for again is a new job, at nothing read.
        # Nothing kept of the one gone goes to the new one: not its guesses, nor the tokens counted for a penalty,
        # nor what it had read ahead of its caller (all that ``drop`` lets go).
        if job in chunk.jobs and not chunk.jobs[job].room:
            self._forgotten(chunk.jobs.pop(job))
            chunk.drafting.pop(job, None)
            chunk.written.pop(job, None)
            for key in [key for key in self._ahead if key[1] == job and self._chunks.get(key[0]) is chunk]:
                del self._ahead[key]
        if job not in chunk.jobs:
            whole = chunk.source.whole
            room = self._room_for(chunk, job)
            try:
                chunk.jobs[job] = whole.job(room, chunk.first, chunk.last, chunk.reads_tokens, chunk.gives_scores)
            except MemoryError as error:  # (a card with no memory for one more job: nothing wrong with the job)
                raise NoRoom(f"{job}: {error}") from None
        return chunk.jobs[job]

    def _settle(self, chunk: _Chunk | None, ref: ChunkRef, job: str) -> None:
        """Take back what a job read ahead of what its caller was given (see ``_ahead``), if it is still remembered."""
        ahead = self._ahead.pop((ref, job), 0)
        memory = chunk.jobs.get(job) if chunk is not None else None
        if ahead and memory is not None:
            memory.take_back(min(ahead, memory.read))

    @staticmethod
    def _off(chunk: _Chunk, job: str, narrowed: tuple, read: int, tokens, last: int = 1) -> tuple:
        """For a job that has read ``read`` tokens and now reads ``tokens``, choosing after each of the last
        ``last`` of them: for each of those positions what comes off each written token's score (``chance.costs``:
        by what was written up to that position, itself included), and which of ``tokens`` are at positions that
        count. Nothing is counted yet: that is ``_count``'s, once the pass has read them."""
        _, _, presence, frequency, counted_from = narrowed
        written = chunk.written.get(job)
        if written is None or written.counted_from != counted_from:
            written = chance.Written(counted_from)
        counts, more, off = written.counted(read), [], []
        for at, token in enumerate(tokens):
            if read + at >= counted_from:
                counts[int(token)] = counts.get(int(token), 0) + 1
                more.append(int(token))
            if at >= len(tokens) - last:
                off.append(chance.costs(list(counts), list(counts.values()), presence, frequency))
        return off, more

    @staticmethod
    def _count(chunk: _Chunk, job: str, counted_from: int, read: int, more=()) -> chance.Written:
        """What ``job`` has written, counted from ``counted_from``, as it stood having read ``read`` tokens (what
        was taken back since is forgotten), and ``more`` tokens after those."""
        written = chunk.written.get(job)
        if written is None or written.counted_from != counted_from:
            written = chunk.written[job] = chance.Written(counted_from)
        written.upto(read)
        for token in more:
            written.add(token)
        return written

    @staticmethod
    def _counted(chunk: _Chunk, job: str, read: int, counted_from: int) -> None:
        """Refuses a pass with a penalty for a job that stands at ``read`` tokens read and whose tokens were not all
        counted from where they count on (it read some of them in passes that asked for no penalty, or came here
        without them): its penalties would be of part of what it wrote."""
        written = chunk.written.get(job)
        upto = written.read if written is not None and written.counted_from == counted_from else counted_from
        if upto < read and read > counted_from:
            raise EngineError(f"{job}: it has read {read} tokens, and the ones from position {upto} on were not counted here: "
                              f"a penalty for what was written cannot begin in the middle of it")

    def _take_back(self, chunk: _Chunk, job: str, count: int):
        memory = self._job(chunk, job)
        taken_back_fits(count, memory.read, job)
        try:
            memory.take_back(count)
        except ValueError as error:  # (the job's memory is the one that knows: some or all of these positions are not kept to be given back)
            if chunk.keeping():
                raise CannotTakeBack(f"cannot take back {count} of the {memory.read} tokens {job} has read: layers "
                                     f"{chunk.keeping()} keep a matrix, which is not kept as it stood at each token; all of them or none"
                                     f"{', or the last positions of a pass read to be taken back' if not chunk.stands_whole() else ''}") from None
            if chunk.choosing():
                raise CannotTakeBack(f"cannot take back {count} of the {memory.read} tokens {job} has read: layers {chunk.choosing()} choose "
                                     f"the positions they look at by keys kept as they stand only; all of them or none"
                                     f"{', or the last positions of a pass read to be taken back' if not chunk.stands_whole() else ''}") from None
            raise CannotTakeBack(f"{job}: {error}") from None
        return memory

    def run(
        self,
        ref: ChunkRef,
        job: str,
        *,
        tokens: Sequence[int] | None = None,
        hidden: Array | None = None,
        rewind: int = 0,
        last: int = 1,
        sampling: Sampling = Sampling(),
        with_scores: bool = False,
        lane: str | None = None,
        allowed: Allowed | None = None,
        draft: int | None = None,
        sure_above: int = 0,
    ) -> Output:
        """``draft``, ``sure_above``: asked of the model's layer for guessing, on the chunk that has it
        (``guesses_itself``); any other chunk is refused them. The layer follows a job through the passes that ask
        (``draft`` 0 included) and are given the pass's tokens: after a pass that did not (one without ``draft``,
        one that brought a hidden state without its tokens, tokens written by ``generate``, a job brought from
        elsewhere), the job has no drafts until it reads its text from the start again. A job forked here is
        followed as the one it was forked from (``fork``)."""
        with self._one:
            chunk = self._chunk(ref)
            among = self._allowed(chunk, allowed, last)  # (refused here, where they do not fit: before anything of the job is touched)
            if tokens is not None:  # (and these, as every engine asks: the cores look again at what they are handed)
                tokens_fit(tokens, chunk.source.whole.vocab)
            if draft is not None:
                if chunk.layer is None:
                    raise EngineError("asked for drafts of a chunk with no layer for guessing (guesses_itself says which has one)")
                for name, given, most in (("draft", draft, None), ("sure_above", sure_above, 1 << chance.SURE)):
                    if isinstance(given, bool) or not isinstance(given, int) or given < 0 or (most is not None and given > most):
                        raise EngineError(f"{name} is a whole number from 0{'' if most is None else f' to {most}'}, not {given!r}")
            self._settle(chunk, ref, job)
            return self._pass(chunk, job, tokens, hidden, rewind, last, sampling, with_scores, among, draft, sure_above)[0]

    @staticmethod
    def _narrowed(sampling: Sampling, vocab: int) -> tuple | None:
        """What a choice is asked beyond a temperature and a seed, as the chooser takes it: the best few, the share
        of the chance, the two penalties and where what was written counts from; None where nothing is asked that
        changes a choice (the best few are every token, the share is all of it, no penalty; with no temperature
        the best token is taken, which the best few and any share always hold). Refused: what is not such a number,
        and a penalty that does not say from where it counts."""
        top_k, top_p, presence, frequency, counted_from = sampling.top_k, sampling.top_p, sampling.presence, sampling.frequency, sampling.counted_from
        for name, given, least, most in (("top_k", top_k, 1, None), ("top_p", top_p, 1, 1 << chance.TOP_P),
                                         ("presence", presence, -(chance.PENALTY_MOST << chance.LOGIT), chance.PENALTY_MOST << chance.LOGIT),
                                         ("frequency", frequency, -(chance.PENALTY_MOST << chance.LOGIT), chance.PENALTY_MOST << chance.LOGIT),
                                         ("counted_from", counted_from, 0, None)):
            if given is not None and (isinstance(given, bool) or not isinstance(given, int) or given < least or (most is not None and given > most)):
                raise EngineError(f"{name} is a whole number from {least}{'' if most is None else f' to {most}'}, not {given!r}")
        if (presence or frequency) and counted_from is None:
            raise EngineError("a penalty for what was written needs the position its tokens count from (counted_from)")
        top_k = None if top_k is None or top_k >= vocab or sampling.temperature == 0 else top_k
        top_p = None if top_p == 1 << chance.TOP_P or sampling.temperature == 0 else top_p
        if top_k is None and top_p is None and not presence and not frequency:
            return None
        return top_k, top_p, presence, frequency, counted_from

    def _allowed(self, chunk: _Chunk, allowed: Allowed | None, last: int) -> list | None:
        """For each of a pass's last positions the tokens it may be chosen among (in the order of their numbers),
        or None for any; None where the pass was given no sets. Each set is read once, however many positions
        are chosen under it, and the last few read are kept by their bytes (``SETS_KEPT``): the set of a step is
        most often the set of the step before."""
        if allowed is None:
            return None
        allowed_fit(allowed, last, chunk.gives_scores)
        vocab = chunk.source.whole.vocab
        try:
            sets = []
            for mask in allowed.masks:
                key = (vocab, bytes(mask.data))
                read = self._sets.pop(key, None)  # (taken out and put back last: the ones not said for longest go first)
                if read is None:
                    read = chance.allowed_tokens(mask.data, vocab)
                self._sets[key] = read
                sets.append(read)
            while len(self._sets) > SETS_KEPT:
                del self._sets[next(iter(self._sets))]
        except ValueError as error:
            raise EngineError(str(error)) from None
        return [None if which is None else sets[which] for which in allowed.at]

    def _pass(self, chunk: _Chunk, job: str, tokens, hidden, rewind: int, last: int, sampling: Sampling, with_scores: bool,
              among: list | None = None, draft: int | None = None, sure_above: int = 0, short_of: int | None = None) -> tuple[Output, float, float]:
        """One pass of a job, for whoever holds the engine: what it gives, how long the computing itself took (not
        the waiting for the engine, which says nothing of what a pass costs), and how long the layer for guessing
        took after it, where the pass was its to follow. ``among``: what ``_allowed``
        gives. Such a pass has the core give the positions' scores, and where a position has a set the token is
        chosen here, of those scores: by the same numbers whichever core gave them. A pass whose choice keeps to
        the best few tokens, to a share of the chance, or goes by penalties (``_narrowed``) is chosen by the core,
        which is told so (``chance.narrowed``; with a penalty and several positions to choose at, for each of them:
        by what was written up to it), unless it has sets too: then here. With a penalty the tokens of the pass's
        positions come with a hidden state too: counted, not read. A pass asked about more than its last position
        is one whose later positions may be guesses (each the token the position before is asked about): a core that
        gives positions back is told to keep what that takes of all but the first of them.
        ``draft``, ``sure_above``: as ``run`` takes them (a chunk with a layer for guessing, seen to there);
        ``short_of``, if given: no more are drafted than that less the guesses of this pass that held (what is left
        for the next pass to read, for a caller that has so many more to write: known only once this one chose). The
        layer reads what the pass read, by the tokens and the streams the model's last layer left, and then the
        token chosen after the last guess that held: the pass's tokens are the text as far as each is the token
        chosen before it, as whoever guesses and checks reads them."""
        import numpy as np

        whole = chunk.source.whole
        narrowed = self._narrowed(sampling, whole.vocab) if chunk.gives_scores else None
        counts = narrowed is not None and bool(narrowed[2] or narrowed[3])
        counted = tokens if counts else None  # the tokens at this pass's positions, for the penalties
        followed = tokens if draft is not None else None  # and for the layer that guesses (None: this pass is not its to read)
        if not chunk.reads_tokens and hidden is not None and (sampling.counts or draft is not None):
            tokens = None  # (they came along to be counted where the choice is made, or for that layer; nothing else here reads them)
        if (tokens is None) == (hidden is None):
            raise EngineError("pass either tokens or a hidden state")
        if (tokens is not None) != chunk.reads_tokens:
            raise EngineError("this chunk reads " + ("tokens" if chunk.reads_tokens else "a hidden state"))
        # Anything but 0 is a temperature to draw at; one that is no temperature (under 0, not a number) is
        # refused, not taken for 0. The core draws, where its scores are: it is told the temperature and the seed.
        by_chance = (self._temperature(sampling), sampling.seed) if chunk.gives_scores and sampling.temperature != 0 else None
        stream = None
        if hidden is not None:
            if hidden.dtype != "int32" or len(hidden.shape) != 3 or hidden.shape[0] != 1 or hidden.shape[2] != whole.stream_width:
                raise EngineError(f"got a hidden state of shape {hidden.shape} in {hidden.dtype}; this engine's is (1, positions, {whole.stream_width}) in int32")
            stream = np.frombuffer(hidden.data, dtype=np.int32).reshape(hidden.shape[1], whole.stream_width)
        length = len(tokens) if tokens is not None else len(stream)
        if length < 1:
            raise EngineError("a pass needs at least one position")
        if chunk.gives_scores:  # (said here for every core alike: one takes true for 1, another does not)
            last_fits(last, length)
        if counts and (counted is None or len(counted) != length):
            raise EngineError(f"{job}: a penalty for what was written needs the tokens at the {length} positions of the pass, to count them")
        if followed is not None and len(followed) != length:
            raise EngineError(f"{job}: {len(followed)} tokens came with a hidden state of {length} positions: the layer for guessing reads the token at each")
        if counts:  # (refused here, before anything of the job is touched)
            self._counted(chunk, job, (chunk.jobs[job].read if job in chunk.jobs else 0) - rewind, narrowed[4])
        memory = self._take_back(chunk, job, rewind)
        by_core = narrowed is not None and among is None  # the core is told all of it, and chooses
        how, more = by_chance, ()
        if by_core:
            off, more = self._off(chunk, job, narrowed, memory.read, counted, last) if counts else ([None] * last, ())
            how = [chance.narrowed(by_chance[0] if by_chance else 0, sampling.seed, narrowed[0], narrowed[1], each) for each in off]
            how = how[0] if last == 1 else how
        here = with_scores or among is not None or (narrowed is not None and not by_core)  # the core gives the scores (and what is not its to choose is chosen here)
        to_take_back = {"to_take_back": min(last, length) - 1} if last > 1 and getattr(whole, "gives_back", 0) else {}
        # A pass the layer for guessing is not given to follow leaves it behind the job: the job's guesses are gone.
        # (A hidden state that came without its tokens, to a pass that asked: likewise, and the pass is not refused.)
        drafting = chunk.drafting.get(job)
        if followed is None:
            chunk.drafting.pop(job, None)
            drafting = None
        leaving = {"left": True} if followed is not None else {}
        try:
            began = time.perf_counter()
            out = whole.part(memory, tokens=None if tokens is None else list(tokens), hidden=stream, wanted=last if chunk.gives_scores else 1,
                             scores=here, chance=how if by_core or narrowed is None else None, **to_take_back, **leaving)
        except ValueError as error:
            memory.take_back(-rewind)  # nothing was read: what was taken back is still there
            raise EngineError(f"{job}: {error} (it has read {memory.read} of the {memory.room} it has room for)") from None
        except MemoryError as error:  # part of it may have been read first, over what was taken back: that is gone
            chunk.drafting.pop(job, None)
            # (What it read of this pass is not counted for a penalty: the job is refused one until it is read
            # again from where its tokens count.)
            gone = f"; the {rewind} tokens taken back with this pass are no longer remembered" if rewind else ""
            raise NoRoom(f"{job}: {error} (it stands at {memory.read} tokens read{gone})") from None
        took = time.perf_counter() - began
        if not chunk.gives_scores:
            return Output(hidden=Array((1, length, whole.stream_width), "int32", out.tobytes()), read=memory.read), took, 0.0
        after = None
        if followed is not None:
            *out, after = out
            out = tuple(out) if here else out[0]
        chosen, rows = out if here else (out, None)
        unmasked, written = None, None
        if counts:  # as it stood before this pass: what was taken back since it was counted is forgotten
            written = self._count(chunk, job, narrowed[4], memory.read - length, more)
        if among is not None or (narrowed is not None and not by_core):
            chosen, unmasked = list(chosen), None if among is None else []
            top_k, top_p, presence, frequency, _ = narrowed or (None, None, 0, 0, None)
            first = memory.read - length  # the place in the text of the pass's first position
            for at in range(last):
                some, place = None if among is None else among[at], memory.read - last + at
                if written is not None:  # a position's scores go by what was written up to it, itself included
                    for position in range(max(written.read, first), place + 1):
                        if position >= written.counted_from:
                            written.add(int(counted[position - first]))
                if some is None and narrowed is None:
                    unmasked.append(None)  # (a position with no set in a pass that has some: as the core chose it)
                    continue
                # (of a model that bends its scores: the bent ones, a penalty off those; equals stand by the ones before)
                row, raw = whole.bends.given(rows[at]), whole.bends.raw(rows[at])
                row = row if written is None else written.lowered(row, presence, frequency)
                if by_chance:  # the number drawn goes by the position's place in the text, as without a set
                    chosen[at] = chance.chosen(row[None], *by_chance, [place], None if some is None else [some], top_k=top_k, top_p=top_p,
                                               raw=None if raw is None else raw[None])[0]
                else:
                    chosen[at] = chance.best(row, some, raw)
                if unmasked is not None:
                    of_all = chance.best(row, raw=raw)
                    unmasked.append(None if some is None else (of_all, int(row[of_all]), int(row[chosen[at]])))
        given = None
        if with_scores:  # a score is within 2^23 and a whole number of 2^-12ths: 32-bit floating point holds it exactly
            given = Array((last, whole.vocab), "float32", (whole.bends.given(rows).astype(np.float32) / float(1 << SCORES_AFTER_THE_POINT)).tobytes())
        drafted: dict = {}
        began = time.perf_counter()
        if followed is not None:
            # Of the pass's last positions, each after the first was read as the token chosen before it: the text
            # goes as far as that held, and the token chosen there is the one the job reads next.
            holds = length - last
            while holds < length - 1 and int(chosen[holds - (length - last)]) == int(followed[holds + 1]):
                holds += 1
            if short_of is not None:
                draft = max(min(draft, short_of - (holds - (length - last))), 0)
            try:
                if drafting is None:
                    drafting = chunk.drafting[job] = Drafting(chunk.layer, memory.room)
                stands = drafting.follow(memory.read - length, followed, after, holds + 1, int(chosen[holds - (length - last)]), scored=draft > 0)
                guessed, sure = drafting.drafts(draft, sure_above) if stands else ((), ())
            except MemoryError:  # no memory for the layer's pass: this job goes on without its guesses
                chunk.drafting.pop(job, None)
                guessed = ()
            if guessed:
                drafted = {"drafts": tuple(guessed), "sure": tuple(sure), "drafted_after": drafting.drafted_after}
        out = Output(tokens=tuple(chosen), scores=given, read=memory.read, unmasked=None if unmasked is None else tuple(unmasked), **drafted)
        return out, took, time.perf_counter() - began  # (what the model's pass took, and what its layer for guessing took after it)

    def generate(
        self, ref: ChunkRef, job: str, tokens: Sequence[int], max_tokens: int, sampling: Sampling = Sampling(),
        stop: Collection[int] = (), shared: bool = False, lane: str | None = None,
    ) -> Iterator[int]:
        """The token written last has not been read back yet: a caller that
        continues the job elsewhere passes it on along with the state. That holds wherever the caller stops
        listening, also in the middle of what one pass wrote."""
        if max_tokens < 1:
            return
        # Guesses that did not hold are taken back part of the way: not where a layer keeps something as it stands
        # only and the core does not give the last positions of a pass back. They are looked up in the job's own
        # text, and asked of the layer its model carries for guessing, where the chunk has it: that layer follows
        # the job from the prompt on, each pass asked for the guesses the next one may read.
        costs, of_the_layer = None, None
        with self._one:  # (what the chunk has, and the pass that goes by it: one step)
            chunk = self._chunk(ref)
            if not shared and not chunk.stands_whole() and (self._guesses is not None or chunk.layer is not None):
                costs = self._pass_costs.setdefault(ref, Costs())
                of_the_layer = FromItsLayer(costs, known=self._layer_held.setdefault(ref, [])) if chunk.layer is not None else None
            most = chunk.given_back()  # (the next pass reads no more guesses than it may write after, nor than could be given back)
            asked = {} if of_the_layer is None else {"draft": of_the_layer.wanted(max_tokens - 2 if most is None else min(max_tokens - 2, most))}
            out = self.run(ref, job, tokens=list(tokens), sampling=sampling, **asked)  # the prompt is read in a pass of its own, shared or not
        token = out.tokens[0]
        yield token
        if costs is not None:
            if of_the_layer is not None:
                of_the_layer.given(out.drafts, out.drafted_after)
            looking = self._guesses.of([*tokens, token], costs) if self._guesses is not None else None
            yield from self._write_guessing(ref, job, looking, of_the_layer, costs, token, max_tokens - 1, sampling, stop)
            return
        if shared:
            self._gathering.open(ref, job)
        try:
            for _ in range(max_tokens - 1):
                if token in stop:
                    return
                if shared:
                    token = self._gathering.ask(ref, job, (token, sampling))
                else:
                    token = self.run(ref, job, tokens=[token], sampling=sampling).tokens[0]
                yield token
        finally:
            if shared:
                self._gathering.close(ref, job)

    def _write_guessing(self, ref: ChunkRef, job: str, looking, of_the_layer, costs: Costs, token: int, more: int,
                        sampling: Sampling, stop: Collection[int]) -> Iterator[int]:
        """Up to ``more`` tokens after ``token``, which was written and not read yet. Each pass reads the last
        token and, after it, the tokens guessed to come next; it says what the model writes after each, so the
        guesses that were right are written with it and the rest are taken back as if never read. What is
        written is what single passes write; and to anyone else the job stands, at every moment, where a token
        at a time would have left it (``_ahead``).

        The guesses are ``looking``'s, from the text (None: none are looked up), or ``of_the_layer``'s: what the
        last pass got from the layer the model carries for guessing (None: the chunk has none). A pass reads those
        of the one expected to bring more. None is read from a token that ends the writing on: after it nothing
        is written, whatever the model would write there."""
        key = (ref, job)
        try:
            while more > 0 and token not in stop:
                with self._one:  # the pass and the taking back of what did not hold are one step to anyone else
                    chunk = self._chunk(ref)
                    memory = self._job(chunk, job)
                    left = min(memory.room, chunk.source.whole.positions) - memory.read - 1
                    most = chunk.given_back()  # (no more than could still be written, or read; nor than could be given back)
                    back = () if most is None else (most,)
                    room = min(more - 1, left, *back)  # guesses this pass may read
                    if not costs.knows_one():
                        # No pass of one position was timed here yet, or not lately, and none would be while every
                        # pass has guesses to read: what guesses cost would stay taken for what it was once, or for
                        # little, however dear they are on this device now. So this pass reads none, and is the
                        # measure of the others.
                        room = 0
                    then = min(more - 2, left - 1, *back)  # and the pass after it, at most: so many the layer for guessing is asked for
                    source, guessed, worth = None, [], 1.0
                    for one, at in ((looking, ()), (of_the_layer, (memory.read + 1,))):
                        found, brings = one.offer(room, *at) if one is not None else ((), 1.0)
                        if found and brings > worth:
                            source, guessed, worth = one, list(found), brings
                    for at, guess in enumerate(guessed):
                        if guess in stop:
                            guessed = guessed[:at]
                            break
                    # (the chunk may have been loaded anew since the last pass, without its layer: then none is asked)
                    asked = (of_the_layer.wanted(then), 0, min(more - 2, left - 1)) if of_the_layer is not None and chunk.layer is not None else ()
                    out, took, layer_took = self._pass(chunk, job, [token, *guessed], None, 0, 1 + len(guessed), sampling, False, None, *asked)
                    wrote = out.tokens
                    held = 0
                    while held < len(guessed) and guessed[held] == wrote[held]:
                        held += 1
                    began = time.perf_counter()
                    memory.take_back(len(guessed) - held)
                    took += time.perf_counter() - began  # (giving back is part of what the pass cost: where layers keep a matrix it is not nothing)
                    # What the pass showed is counted here too: the costs, and how a layer's guesses held, are one
                    # count for every job writing on the chunk.
                    costs.took(1 + len(guessed), took)
                    if of_the_layer is not None:
                        costs.drafted(len(out.drafts), layer_took)
                        of_the_layer.given(out.drafts, out.drafted_after)  # (of the tokens after the one this pass chose last)
                    if guessed:
                        source.held(len(guessed), held)
                    self.guessed.update({"passes": 1, "guessed": len(guessed), "held": held})
                    if guessed and source is of_the_layer:
                        self.guessed.update({"of_the_layer": len(guessed), "of_the_layer_held": held})
                given = 0
                for at in range(held + 1):
                    ahead = held - at  # read already, past the token the caller is about to be given
                    if ahead:
                        with self._one:
                            self._ahead[key] = ahead
                    yield wrote[at]
                    given += 1
                    if ahead:
                        with self._one:
                            if self._ahead.pop(key, 0) != ahead:
                                break  # someone looked at the job meanwhile and found it as if this token were the last: so it is
                if looking is not None:
                    looking.add(wrote[:given])
                self.guessed["tokens"] += given
                token, more = wrote[given - 1], more - given
        finally:
            with self._one:  # a caller that stopped listening in the middle of what a pass wrote
                self._settle(self._chunks.get(ref), ref, job)

    @staticmethod
    def _temperature(sampling: Sampling) -> int:
        try:
            return chance.temperature_of(sampling.temperature)
        except ValueError as error:
            raise EngineError(str(error)) from None

    def _write_together(self, ref: ChunkRef, wants: Mapping[str, tuple[int, Sampling]]) -> dict:
        """One more token for each of the jobs that asked: in one pass where the core computes several jobs at
        once, each alone where it does not. A job that cannot go on fails by itself, not the pass. ``wants``: for
        each job the token it read last and how the next is to be chosen (with a temperature: drawn from the
        job's scores by the number for its position)."""
        with self._one:
            answers: dict = {}
            chunk = self._chunks.get(ref)
            if chunk is None:
                return dict.fromkeys(wants, EngineError(f"chunk is not loaded: {ref}"))
            whole, ready = chunk.source.whole, []
            how: dict = {}  # for the jobs that choose by chance: the temperature and the seed, as the core is told them (or more: ``chance.narrowed``)
            counting: dict = {}  # for the jobs with a penalty: where their tokens count from, how many they had read, and the token read now if it counts
            for job, (token, sampling) in wants.items():
                chunk.drafting.pop(job, None)  # (no layer for guessing follows a token written here)
                memory = chunk.jobs.get(job)
                if memory is None:
                    answers[job] = EngineError(f"nothing remembered for {job}")
                elif memory.read + 1 > min(memory.room, whole.positions):
                    answers[job] = EngineError(f"{job}: no room left for these positions (it has read {memory.read} of the {memory.room} it has room for)")
                else:
                    try:
                        narrowed = self._narrowed(sampling, whole.vocab)
                        heat = self._temperature(sampling) if sampling.temperature != 0 else 0
                        if narrowed is not None:
                            off = None
                            if narrowed[2] or narrowed[3]:
                                self._counted(chunk, job, memory.read, narrowed[4])
                                (off,), more = self._off(chunk, job, narrowed, memory.read, [token])
                                counting[job] = (narrowed[4], memory.read, more)
                            how[job] = chance.narrowed(heat, sampling.seed, narrowed[0], narrowed[1], off)
                        elif heat:
                            how[job] = (heat, sampling.seed)
                    except EngineError as error:
                        answers[job] = error
                        continue
                    ready.append((job, memory, token))
            fits = getattr(whole, "fits_together", None)  # how many jobs this core computes in one pass: none says one
            # Where what a job remembers grows as it reads (a card's), it is given room for its next position first.
            # Which of the jobs then share a pass is the core's to say (a card's: by what they remember and how
            # it reads that); one that does not say takes any of them together.
            asking: dict = {}
            for job, memory, token in ready:
                try:
                    getattr(memory, "hold", lambda positions: None)(memory.read + 1)
                except (ValueError, MemoryError) as error:  # (no memory for it: nothing wrong with the job)
                    answers[job] = (NoRoom if isinstance(error, MemoryError) else EngineError)(f"{job}: {error}")
                    continue
                asking[id(memory)] = (job, memory, token)
            in_passes = getattr(whole, "in_passes", None)
            memories = [memory for _, memory, _ in asking.values()]
            for group in (in_passes(memories) if in_passes and memories else [memories] if memories else []):
                ready = [asking[id(memory)] for memory in group]
                most = fits(ready[0][1], len(ready)) if fits else 1
                if most < 2 and len(ready) > 1 and fits:
                    self.apart += 1  # the core has no room for any of them to share a pass: each alone, and it shows
                most = max(most, 1)
                # Those that have read about as much go together: a pass looks back as far as its longest job has
                # read, for every job in it. (The order is kept from pass to pass, so jobs keep their company.)
                ready.sort(key=lambda each: each[1].read)
                while ready:
                    some, ready = ready[:most], ready[most:]
                    for (job, memory, token), chosen in zip(some, self._together(whole, some, how)):
                        try:
                            answers[job] = chosen if chosen is not None else whole.part(memory, tokens=[token], chance=how.get(job))[0]
                        except (ValueError, MemoryError) as error:
                            answers[job] = (NoRoom if isinstance(error, MemoryError) else EngineError)(f"{job}: {error}")
            for job, (counted_from, read, more) in counting.items():
                if not isinstance(answers.get(job), Exception):  # it read its token: counted, where it counts
                    self._count(chunk, job, counted_from, read, more)
            return answers

    def _together(self, whole, some: list, how: Mapping) -> list:
        """The next token of each of these jobs from one pass (drawn by chance for those ``how`` has a temperature
        and a seed for, the best-scoring for the others); or None for each that is then to have a pass of its
        own. Where the core has no memory for a pass that large, two smaller ones (counted in ``halved``), and so
        on down; where the jobs cannot share a pass at all, each alone (counted in ``apart``)."""
        if len(some) < 2:
            return [None] * len(some)
        stood = [memory.read for _, memory, _ in some]
        try:
            chosen = whole.together([memory for _, memory, _ in some], [token for _, _, token in some], chance=[how.get(job) for job, _, _ in some])
        except (MemoryError, ValueError) as error:
            # A pass that found no memory half way, or was refused half way for what it met, leaves a job whose
            # layers keep something as it stands only at nothing read (the core says so, and the job's count shows
            # it): such a job is not read on as if it still stood where it did. It is refused, and whoever writes
            # it is told where it stands.
            refused = NoRoom if isinstance(error, MemoryError) else EngineError
            lost = {at: refused(f"{job}: {error} (it stands at {memory.read} tokens read)")
                    for at, ((job, memory, _), read) in enumerate(zip(some, stood)) if memory.read != read}
            if lost:
                return [lost.get(at) for at in range(len(some))]
            if isinstance(error, ValueError) or len(some) < 4:
                self.apart += 1  # not side by side, then: each in a pass of its own (and it shows here)
                return [None] * len(some)
            self.halved += 1
            return self._together(whole, some[:len(some) // 2], how) + self._together(whole, some[len(some) // 2:], how)
        self.together_sizes[len(some)] += 1
        return list(chosen)

    @property
    def reseated(self) -> int:
        """Times a job sharing passes lost its place beside the others to another job and had what it remembers
        copied out (and in again at its next turn): more jobs write at once than the core has places for."""
        return sum(getattr(model.whole, "moved", 0) for model in self._models.values())

    # -- what a chunk remembers

    def rewind(self, ref: ChunkRef, job: str, tokens: int) -> None:
        with self._one:
            self._settle(self._chunk(ref), ref, job)
            self._take_back(self._chunk(ref), job, tokens)

    def given_back(self, ref: ChunkRef) -> int | None:
        return self._chunk(ref).given_back()

    def goes_back(self, ref: ChunkRef) -> int | None:
        return self._chunk(ref).goes_back()

    def keeps_last(self, ref: ChunkRef) -> dict[int, int]:
        return self._chunk(ref).keeps_last()

    def positions(self, ref: ChunkRef) -> int | None:
        return self._chunk(ref).source.whole.positions  # the model file's own table: a job can grow no longer

    def scored_tokens(self, ref: ChunkRef) -> int | None:
        return self._chunk(ref).source.whole.vocab  # the rows of what turns the stream into scores

    def reads_in_pieces(self, ref: ChunkRef) -> bool:
        return True  # whole numbers, each position by itself and what was kept before it: tested against the reference

    @staticmethod
    def _table_before(chunk) -> int | None:
        """The layer before the table step, where this chunk holds it; None otherwise."""
        before = getattr(chunk.source.whole, "table_before", None)
        if before is None:
            return None
        number = int(before[0])
        return number if chunk.first <= number < chunk.last else None

    def table_before(self, ref: ChunkRef) -> int | None:
        before = getattr(self._source(ref).whole, "table_before", None)  # (the model's own: whichever of its layers are loaded here)
        return None if before is None else int(before[0])

    def computes_table(self, ref: ChunkRef) -> bool:
        return bool(getattr(self._core, "computes_table", False))

    def tokens_read(self, ref: ChunkRef, job: str) -> int:
        with self._one:
            memory = self._chunk(ref).jobs.get(job)
            return 0 if memory is None else memory.read - self._ahead.get((ref, job), 0)

    def export_state(self, ref: ChunkRef, job: str) -> JobState:
        import numpy as np

        with self._one:
            chunk = self._chunk(ref)
            if job not in chunk.jobs:
                raise EngineError(f"nothing remembered for {job}")
            self._settle(chunk, ref, job)
            memory, whole = chunk.jobs[job], chunk.source.whole
            # What is handed out is what the job has room for and no more, wherever its count came from: a count
            # past it would hand out, as the job's, what lies after the job in memory.
            if not 0 <= memory.read <= memory.room:
                raise EngineError(f"{job} says it has read {memory.read} tokens, and has room for {memory.room}: its state is not handed out")
            keeping = chunk.keeping()
            before, choosing = self._table_before(chunk), chunk.choosing()
            layers, tables, chosen = {}, {}, {}
            for number in range(chunk.first, chunk.last):
                kept = [np.ascontiguousarray(array) for array in memory.layer(number)]
                if number == before:  # the table step's own two, after the layer's: what it read last, and the tokens
                    *kept, tail, last = kept
                    tables[number] = TableState(*(Array(tuple(a.shape), str(a.dtype), a.tobytes()) for a in (tail, last)))
                if number in choosing:  # what its positions are chosen by, after its keys and values: the groups' keys, and the group not yet whole
                    *kept, groups, filling = kept
                    if memory.reads_to is None:  # (a job that came here without them has none to hand on: whoever takes it is told the same)
                        chosen[number] = ChosenState(*(Array(tuple(a.shape), str(a.dtype), a.tobytes()) for a in (groups, filling)))
                if number in keeping:  # as the core keeps it: matrix, share, coarseness, the last positions
                    layers[number] = MatrixState(*(Array(tuple(a.shape), str(a.dtype), a.tobytes()) for a in kept), MATRIX_LAYOUT)
                else:
                    # (every position read; or the last ones, the earliest first, of a layer that has kept only those)
                    layers[number] = LayerState(*(Array((1, len(a), whole.at[number].kv_heads, whole.at[number].head), "int16", a.tobytes()) for a in kept))
            written = chunk.written.get(job)
            if written is not None:
                written.upto(memory.read)
            return JobState(memory.read, layers, ref.weights, ref.quantization, ref.compute_dtype, ref.version, tables, chosen,
                            None if written is None else (written.counted_from, tuple(written.tokens)))

    def import_state(self, ref: ChunkRef, job: str, state: JobState) -> None:
        """A state that is refused leaves the job of that name as it stood, with one exception: where this device
        has not the memory for it just now (``NoRoom``; or a core that gives the job less room than its lane was
        planned with, and the state holds more), the job of that name was let go before that could be known, and
        is gone."""
        import numpy as np

        with self._one:
            chunk = self._chunk(ref)
            self._settle(chunk, ref, job)
            whole = chunk.source.whole
            # Everything the state says is held against what this engine keeps before anything of the job is let go.
            if not state.same_model_as(ref):
                raise EngineError(f"state for {job} comes from a different model chunk")
            read_fits(state.tokens_read, job)  # (a job stands where its state says, whatever its layers are: nothing below holds a count under 0 against them)
            room = self._room_for(chunk, job)
            if state.tokens_read > room:
                raise EngineError(f"state for {job} holds {state.tokens_read} tokens; there is room for {room}")
            if state.written is not None:
                written_fits(state.written, state.tokens_read, whole.vocab, room, job)
            numbers = list(range(chunk.first, chunk.last))
            missing = [n for n in numbers if n not in state.layers]
            if missing:
                raise EngineError(f"state for {job} lacks layers {missing}")
            keeping = chunk.keeping()
            before, choosing = self._table_before(chunk), chunk.choosing()
            without = []  # its layers that choose, where the state has not what they choose by
            for n in choosing:  # the groups' keys a layer chooses by: as many groups as the tokens read make whole, and the sum of the one not yet whole
                budget, group, _, wide = whole.chooses
                given, wanted = state.chosen.get(n), (((state.tokens_read // group, wide), "int16"), ((wide,), "int64"))
                if given is None:
                    # From a core that does not choose (or over a wire that does not carry it). Up to what such a layer
                    # always looks at nothing was chosen, so the job goes on here, as far as that and no further.
                    if state.tokens_read > budget + group - 1:
                        raise EngineError(f"state for {job} lacks what layer {n} chooses the positions it looks at by, and has read {state.tokens_read} "
                                          f"tokens, past the {budget + group - 1} such a layer always looks at: it would look elsewhere than it did")
                    without.append(n)
                    continue
                for array, (should, dtype), what in zip((given.keys, given.filling), wanted, ("groups' keys", "group not yet whole")):
                    if array.dtype != dtype or tuple(array.shape) != should:
                        raise EngineError(f"state for {job}, layer {n}, the {what}: {tuple(array.shape)} in {array.dtype}, where this engine "
                                          f"remembers {should} in {dtype}")
                # The sum of the group not yet whole is of as many small keys as the group has had read, each a
                # product's sum cut off at 16 bits before it is added. Where the tokens read end a group it is that
                # whole group's: every core leaves the sum as it stands until the next group begins, and so does a
                # job taken back to nothing read. So a sum past that is in no state a core left.
                added = state.tokens_read % group or group
                sums = np.frombuffer(given.filling.data, "int64")
                if sums.size and (int(sums.min()) < -added * ENTERED_MOST or int(sums.max()) > added * ENTERED_MOST):
                    raise EngineError(f"state for {job}, layer {n}, the group not yet whole: the sum of {added} of its keys is between "
                                      f"-{added * ENTERED_MOST} and {added * ENTERED_MOST}")
            if keeping or before is not None:  # the shapes and types the core keeps such memory in, read off a job of its own
                fresh = whole.job(1, chunk.first, chunk.last, chunk.reads_tokens, chunk.gives_scores)
                kept = [(tuple(a.shape), str(a.dtype)) for a in fresh.layer(keeping[0])] if keeping else []
                table_kept = [(tuple(a.shape), str(a.dtype)) for a in fresh.layer(before)[-2:]] if before is not None else []
                self._forgotten(fresh)
            if before is not None:
                table = state.tables.get(before)
                if table is None:
                    raise EngineError(f"state for {job} lacks what layer {before} keeps for the table step (it comes from a program "
                                      f"that does not carry it)")
                for array, (should, dtype), what in zip((table.tail, table.last), table_kept, ("tail", "last")):
                    if array.dtype != dtype or tuple(array.shape) != tuple(should):
                        raise EngineError(f"state for {job}, the table step's {what}: {tuple(array.shape)} in {array.dtype}, where this "
                                          f"engine remembers {tuple(should)} in {dtype}")
            for n in numbers:
                layer = state.layers[n]
                if isinstance(layer, MatrixState) != (n in keeping):
                    raise EngineError(f"state for {job}, layer {n}: " + ("a matrix, where this layer looks back over every position"
                                      if isinstance(layer, MatrixState) else "keys and values, where this layer keeps a matrix"))
                if n in keeping and layer.layout != MATRIX_LAYOUT:
                    raise EngineError(f"state for {job}, layer {n}: a matrix laid out as {layer.layout or 'is not said'}, where this engine "
                                      f"lays it out as {MATRIX_LAYOUT}: the same numbers would be read in the wrong places")
                wanted = kept if n in keeping else [((1, state.tokens_read, whole.at[n].kv_heads, whole.at[n].head), "int16")] * 2
                arrays = (layer.matrix, layer.share, layer.coarseness, layer.last) if n in keeping else (layer.keys, layer.values)
                # A layer that looks at its last positions only may come with those: the ones the next position looks
                # at, or more, up to every position read (both its keys and its values of the same ones).
                window = 0 if n in keeping else int(getattr(whole.at[n], "window", 0) or 0)
                least = min(state.tokens_read, window - 1) if window else state.tokens_read
                for array, (should, dtype) in zip(arrays, wanted):
                    shape = tuple(array.shape)
                    last_ones = window and len(shape) == 4 and least <= shape[1] <= state.tokens_read and shape[1] == tuple(arrays[0].shape)[1]
                    if array.dtype != dtype or (shape != tuple(should) and not (last_ones and shape[:1] + shape[2:] == tuple(should)[:1] + tuple(should)[2:])):
                        raise EngineError(f"state for {job}, layer {n}: {shape} in {array.dtype}, where this engine "
                                          f"remembers {tuple(should)} in {dtype}"
                                          + (f" (or of its last positions only, {least} of them at least)" if window else ""))
                if n in keeping:  # the core counts by these two: each is within what it leaves them at after any position
                    share, coarseness = (np.frombuffer(array.data, "int64") for array in (layer.share, layer.coarseness))
                    counts = (share > ALL_OF_A_MATRIX // 2) & (share <= ALL_OF_A_MATRIX)
                    if not (counts | (share == 0) & (state.tokens_read == 0)).all():  # (a card's core sets it at a job's first position: 0 until then)
                        raise EngineError(f"state for {job}, layer {n}: how much of a matrix counts is more than a half and at most all of it")
                    if ((coarseness < 0) | (coarseness > MOST_HALVED)).any():
                        raise EngineError(f"state for {job}, layer {n}: a matrix has been halved between 0 and {MOST_HALVED} times")
                    for array, most, what in ((layer.matrix, MATRIX_MOST, "a number of a matrix"), (layer.last, ENTERED_MOST, "a number that entered the layer")):
                        within = np.frombuffer(array.data, array.dtype)  # (of the type the core keeps them in: seen above)
                        if within.size and (int(within.min()) < -most or int(within.max()) > most):
                            raise EngineError(f"state for {job}, layer {n}: {what} is between -{most} and {most}")
            # Here the state is taken, and what the job was is let go: with it what a layer for guessing remembered
            # of it (what comes says nothing of that: the job has no drafts until it reads its text again).
            chunk.drafting.pop(job, None)
            self._forgotten(chunk.jobs.pop(job, None))
            memory = self._job(chunk, job)
            if state.tokens_read > memory.room:  # (a core that has less room for a job just now than its lane was planned with)
                del chunk.jobs[job]
                raise EngineError(f"state for {job} holds {state.tokens_read} tokens; there is room for {memory.room}")
            try:
                for n in numbers:
                    layer = state.layers[n]
                    arrays = (layer.matrix, layer.share, layer.coarseness, layer.last) if n in keeping else (layer.keys, layer.values)
                    if n in without:  # (keys of nothing: never chosen by, since the job reads no further than nothing is chosen)
                        _, group, _, wide = whole.chooses
                        arrays = (*arrays, Array((state.tokens_read // group, wide), "int16", bytes(2 * (state.tokens_read // group) * wide)), Array((wide,), "int64", bytes(8 * wide)))
                    elif n in choosing:
                        arrays = (*arrays, state.chosen[n].keys, state.chosen[n].filling)
                    if n == before:
                        arrays = (*arrays, state.tables[n].tail, state.tables[n].last)
                    memory.put(n, *(np.frombuffer(array.data, dtype=array.dtype).reshape(array.shape) for array in arrays), state.tokens_read)
            except MemoryError as error:  # no room here for what it remembers: nothing of it is kept, and it can be taken elsewhere
                self._forgotten(chunk.jobs.pop(job, None))
                raise NoRoom(f"state for {job}: {error}") from None
            memory.stands_at(state.tokens_read)
            if without:
                memory.reads_to = whole.chooses[0] + whole.chooses[1] - 1
            chunk.written.pop(job, None)
            if state.written is not None:
                chunk.written[job] = chance.Written(state.written[0], state.written[1])

    def fork(self, ref: ChunkRef, job: str, as_job: str, upto: int | None = None) -> None:
        """The new job has the model's layer for guessing follow it as it followed the one it is forked from (on a
        chunk that has the layer): what the layer remembered of that job is copied with the rest, here on the same
        core. Taken back to ``upto``, it goes on as any job taken back does."""
        if job == as_job:
            raise EngineError(f"{job} cannot be forked into itself")
        with self._one:  # (the job is copied as it stands: nothing reads between the steps)
            state = self.export_state(ref, job)  # what it remembers, copied here: nothing crosses to another device
            if upto is not None and not 0 <= upto <= state.tokens_read:
                raise EngineError(f"{job} has read {state.tokens_read} tokens: it cannot be forked as it stood after {upto}")
            self.import_state(ref, as_job, state)
            drafting = self._chunk(ref).drafting.get(job)
            if drafting is not None:
                try:
                    self._chunk(ref).drafting[as_job] = drafting.copied()
                except MemoryError:  # no memory for it: the new job writes without its guesses
                    pass
            if upto is not None and upto < state.tokens_read:
                try:
                    self.rewind(ref, as_job, state.tokens_read - upto)
                except Exception:
                    self.drop(ref, as_job)  # (it could not be taken back that far: no job is left that has read more than was asked)
                    raise

    def drop(self, ref: ChunkRef, job: str) -> None:
        with self._one:
            self._ahead.pop((ref, job), None)
            self._chunk(ref).written.pop(job, None)
            self._chunk(ref).drafting.pop(job, None)
            self._forgotten(self._chunk(ref).jobs.pop(job, None))

    @staticmethod
    def _forgotten(memory) -> None:
        """A job's memory that is no longer anyone's: the core gives up whatever it kept for it elsewhere."""
        if memory is not None and hasattr(memory, "forget"):
            memory.forget()

    def job_bytes(self, ref: ChunkRef, job: str) -> int:
        chunk = self._chunk(ref)
        memory, drafting = chunk.jobs.get(job), chunk.drafting.get(job)
        return (0 if memory is None else memory.nbytes) + (0 if drafting is None else drafting.nbytes)

    def guesses_itself(self, ref: ChunkRef) -> bool:
        chunk = self._chunks.get(ref)
        return chunk is not None and chunk.layer is not None

    def guessing_bytes(self, ref: ChunkRef) -> tuple[int, int]:
        chunk = self._chunks.get(ref)
        return remembered(chunk.layer) if chunk is not None and chunk.layer is not None else (0, 0)

    def take_back_bytes(self, ref: ChunkRef, job: str) -> int:
        chunk = self._chunk(ref)
        most = getattr(chunk.jobs.get(job), "most_to_take_back", None)  # (a core whose jobs keep nothing to give positions back by says nothing)
        # (and no pass is read to be taken back on a core that says it gives none back: its jobs never come to spend it)
        return most() if most is not None and getattr(chunk.source.whole, "gives_back", 0) else 0
