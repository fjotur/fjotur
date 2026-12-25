"""What a device agent needs from an inference engine.

There is one implementation per engine (MLX, llama.cpp, PyTorch, ...). Only
plain data crosses this interface. An engine keeps its own arrays, threads
and devices to itself.

Every way of cutting a model reduces to ``run``: pass something through one
chunk for one job. Token ids go into a chunk that reads tokens, a hidden
state into any other; a chunk that gives scores returns chosen tokens, any
other returns a hidden state. The engine keeps what each chunk remembers
about each job, and ``rewind`` takes back the last tokens it read.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from numbers import Integral
from typing import Protocol

from .contract import Allowed, Array, ChunkRef, JobState, Output, Sampling, Update


class EngineError(Exception):
    """The engine was asked for something it cannot do."""


class NotOffered(EngineError):
    """The engine was asked for something it never does (to choose a token by chance, where it only takes the
    best): no other device with this engine would do it either, so it is the request that has to change, and
    whoever sent it is told why."""


def by_a_temperature_alone(sampling) -> None:
    """For an engine that chooses by a temperature and a seed and nothing more (it does not say ``draws_narrowed``),
    where it chooses (the part of a model that gives scores): asked to keep to the best few tokens or to a share of
    the chance, or to go by penalties, it says that it does not, as if it had been asked rather than as if it had not."""
    if sampling.narrowed:
        raise NotOffered("this engine chooses by a temperature and a seed alone: it does not keep to the best few tokens "
                         "or to a share of the chance, nor go by penalties for what was written")


def allowed_fit(allowed, last: int, gives_scores: bool) -> None:
    """Refuses sets of allowed tokens (``contract.Allowed``) that are not said as a pass takes them: to a chunk
    that gives no scores, not one to each of the ``last`` positions, or a set that is not one row of bytes. (Whether
    a set has a bit to each token the model scores, and allows any, is for whoever reads its bits.)"""
    if not gives_scores:
        raise EngineError("tokens are chosen among allowed ones by the part of a model that gives scores, which this is not")
    if len(allowed.at) != last:
        raise EngineError(f"allowed tokens for {len(allowed.at)} positions, where a token is chosen at the last {last}")
    for mask in allowed.masks:
        if mask.dtype != "uint8" or tuple(mask.shape) != (len(mask.data),):
            raise EngineError(f"a set of allowed tokens of shape {tuple(mask.shape)} in {mask.dtype}: it is one row of bytes (uint8)")


def _whole_number(n) -> bool:
    return isinstance(n, Integral) and not isinstance(n, bool)


def tokens_fit(tokens, table: int) -> None:
    """Refuses tokens a model whose token table has ``table`` rows does not have: anything but whole numbers from
    0 to the last row's. For an engine to ask before a pass touches anything of the job: a token is the number of
    a row, and not every library an engine computes with looks whether the table has the row it is asked for."""
    for token in tokens:
        if not _whole_number(token) or not 0 <= token < table:
            raise EngineError(f"not a token of this model: {str(token)[:40]!r} (its tokens are 0 to {table - 1})")


def last_fits(last, length: int) -> None:
    """The last positions a pass is asked about are some of its own: a whole number, 1 to as many as it reads.
    Held before anything of the job is touched: a pass refused leaves the job as it stood."""
    if not _whole_number(last) or not 1 <= last <= length:
        raise EngineError(f"asked for the last {str(last)[:40]} positions of a pass over {length}")


def taken_back_fits(count, read: int, job: str) -> None:
    """Refuses to take back what is not a number of tokens a job that has read ``read`` can give back: anything
    but a whole number from 0 to that many."""
    if not _whole_number(count) or count < 0:
        raise EngineError(f"cannot take back {str(count)[:40]!r} tokens of {job}: that is not a number of tokens")
    if count > read:
        raise EngineError(f"cannot take back {count} tokens of {job}: only {read} were read")


def read_fits(read, job: str) -> None:
    """Refuses a state that says its job has read anything but a whole number of tokens, zero or more
    (``contract.JobState.tokens_read``): an engine stands a job where its state says, and reads on from there."""
    if not _whole_number(read) or read < 0:
        raise EngineError(f"state for {job} says it has read {str(read)[:40]!r} tokens: that is not a number of tokens")


def written_fits(written, read: int, table: int, room: int, job: str) -> None:
    """What a state says its job has written, for a penalty to count by (``JobState.written``): where the answer
    begins, a position the job has room for, and the tokens read from there, each one of the model's and none past
    what the job has read. (A job taken back to before its answer began counts none, from a position past what it
    has read: that one is held to the room alone.) Held with the count itself, before anything of the job is touched."""
    begins, tokens = written
    tokens = list(tokens)
    tokens_fit(tokens, table)
    if not _whole_number(begins) or not 0 <= begins <= room or (tokens and begins + len(tokens) > read):
        raise EngineError(f"state for {job} counts {len(tokens)} tokens written from position {str(begins)[:40]} on, "
                          f"where it has read {read} and has room for {room}")


class NoRoom(EngineError):
    """The device has no memory left for this job now (what it remembers, or the pass it would share): nothing is
    wrong with the job, and it can go on when there is room, or on another device. (A job that has read as much
    as it may is not this: that limit is the job's own.)"""


class CannotTakeBack(EngineError):
    """The job cannot be taken back that far: a layer of it keeps a matrix (``contract.MatrixState``), which is not
    kept as it stood at each token; or a layer keeps only the last positions it looks at, and the ones a job taken
    back so far would look at have been written over. It can be taken back whole (forgotten, and read again), or
    not at all; whoever asked chooses which. (An engine may still give back the last positions of a pass it read
    in order to: what it guessed ahead itself, as many as ``given_back`` says.)"""


class Trainer(Protocol):
    """What an engine that can train offers besides. An example is a pair:
    what the chunk reads (tokens, or a hidden state from the chunk before
    it) and, for every position read, the token that should follow."""

    def train_step(self, ref: ChunkRef, examples: Sequence[tuple]) -> Update:
        """How the mean loss over these examples changes with each weight of
        the chunk. Nothing is changed and nothing about a job is kept."""
        ...

    def evaluate(self, ref: ChunkRef, examples: Sequence[tuple]) -> tuple[float, int]:
        """The mean loss per position over these examples, and how many positions."""
        ...

    def apply(self, ref: ChunkRef, updates: Sequence[Update], rate: float, expect: str | None = None) -> str:
        """Move the chunk's weights against the updates taken together, each
        weighted by its positions, by ``rate``; every chunk of the same
        weights loaded here becomes the new version, whose name is returned.
        The name follows from the old version, the rate and the updates, so
        whoever applies the same to the same gets the same name. With
        ``expect``, nothing is changed unless that is the name it would
        get. Refused while the chunk remembers a job: what it remembers was
        computed with the old weights."""
        ...


class Engine(Protocol):
    def load(self, ref: ChunkRef) -> int:
        """Put a chunk in memory. Returns the bytes it added, which is less
        than its size when it shares weights with a chunk already loaded.
        An engine may also take ``progress``, called with (bytes in memory,
        bytes in all) as the chunk comes in; the device says it to whoever
        waits (``loading``). One that does not is loaded the same, untold."""
        ...

    def numerics(self, ref: ChunkRef) -> tuple[str, str]:
        """What computes this chunk here and the precision it computes in:
        two engines that give the same pair are taken to compute alike.
        Answers without loading anything."""
        ...

    def used_bytes(self) -> int:
        """Memory the loaded chunks take together, shared weights counted once."""
        ...

    def room_bytes(self) -> int | None:
        """The most the device can hold of weights and what jobs remember, by its own measure: a card's own
        memory less what other programs use of it and what this engine keeps there for itself besides (recorded
        passes, its runtime). None where that cannot be told; then the memory the owner lends is all there is to go
        by. Answered from what is already known: never waits for a computation, nor for the engine's lock."""
        ...

    def room_by_length(self) -> dict[str, dict[int, int]] | None:
        """``room_bytes`` where jobs are to read long texts, for each model the engine has open (by its
        weights' name; one stays open when its chunks are unloaded): a length of text -> the most the device can then hold of weights and what jobs
        remember. The lengths are 2,048 positions, twice that, and so on, and last the most the model reads; a
        text of a length between two is to go by the longer. Reading a long text takes room of the device
        beside those two, more as the text is longer, and a device filled by ``room_bytes`` may have none left
        for it. None where the engine says no such thing; a model it has not opened is not in it. Answered as
        ``room_bytes`` is: never waits."""
        ...

    def bytes_together(self, refs: Collection[ChunkRef]) -> int:
        """Memory these chunks would take if loaded together, shared weights
        counted once. Answers without loading anything."""
        ...

    def job_holds_by_layer(self, ref: ChunkRef) -> dict[int, tuple[int, ...]] | None:
        """What one job comes to hold of each layer of the model ``ref`` names, by how long a text the job may
        read: a length -> for every layer of the model in turn, the most bytes a job that may read so many
        positions holds of it (what it remembers of each position, what stands the same however long the text,
        and what it keeps to give positions back). The lengths are those of ``room_by_length``; a job that may
        read a length between two goes by the longer. A job of some of the layers holds what those come to
        together. Layers differ: one may remember every position and the next nothing by the position, so a
        part of a model holds more or less than its share of the layers' average. Not in it: what a layer for
        guessing holds (``guessing_bytes``), and the memory the engine computes in. None where the engine
        cannot say it by the layer; then what was measured of some layers is all there is to go by. Answers
        without loading anything."""
        ...

    def unload(self, ref: ChunkRef) -> None:
        """Take a chunk out of memory, with everything it remembers."""
        ...

    def place(
        self, lanes: Mapping[str, Collection[ChunkRef]], running: Mapping[tuple[ChunkRef, str], str] | None = None,
        rooms: Mapping[str, int] | None = None,
    ) -> None:
        """Say what may compute at the same time: work in different lanes,
        each given as the chunks in it. Work in one lane takes turns (or
        shares passes, see ``generate``). A chunk may be in several lanes;
        a job's work on it then runs in the lane named when it is started.
        A chunk not named keeps the lanes it has. ``running`` says which
        lane each job with work under way (chunk, job) belongs in from now
        on. An engine that computes one thing at a time may ignore all of
        this.

        ``rooms``: positions a job started in a lane may fill at most (lane
        name -> positions; ``Slot.room``). A lane not named, or an engine
        whose jobs' memory grows as they read, goes by its own default."""
        ...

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
        """One pass through a chunk for one job, after taking back ``rewind``
        tokens. For a chunk that gives scores, a token is chosen at each of
        the ``last`` positions. ``lane`` says which of the chunk's lanes the
        job's work belongs in from now on.

        ``allowed``: for each of the ``last`` positions, the tokens it may be
        chosen among (``contract.Allowed``); the choice is then made as if the
        others were not there, and ``Output.unmasked`` says what the model
        would have chosen. Sets that do not fit (not one to each position, not
        a bit to each token of ``scored_tokens``, allowing nothing) are refused
        before anything of the job is read or taken back. An engine that does
        not choose among allowed tokens refuses any, in words: whoever asks
        knows then that what it writes keeps to no form.

        ``draft``, ``sure_above``: only for a chunk that gives scores and has a guessing layer of its own
        (``guesses_itself``), which is given the tokens of the pass beside the hidden state. With ``draft`` above 0 it
        guesses up to that many tokens to come after the last token this pass chose that holds (``Output.drafts``),
        stopping before one it is less sure of than ``sure_above`` (0 to 2^16). 0: none this pass; the layer still
        reads the pass. A pass that brings a hidden state without its tokens leaves that job with no drafts from then
        on, and is not refused."""
        ...

    def generate(
        self,
        ref: ChunkRef,
        job: str,
        tokens: Sequence[int],
        max_tokens: int,
        sampling: Sampling = Sampling(),
        stop: Collection[int] = (),
        shared: bool = False,
        lane: str | None = None,
    ) -> Iterator[int]:
        """Read ``tokens`` and then write up to ``max_tokens`` more, one at a
        time, on a chunk that is a whole model. Writing ends by itself after
        a token in ``stop`` (which is still given), such as the model's
        end-of-text token. Stopping the iteration stops the work; what was
        written so far stays remembered.

        A token is computed only when it is asked for, so the job never
        stands further along than what the caller has taken.

        With ``shared``, the job may share its passes with other shared jobs
        writing on the same chunk. Its scores then depend slightly on what
        it shares a pass with."""
        ...

    def rewind(self, ref: ChunkRef, job: str, tokens: int) -> None:
        """Forget the last ``tokens`` tokens of a job."""
        ...

    def given_back(self, ref: ChunkRef) -> int | None:
        """How many positions of a pass a job on this loaded chunk gives back afterwards, the pass having been asked
        about more than its last position (``run``'s ``last``): all but the first of those are positions that may
        not hold (each the token the one before is asked about), and the next pass may take some of them back
        (``rewind``). None: any number, as every position's memory is its own (and such a job is taken back any
        number of tokens at any time). Otherwise as many as this, of the pass just read and until the job reads on
        (a layer that keeps a matrix, or a layer that looks at its last positions only on a device that keeps no
        more than those and these: such a job goes back as far as what is kept allows, ``CannotTakeBack`` past it);
        0 where a job stands only as it is and nothing is kept for it (``CannotTakeBack`` for anything but all).
        Whoever has a model's next tokens guessed and checked asks this of every chunk on the way, and guesses no
        more at once than the least of them gives back."""
        ...

    def goes_back(self, ref: ChunkRef) -> int | None:
        """How many of the tokens it has read a job at rest on this loaded chunk can be taken back at any time
        (``rewind``, ``fork`` with ``upto``), counted from the furthest it has read. None: any number, as every
        position's memory is its own. 0: all of it or none (a layer keeps something as it stands only). Otherwise a
        layer keeps only the last positions it looks at and this many more. Not what ``given_back`` says: a layer
        that keeps a matrix gives back the positions of the pass just read, and nothing once the job has read on.
        Whoever keeps a job for a later one to start from goes by the least of the chunks on its line, and still
        meets ``CannotTakeBack`` where a job had been taken back before (it counts from the furthest read), or was
        brought here (``import_state``) from a device that kept only a layer's last positions: a device that keeps
        every position of what it reads itself has of such a job no more than came."""
        ...

    def keeps_last(self, ref: ChunkRef) -> Mapping[int, int]:
        """The layers of this loaded chunk of which a job keeps only its last positions, by their numbers in the
        whole model, each with the most positions it keeps however long the text. Empty where every layer that
        looks back keeps every position. What such a layer takes for a job does not grow with its text past that:
        whoever weighs what a job takes (``measure.time_layers``) counts it with what a job holds whatever it reads."""
        ...

    def positions(self, ref: ChunkRef) -> int | None:
        """The most positions a job on this loaded chunk can fill, by the model as this engine holds it (a file
        of whole numbers has a table of so many); None where nothing fixes it."""
        ...

    def reads_in_pieces(self, ref: ChunkRef) -> bool:
        """Whether a prompt read over several passes leaves this chunk exactly where one pass over all of it does,
        so that every token written after it is the same. True where every position is computed by itself in
        whole numbers; not where sums of floating point numbers are added in an order that follows the pass."""
        ...

    def scored_tokens(self, ref: ChunkRef) -> int | None:
        """How many tokens this model gives a score to: the tokens numbered 0 to one under it. (Not what a
        tokenizer knows: a model may score more numbers than its tokenizer has tokens for.) A set of allowed tokens
        (``run``'s ``allowed``) has one bit to each. None from an engine that chooses among no allowed tokens."""
        ...

    def table_before(self, ref: ChunkRef) -> int | None:
        """The layer before which this model adds to its streams what it reads from a table by its tokens; None
        where the model reads none. The rows are found by the tokens, so the layers up to and with that one stay
        on one device, the one that reads the tokens; and on one whose engine computes the step (``computes_table``)."""
        ...

    def computes_table(self, ref: ChunkRef) -> bool:
        """Whether this engine computes what such a model reads from its table (the layer ``table_before`` says)."""
        ...

    def tokens_read(self, ref: ChunkRef, job: str) -> int:
        """How many tokens of a job this chunk has read; 0 for a job it does not know."""
        ...

    def export_state(self, ref: ChunkRef, job: str) -> JobState:
        """What this chunk remembers about a job, to continue elsewhere."""
        ...

    def import_state(self, ref: ChunkRef, job: str, state: JobState) -> None:
        """Take over a job from state exported by the same chunk elsewhere."""
        ...

    def fork(self, ref: ChunkRef, job: str, as_job: str, upto: int | None = None) -> None:
        """Another job on this chunk that has read what ``job`` has read, with memory of its own from here on:
        what either reads or writes afterwards is not the other's. So a prompt whose beginning was read before
        starts from a job kept at that beginning, and reads only what is new. ``upto``: the new job has read only
        the first so many tokens of them (a beginning shared with what the first went on to read); where the
        chunk cannot take a job back part of the way (``CannotTakeBack``) that is refused unless it is all of
        them, and no new job is left. A job already called ``as_job`` is replaced; a job nothing is remembered
        for cannot be forked."""
        ...

    def drop(self, ref: ChunkRef, job: str) -> None:
        """Forget a job. Unknown jobs are ignored."""
        ...

    def job_bytes(self, ref: ChunkRef, job: str) -> int:
        """Memory a chunk currently spends on remembering a job."""
        ...

    def guesses_itself(self, ref: ChunkRef) -> bool:
        """Whether this loaded chunk gives scores and has a guessing layer of its own beside them (a model's own
        layer for guessing the tokens to come): it then reads the tokens of each pass beside the hidden state, and
        drafts when asked (``run``'s ``draft``). An engine with no such layer need not say so."""
        ...

    def guessing_bytes(self, ref: ChunkRef) -> tuple[int, int]:
        """What that guessing layer remembers for a job besides the model's layers: per position read, and however
        long its text. (0, 0) where there is none."""
        ...

    def take_back_bytes(self, ref: ChunkRef, job: str) -> int:
        """The most memory the chunk comes to spend on this job besides, in order to give back positions it read
        ahead of what was asked: over what ``job_bytes`` says before it has read any such. 0 where nothing is kept
        for that (every position's memory is its own, and giving one back is forgetting it). Whoever decides
        how many jobs fit counts it with what does not grow with a job's text."""
        ...
