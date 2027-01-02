"""Beginnings of what was read, kept on a line so that a later request that begins the same reads only what is new.

A request's prompt is often the last one with more after it (the next turn of a conversation, a coding tool's next
step). When a job has been read, what each device of its line remembers of it can be kept (``Kept``), and a later
request on the same line forks from it (``Engine.fork``) instead of reading from the start. This keeps the account of
what is kept, finds the longest beginning a prompt shares with one of them, and says which to let go when memory is
wanted. The forking and the reading are the line's; nothing here touches a device.

A kept beginning is its caller's: another caller's request never starts from it, or how quickly an answer began
would tell what someone else had asked. One that cannot be taken back part of the way (a model with layers that keep
a matrix, or a table step) is of use only where a prompt shares all of it: a next turn that writes the last answer back
otherwise than the model wrote it (a chat format that trims what it wrote) shares all of its prompt, not of its
answer. So such a line also keeps each job as it stood when its prompt was read, but for its last token; or, where the
chat format says which of its tokens open the answer, but for those: a request with another message in the answer's
place, or one that goes on from an answer cut short, shares all but those. One that
can be taken back only so many tokens (a model whose layers keep the last positions they look at, and a few more) is
of use where a prompt shares all of it but so many: a next turn whose format ends a prompt with a few tokens the
turn after does not have shares all but those of the prompt as it was read. At least one token of a prompt is always
left to read: reading it is what gives the scores the answer begins from.

A new conversation shares all of neither: it begins as the caller's last one did (a coding tool's instructions and
tools) and parts from it before that one's prompt ended. So such a line also keeps a job as it stood where its prompt
parted from what was kept (``shares`` says where): a beginning several conversations have in common (``common``),
which the next new one shares all of. Where the chat format says how far a caller's instructions and tools go, that much
is kept from the first conversation on (``JobQueue.submit``'s ``begins``). A job that begins from one does not take its place, as a conversation's next
turn takes the place of the turn before. Those are counted by themselves (``most_common``), not with the conversations
a line keeps: one that took a conversation's place would have every conversation in turn read again what the last let go.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Hashable, Sequence

LEAST = 256  # a shorter beginning is read again: forking it saves less than it costs
MOST_ON_A_LINE = 8
TALKING_S = 900.0  # someone who asked this lately may go on: a batch's jobs take no place of what is kept for them


@dataclasses.dataclass
class Kept:
    key: str  # what it is kept as on each device of the line
    caller: str
    line: Hashable  # the line it is on: its devices and chunks, as the line says them
    tokens: tuple[int, ...]
    back: int | None  # how many of its last tokens it can be taken back at the most; None: any number
    bytes: int  # what the line's devices hold for it
    used: float  # when it was kept or last started from
    job: str = ""  # the job it was kept of: a job keeps what it read of its prompt, and what it read of its answer
    common: bool = False  # what several conversations begin with: a job that began from it does not take its place
    prompt: int = 0  # how many of its tokens are its caller's prompt, the rest what was written after; 0: all of them
    batch: bool = False  # of a batch's job: nobody waits for it, and it has no next turn
    opens: tuple[int, ...] = ()  # the tokens after it that gave the model its turn, where it was kept as it stood before them


@dataclasses.dataclass(frozen=True)
class Found:
    kept: Kept
    upto: int  # how many of its tokens the new job begins with


def shared(a: Sequence[int], b: Sequence[int]) -> int:
    """How many tokens ``a`` and ``b`` begin with alike."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class Starts:
    def __init__(self, clock: Callable[[], float], least: int = LEAST, most_on_a_line: int = MOST_ON_A_LINE,
                 most_common: int = 0):
        self._clock, self._least, self._most, self._most_common = clock, least, most_on_a_line, most_common
        self._kept: dict[str, Kept] = {}

    def __len__(self) -> int:
        return len(self._kept)

    def __contains__(self, key: str) -> bool:
        return key in self._kept

    def drop(self, key: str) -> Kept | None:
        """No longer kept (its devices are to forget it, or already have)."""
        return self._kept.pop(key, None)

    def keep(self, key: str, caller: str, line: Hashable, tokens: Sequence[int], back: int | None, held: int,
             job: str | None = None, replaces: str | None = None, common: bool = False, prompt: int = 0,
             opens: Sequence[int] = (), batch: bool = False) -> list[Kept]:
        """Keep a beginning, of ``job`` (``key`` where not said). Returned, to be let go (their devices are to forget
        them): the caller's kept beginnings on the line that this one begins with all of, where this one can be taken
        back any number of tokens (``back`` None; anything they would start, this starts as well: the turn before in
        the same conversation; one taken back only so many does not reach them), but never one of the same job; those of the job ``replaces`` (the one the job began from: the
        conversation has moved on from it), but for what several conversations begin with (``common``: the next new
        one begins from it as well); where this one is ``common``, the caller's other one of the same tokens (two
        conversations that began at once each kept it); then the least lately used while the line keeps more than
        its most, of what is kept in common and of the rest each by itself. ``prompt``: how many of ``tokens`` are
        the caller's prompt, where what was written follows them. ``opens``: what came after ``tokens`` in that prompt
        to open the answer, where it is kept as it stood before (``goes_on_otherwise``)."""
        tokens, job = tuple(tokens), job or key
        superseded = [k for k in self._kept.values() if k.caller == caller and k.line == line and k.key != key
                      and ((k.job == replaces and not k.common) or (common and k.common and k.tokens == tokens) or (back is None and k.job != job and len(k.tokens) <= len(tokens)
                                                 and tokens[:len(k.tokens)] == k.tokens))]
        let_go = [self._kept.pop(k.key) for k in superseded]
        self._kept[key] = Kept(key, caller, line, tokens, back, held, self._clock(), job, common, prompt, batch, tuple(opens))
        return let_go + self._more_than_most(line)

    def room_beside_people(self, line: Hashable, job: str, common: bool = False) -> bool:
        """Whether something of a batch's ``job`` can be kept on ``line`` without taking the place of what is kept for
        someone who asked within ``TALKING_S``: a batch asks one thing after another for as long as it lasts, and each kept
        would push out a conversation whose next turn someone waits for."""
        since = self._clock() - TALKING_S
        theirs = sum(1 for k in self._kept.values() if k.line == line and k.common == common and not k.batch and k.used >= since)
        its_own = sum(1 for k in self._kept.values() if k.line == line and k.common == common and k.job == job)
        return theirs + its_own < (self._most_common if common else self._most)

    def worth_a_place(self, line: Hashable, caller: str, tokens: int) -> bool:
        """Whether a beginning in common of so many tokens is to be kept where there is room for one alone: not in place of
        one of the same caller's more than twice as long that was used within ``TALKING_S``. A tool asks for a title with
        instructions of its own, some hundred tokens, between turns that begin with thousands; each would take the other's
        place, and be copied again."""
        since = self._clock() - TALKING_S
        return self._most_common != 1 or not any(k.common and k.line == line and k.caller == caller and k.used >= since and len(k.tokens) > 2 * tokens
                                                 for k in self._kept.values())

    def _more_than_most(self, line: Hashable) -> list[Kept]:
        let_go = []
        for of_them, most in ((True, self._most_common), (False, self._most)):
            on_line = sorted((k for k in self._kept.values() if k.line == line and k.common == of_them), key=lambda k: k.used)
            let_go += [self._kept.pop(k.key) for k in on_line[:max(0, len(on_line) - most)]]
        return let_go

    def goes_on_otherwise(self, key: str, tokens: Sequence[int]) -> list[Kept]:
        """A prompt of ``tokens`` begins with all of the read prompt kept as ``key``. Where another message stands in
        it than the answer that was opened there (a tool that asks for a summary of the conversation in its last
        message's place, an answer written back otherwise than it was opened), the next prompt may part from this one
        at the same place again: what both begin with is from now on kept as a beginning in common, which this
        prompt's own does not take the place of. No copy is made for it. Returned, to be let go: those in common of
        which there is one too many now."""
        kept = self._kept.get(key)
        if kept is None or kept.common or not kept.opens or not self._most_common:
            return []
        upto = len(kept.tokens)
        if tuple(tokens[upto:upto + len(kept.opens)]) == kept.opens:
            return []
        kept.common = True
        return self._more_than_most(kept.line)

    def of(self, caller: str) -> list[Kept]:
        """All that is kept of this caller's, no longer kept: their devices are to forget them."""
        return [self._kept.pop(k.key) for k in list(self._kept.values()) if k.caller == caller]

    def put_back(self, kept: Kept) -> None:
        """What ``keep`` let go and its devices still have is kept after all: what was to take its place could not be."""
        self._kept[kept.key] = kept

    def find(self, caller: str, line: Hashable, tokens: Sequence[int]) -> Found | None:
        """The kept beginning a prompt of ``tokens`` on ``line`` starts from best: the most tokens it need not read.
        None where none of the caller's on that line shares at least ``least`` tokens that can be used."""
        best: Found | None = None
        for kept in self._kept.values():
            if kept.caller != caller or kept.line != line:
                continue
            upto = min(shared(kept.tokens, tokens), len(tokens) - 1)  # the last token is read again, for its scores
            if kept.back is not None and len(kept.tokens) - upto > kept.back:
                continue  # it goes back only so many, and more than those are not shared
            if upto >= self._least and (best is None or upto > best.upto):
                best = Found(kept, upto)
        if best is not None:
            best.kept.used = self._clock()
        return best

    def shares(self, caller: str, line: Hashable, tokens: Sequence[int]) -> int:
        """Where a new conversation parts from the caller's earlier ones on ``line``: how many tokens a prompt of
        ``tokens`` begins with alike with one of the caller's kept beginnings, the most of any it parts from before
        that one's own prompt ends, whether or not it can start from that one (``find``). One whose whole prompt it
        begins with is not parted from so: that is the conversation's next turn (which parts from it where its
        answer was written back otherwise, where no later prompt begins) or the same prompt again, and what is kept
        of a read prompt is there for those. The prompt's last token is not counted, being always read."""
        most = 0
        for kept in self._kept.values():
            if kept.caller == caller and kept.line == line:
                alike = shared(kept.tokens, tokens)
                if alike < (kept.prompt or len(kept.tokens)):
                    most = max(most, alike)
        return min(most, len(tokens) - 1)

    def give_way(self, line: Hashable, wanted: int) -> list[Kept]:
        """Those to let go on ``line`` so that ``wanted`` bytes are free for a job, the least lately used first, as
        few as do it (all of them, where all of them do not)."""
        let_go, freed = [], 0
        for kept in sorted((k for k in self._kept.values() if k.line == line), key=lambda k: k.used):
            if freed >= wanted:
                break
            let_go.append(self._kept.pop(kept.key))
            freed += kept.bytes
        return let_go

    def least_used(self, line: Hashable) -> Kept | None:
        """Let go of the one on ``line`` used least lately, for a job its devices had no room for; None if none is."""
        on_line = [k for k in self._kept.values() if k.line == line]
        if not on_line:
            return None
        return self._kept.pop(min(on_line, key=lambda k: k.used).key)

    def forget_line(self, line: Hashable) -> list[Kept]:
        """Every beginning on a line that is no more (laid out again, a device gone): of no use anywhere else."""
        return [self._kept.pop(k) for k in [k for k, kept in self._kept.items() if kept.line == line]]

    def held(self, line: Hashable) -> int:
        return sum(k.bytes for k in self._kept.values() if k.line == line)
