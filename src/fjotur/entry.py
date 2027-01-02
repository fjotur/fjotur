"""The entry: the one place a user hands work to.

A request names a model and carries a prompt as text, or a conversation so
far as a list of messages. The entry checks it,
gives it a job id, turns the text into tokens, puts the job in that model's
line, and gives the answer back as text while it is written. It keeps a
record of what the user saw: when the request arrived, when the first text
came out, when it ended and who wrote it.

It computes nothing and knows nothing about devices. The line of each model,
how text becomes tokens, job ids and the clock are all given to it.

Scope: whole requests in this process. Every request is a complete prompt;
nothing is remembered between requests. The network-facing server in front
of this is ``entry_http``.
"""

from __future__ import annotations

import datetime
import threading
from collections import deque
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

from .call_grammar import CallsWithin, Masks
from .contract import Sampling
from .jobs import JobQueue, Reading
from .thinking import ANSWER, CALL, THINKING, Sorting
from .thinking_limit import CLOSING, ThinkingWithin
from .tool_answers import Lengths
from .tool_calls import CallFormat, call_of

KINDS = ("interactive", "batch")
EQUIVALENCE = ("distribution", "quality")
ROLES = ("system", "user", "assistant", "tool")
NO_LIMIT = -1  # as a request's ``thinking_limit``: its thinking is not ended for it, whatever is usual for its model
KEPT_RECORDS = 10_000  # records of the latest requests kept in memory; ``on_record`` is told of every one


class Refused(Exception):
    """The request cannot be taken as it stands."""


CALL_ROOM = 256  # tokens kept for a required call where the thinking would run on to the answer's limit


class TooLong(Refused):
    """The prompt fills every position the model is served for, leaving no room to answer: with both numbers, for
    each format to say it as its clients read it."""

    def __init__(self, model: str, tokens: int, context: int, back: tuple[int, float] | None = None) -> None:
        """``back``: where the model is served for more again later (a machine lent only in its hours), how many
        positions and from when, in seconds since the epoch."""
        super().__init__(f"the prompt is {tokens} tokens; {model!r} is served here for at most {context}, "
                         "the prompt and the answer together" + (f"; for up to {back[0]} again from {said_at(back[1])}" if back else ""))
        self.model, self.tokens, self.context, self.back = model, tokens, context, back


def said_at(at: float) -> str:
    """A time as a reader anywhere can tell it: this machine's clock, with its offset from UTC."""
    when = datetime.datetime.fromtimestamp(at).astimezone()
    offset = when.strftime("%z")
    return f"{when:%Y-%m-%d %H:%M} (UTC{offset[:3]}:{offset[3:]})"


class Codec(Protocol):
    """How one model's text and tokens correspond.

    A model that thinks before it answers also has ``thinking`` ("optional":
    it can be asked not to; "always": it cannot) and ``sorting(prompt)``
    (how to tell its thinking from its answer: ``thinking.Sorting``), and
    its ``encode`` takes ``thinking`` (False: leave the thinking out). A
    codec without them is one of a model that does not think. One that knows
    how many of a prompt's last tokens open the answer says so with
    ``opening(tokens, ...)``, asked as ``encode`` was; one that knows how many
    of its first tokens any conversation with the same instructions and tools
    begins with, with ``begins(prompt, tokens, ...)``, asked so too."""

    end_tokens: Collection[int]  # writing one of these ends the answer

    def encode(self, prompt: str | Sequence[Mapping[str, str]]) -> Sequence[int]:
        """The tokens the model should read, ready to be answered: for one
        user message given as text, or for a conversation given as messages
        (each with a "role" and a "content")."""
        ...

    def decode(self, tokens: Sequence[int]) -> str: ...


@dataclass(frozen=True)
class Model:
    """A model served here. ``context``: how many positions one request may fill, the prompt and the answer
    together; what the devices were planned to remember for each job."""

    line: JobQueue
    codec: Codec
    context: int
    back: tuple[int, float] | None = None  # served for more again later: how many positions, from when (``TooLong``)


@dataclass(frozen=True)
class Record:
    """What happened to one request, as seen from here.

    by_helper: whether a helper wrote the answer; ``None`` if nothing came out.
    outcome: "done", "failed" or "abandoned" (the reader stopped reading).
    """

    job: str
    model: str
    kind: str
    equivalence: str
    prompt_tokens: int
    arrived: float
    first_text: float | None
    ended: float
    tokens: int
    by_helper: bool | None
    outcome: str
    max_tokens: int = 0
    # Where tools were given: "within" (each call written within its grammar; with the parameters whose pattern it
    # does not read, written as any string) or "read after" (written freely, read
    # once written: the model's way of calling has no grammar here, or the device that chooses its tokens does not
    # choose within one); with the tokens chosen under a grammar, how many went against what the model would have
    # written, and by how much at most (2^-12 of a score).
    calls: str = ""
    chosen_under: int = 0
    against: int = 0
    most_against: int = 0
    # The way it came in (``request_log.VIA``), as the server that took it said; and how many tokens of its prompt
    # were not read again, its line having begun from a beginning it kept.
    via: str = ""
    cached_tokens: int = 0
    # After how many tokens the thinking was ended for the model, having run to the length the request gave it
    # (``thinking_limit``); None where the model ended it by itself, or never did.
    thinking_ended_at: int | None = None


@dataclass(frozen=True)
class Thought:
    """Text a model wrote while thinking, before its answer: given apart from the answer."""

    text: str


class _Said:
    """Tokens of one text, given out as text as they come.

    The whole text is decoded each time and the new part given: tokens do
    not map to text one by one. Text that ends in half a character is held
    back until the rest of the character has been written."""

    def __init__(self, codec: Codec) -> None:
        self._codec, self.tokens, self._sent = codec, [], ""

    def more(self, final: bool) -> str:
        text = self._codec.decode(self.tokens)
        if not final and text.endswith("�"):
            return ""
        if not text.startswith(self._sent):
            if final:
                # Later tokens changed text that was already shown. It cannot be
                # taken back, and patching the tail would show something wrong.
                raise ValueError("the answer no longer starts with the text already given")
            return ""
        piece, self._sent = text[len(self._sent):], text
        return piece


class Reply:
    """The answer to one request, in the order it is written: pieces of the answer as text, and, for a model that
    thinks, pieces of its thinking as ``Thought``. The marks around the thinking are in neither. Before any of them
    there may be ``Reading``: how far the prompt has been read (``JobQueue``'s ``read_in``)."""

    def __init__(self, entry: Entry, answer, codec: Codec, about: dict, sorting: Sorting | None = None,
                 within: CallsWithin | None = None, limited: ThinkingWithin | None = None) -> None:
        """``sorting``: how to tell the model's thinking from its answer; without it, everything is answer. ``within``:
        its calls written within their grammar, whose counts go into the record. ``limited``: its thinking held to a
        length."""
        self._limited = limited
        self._entry, self._answer, self._codec, self._about, self._within = entry, answer, codec, about, within
        self._said, self._thought, self._sorting, self._thinking = _Said(codec), _Said(codec), sorting, False
        self._written, self._ready = 0, deque()
        self._first_text, self._by_helper, self._over = None, None, False
        self._calls: list[tuple[int, str, list[int]]] = []  # (message, tool, its tokens): calls the sorting told apart
        self._ending = threading.Lock()
        self.job: str = about["job"]
        self.prompt_tokens: int = about["prompt_tokens"]

    @property
    def tokens(self) -> int:
        """Tokens written so far, the thinking and its marks too, not counting the one that ended it."""
        return self._written

    @property
    def cached_tokens(self) -> int:
        """Tokens of the prompt that were not read again: its line began from a beginning it kept (``starts``)."""
        return getattr(self._answer, "reused", 0)

    @property
    def thought_tokens(self) -> int:
        """Of those, the tokens of what the model wrote while thinking (not its marks)."""
        return len(self._thought.tokens)

    @property
    def thinking_ended_at(self) -> int | None:
        """After how many tokens the thinking was ended for the model, having run to the length the request gave it;
        None where it was not (so far)."""
        return self._limited.ended_at if self._limited is not None else None

    @property
    def served_by(self) -> dict | None:
        """Who wrote the answer, where the model's answer can say (a pool's): devices and their layers, helpers."""
        return getattr(self._answer, "served_by", None)

    @property
    def hit_the_limit(self) -> bool:
        """Whether the answer was cut at ``max_tokens`` and did not end by itself, or was cut before it, where the
        positions of the layout end that it was written on (one made since the request was taken, for fewer: ``most``)."""
        most = getattr(self._answer, "most", None)
        return self._written >= (self._about["max_tokens"] if most is None else min(most, self._about["max_tokens"]))

    def __iter__(self) -> Reply:
        return self

    def _end(self, outcome: str) -> None:
        with self._ending:  # read on one thread, it may be closed from another (its caller went away): ended once
            if self._over:
                return
            self._over = True
        if self._within is not None:
            self._about.update(chosen_under=self._within.chosen_under, against=self._within.against,
                               most_against=self._within.most_against)
        self._about["cached_tokens"] = self.cached_tokens
        self._about["thinking_ended_at"] = self.thinking_ended_at
        self._entry._ended(self._about, self._first_text, self._written, self._by_helper, outcome)

    def _give(self, said: _Said, final: bool) -> None:
        piece = said.more(final)
        if piece:
            if self._first_text is None:
                self._first_text = self._entry._clock()
            self._ready.append(Thought(piece) if said is self._thought else piece)

    def _take(self) -> None:
        """Read one more token, and make ready what it lets be given."""
        try:
            item = next(self._answer)
        except StopIteration:
            try:
                self._give(self._thought, final=True)
                self._give(self._said, final=True)
                if self._calls:
                    self._ready.append(Calls([call_of(tool, self._codec.decode(tokens).strip()) for _, tool, tokens in self._calls]))
            except ValueError:
                self._end("failed")
                raise
            self._end("done")
            return
        except BaseException:
            self._end("failed")
            raise
        if isinstance(item, Reading):
            self._ready.append(item)
            return
        token, by_helper = item
        self._by_helper = by_helper
        if token in self._codec.end_tokens:
            return
        self._written += 1
        try:
            kind = self._sorting.sort(token) if self._sorting is not None else ANSWER
            if self._thinking and kind != THINKING:
                self._give(self._thought, final=True)  # the thinking has ended (for now): all of it is given
            self._thinking = kind == THINKING
            if kind == CALL:
                message = self._sorting.message
                if not self._calls or self._calls[-1][0] != message:
                    self._calls.append((message, self._sorting.recipient, []))
                self._calls[-1][2].append(token)
            elif kind is not None:
                said = self._thought if kind == THINKING else self._said
                said.tokens.append(token)
                self._give(said, final=False)
        except ValueError:
            self._end("failed")
            raise

    def __next__(self) -> str | Thought | Reading:
        while not self._ready:
            if self._over:
                raise StopIteration
            self._take()
        return self._ready.popleft()

    def close(self, outcome: str = "abandoned") -> None:
        """Stop reading; the job is stopped wherever it is. ``outcome``: what the record says (``done`` when it ended
        where it was asked to, at a stop string)."""
        if not self._over:
            self._end(outcome)  # first: the thread reading it, woken by the close, then ends nothing a second time
            self._answer.close()


def _check_message(message) -> None:
    """A message as OpenAI sends one: a role and its text; an assistant's may carry the calls it made (its text then
    may be null) and what it wrote while thinking (``reasoning_content``, as the entry gives it), and a tool's says
    which call it answers."""
    if not isinstance(message, Mapping) or message.get("role") not in ROLES:
        role = message.get("role") if isinstance(message, Mapping) else None
        raise Refused(f"unknown role {role!r}; one of {ROLES}")
    allowed = {"role", "content", "name"} | ({"tool_calls", "reasoning_content"} if message["role"] == "assistant" else set()) | (
        {"tool_call_id"} if message["role"] == "tool" else set())
    if set(message) - allowed:
        raise Refused(f"a {message['role']} message carries {sorted(set(message) - allowed)}, which is not read here")
    if not isinstance(message.get("reasoning_content", ""), str):
        raise Refused("reasoning_content is the text the model wrote while thinking")
    calls = message.get("tool_calls")
    if calls is not None and (not isinstance(calls, list) or not all(
            isinstance(c, Mapping) and isinstance(c.get("function"), Mapping) and isinstance(c["function"].get("name"), str) for c in calls)):
        raise Refused("tool_calls is a list of calls, each a function with its name")
    if any(not isinstance(said, str | None) for said in (message.get("tool_call_id"), *(c.get("id") for c in calls or ()))):
        raise Refused("a call's id, and the tool_call_id that answers it, are text")
    if not isinstance(message.get("content"), str) and not (calls and message.get("content") is None):
        raise Refused("a message is a role and a content, both text")


def _effort(model: str, codec, effort: str | None) -> dict:
    """What a codec is asked so that the model thinks as hard as was said: nothing where nothing was."""
    if effort is None:
        return {}
    efforts = getattr(codec, "efforts", ())
    if effort not in efforts:
        raise Refused(f"{model!r} takes {', '.join(efforts)} as its reasoning_effort, not {effort!r}" if efforts
                      else f"{model!r} is not told how hard to think; send the request without reasoning_effort")
    return {"effort": effort}


def _check_tools(tools) -> None:
    if not isinstance(tools, Sequence) or isinstance(tools, str) or not tools or not all(
            isinstance(t, Mapping) and t.get("type") == "function" and isinstance(t.get("function"), Mapping)
            and isinstance(t["function"].get("name"), str) for t in tools):
        raise Refused("tools is a list of functions, each {type: function, function: {name, description, parameters}}")
    for tool in tools:
        said = tool["function"].get("parameters")
        if not isinstance(said, Mapping | None) or not isinstance((said or {}).get("properties"), Mapping | None):
            raise Refused(f"{tool['function']['name']}: a function's parameters are a JSON schema of an object, its properties an object too")


def _named(choice, tools: Sequence[Mapping]) -> str | None:
    """The function a request's ``tool_choice`` names, or None (it names none)."""
    if choice in ("auto", "required"):
        if choice == "required" and not tools:
            raise Refused("tool_choice required needs tools")
        return None
    name = ((choice or {}).get("function") or {}).get("name") if isinstance(choice, Mapping) else None
    if not isinstance(choice, Mapping) or choice.get("type") != "function" or not isinstance(name, str):
        raise Refused("tool_choice is auto, required, or {type: function, function: {name}}")
    if name not in {t["function"]["name"] for t in tools}:
        raise Refused(f"tool_choice names {name!r}, which is not among the tools")
    return name


@dataclass(frozen=True)
class Calls:
    """The calls the model made to its tools, as OpenAI's ``tool_calls``: the end of its answer."""
    calls: list


class CallsAt:
    """A reply whose answer may end in calls to tools: the text before the first call is given as it comes, what
    follows is held and read at the end into ``Calls``. Calls that cannot be read are given as the text they were,
    unless they were written within their grammar (``kept``): then the complete ones are calls and what follows them
    text, and a call cut short is not given at all (the answer says it hit its limit)."""

    def __init__(self, reply, calls: CallFormat, tools: Sequence[Mapping] = (), kept: bool = False) -> None:
        """``kept``: the calls were written within their grammar, so every complete one reads back: what the model
        wrote after them is given as text, and a call cut short by ``max_tokens`` is given neither as a call nor as
        text."""
        self._reply, self._format, self._tools, self._kept = reply, calls, list(tools), kept
        self._keep = len(calls.opening) - 1
        self._pieces = self._read()

    def __getattr__(self, name):
        return getattr(self._reply, name)

    def __iter__(self):
        return self

    def __next__(self):  # an iterator, as a reply is: whoever reads its first piece ahead reads it with next()
        return next(self._pieces)

    def _read(self):
        held, calling = "", False
        for piece in self._reply:
            if not isinstance(piece, str):
                yield piece
                continue
            held += piece
            if calling:
                continue
            at = self._format.start(held)
            if at >= 0:
                calling = True
                if at:
                    yield held[:at]
                held = held[at:]
            elif len(held) > self._keep:
                yield held[:len(held) - self._keep]
                held = held[len(held) - self._keep:]
        if calling:
            calls = self._format.read(held, self._tools)
            if calls:
                yield Calls(calls)
                return
            if self._kept:
                # Written within their grammar, every call that was completed reads back: what follows the last one
                # (the model's own writing after its calls) is text. A call cut short is not given at all. The end of
                # the last one is not always the last mark that closes a call: the model may write one more after it.
                mark = getattr(self._format, "CLOSE", "")
                at, calls = held.rfind(mark) if mark else -1, None
                while at >= 0 and not (calls := self._format.read(held[:at + len(mark)], self._tools)):
                    at = held.rfind(mark, 0, at)
                end = at + len(mark)
                if calls:
                    yield Calls(calls)
                    held = held[end:].lstrip("\n")
                    cut = self._format.start(held)
                    if cut >= 0:
                        held = held[:cut]  # a call begun after them and cut short: not given
                elif getattr(self._reply, "hit_the_limit", False):
                    return
        if held:
            yield held


class StopAt:
    """A reply that ends at the first of some strings in its answer (not in its thinking): the text before it is given,
    the string is not, and the job is stopped there. Text that might be the start of one is held back until it is
    known not to be. Everything else is the reply's."""

    def __init__(self, reply, stops: Sequence[str]) -> None:
        self._reply, self._stops = reply, tuple(stops)
        self._held, self.stopped, self.stopped_by = "", False, None  # stopped_by: the string it ended at
        self._keep = max(len(s) for s in self._stops) - 1
        self._pieces = self._read()

    def __getattr__(self, name):
        return getattr(self._reply, name)

    def __next__(self):
        return next(self._pieces)

    @property
    def hit_the_limit(self) -> bool:
        return not self.stopped and self._reply.hit_the_limit

    def __iter__(self):
        return self

    def _read(self):
        for piece in self._reply:
            if isinstance(piece, str):
                self._held += piece
                found = sorted((i, n, s) for n, s in enumerate(self._stops) if (i := self._held.find(s)) >= 0)
                if found:
                    self.stopped, self.stopped_by = True, found[0][2]
                    before = self._held[:found[0][0]]
                    self._held = ""
                    if before:
                        yield before
                    self._reply.close("done")  # it ended where it was asked to
                    return
                if len(self._held) > self._keep:
                    give, self._held = self._held[:len(self._held) - self._keep], self._held[len(self._held) - self._keep:]
                    yield give
            else:
                yield piece
        if self._held:
            yield self._held
            self._held = ""


class Entry:
    def __init__(self, models: Mapping[str, Model], new_id: Callable[[], str], clock: Callable[[], float],
                 calls_within: bool = True, on_record: Callable[[Record], None] | None = None,
                 tool_answers: Mapping[str, Lengths] | None = None) -> None:
        """``calls_within``: False writes every call freely and reads it once written ("read after"), where it could
        be kept to its grammar: to set the two against each other, or to stop keeping calls to a grammar that
        misbehaves without taking tools away. ``on_record``: told of each request's record as it ends (``records``
        holds them too, within this process only). ``tool_answers``: by model, how long the thinking may be in an
        answer to a request with tools that does not say (none given: as long as the model likes)."""
        self._tool_answers = dict(tool_answers or {})
        self._models, self._new_id, self._clock = dict(models), new_id, clock
        self._calls_within, self._on_record = calls_within, on_record
        self.records: list[Record] = []  # the latest (``KEPT_RECORDS``): a front that runs for weeks keeps no more
        self._masks: dict[tuple[str, int], Masks] = {}  # per model and length of a set: kept, they only grow
        self._masks_lock = threading.Lock()
        self._open: dict[str, tuple[str, int]] = {}  # job -> its model, and the positions it may fill, until it ends
        self._open_lock = threading.Lock()
        self._turned_away: set[str] = set()  # callers that may no longer ask (``turn_away``)

    def turn_away(self, caller: str) -> None:
        """Take nothing more from this caller for as long as this entry runs: it is no longer a member."""
        self._turned_away.add(caller)

    def turned_away(self, caller: str) -> bool:
        return caller in self._turned_away

    def submit(
        self,
        model: str,
        prompt: str | Sequence[Mapping[str, str]],
        *,
        kind: str,
        equivalence: str,
        max_tokens: int | None,
        sampling: Sampling = Sampling(),
        thinking: bool | None = None,
        effort: str | None = None,
        thinking_limit: int | None = None,
        behind: int = 0,
        machines: Collection[str] | None = None,
        tools: Sequence[Mapping] | None = None,
        tool_choice: str | Mapping = "auto",
        unlisted: Collection[str] = (),
        via: str = "",
        caller: str = "",
    ) -> Reply:
        """Take a request, or raise ``Refused``. ``prompt`` is one user
        message as text, or the conversation so far as messages.

        kind: "interactive" (this request is never answered later than the
            main line alone would) or "batch" (held to an average over the
            batch; the dispatch rule may run it in ways that are faster on
            average but can be slower for one request). The rule is told.
        equivalence: "distribution" or "quality". Recorded; nothing built so
            far behaves differently for the two.
        thinking: False asks a model that may answer without thinking first
            to do so; True, that it think. ``None`` takes the model's own
            default. Asked of a model that cannot do it, it is refused: not
            to think, of one that always thinks; to think, of one that never
            does.
        effort: how hard to think, one of the words its codec says it takes
            (``efforts``); any other is refused. ``None``: its own default.
        thinking_limit: how many tokens the thinking may be. Where the model is
            still thinking then, a sentence that ends the thinking and the
            mark that closes it are written for it (given and counted as
            thinking), and it goes on with its answer
            (``Reply.thinking_ended_at`` says where). ``None``: with tools,
            what is usual for the model (``tool_answers``), if anything is.
            ``NO_LIMIT``, or a length that leaves no room for an answer
            after it: the model ends its thinking by itself. Nothing for a model that does not think, or
            whose thinking is not closed by a token of its own. Such an
            answer is written by the main line alone, with nothing guessed.
        behind: for a batch request, how many more of the same batch the
            caller holds and will send after this one. The rule weighs giving
            batch work to slower devices by how much of the batch is left.
        machines: the only machines the request's content may go to (what
            its batch's approval allowed); ``None``: any of the pool's.
        tools: the functions the model may call, as OpenAI gives them; its
            calls come back as ``Calls`` (``CallsAt``). Refused for a model
            whose way of calling is not read here.
        tool_choice: as OpenAI gives it: "auto" (the model calls a tool or
            not), "required" (it calls one), or {type: function, function:
            {name}} (it calls that one). A call is required by writing its
            opening for the model where its answer begins, and that one by
            writing the call within the grammar of that function alone: so
            refused where its calls are not written within their grammar.
        via: the way the request came in (``request_log.VIA``), kept in
            its record.
        unlisted: names of tools the model may call that are not written
            where the tools are listed for it: a client that puts a tool's
            definition into the conversation only when it is asked for (as
            Claude Code does with ``defer_loading``). Their calls are allowed
            and read as any other's.
        """
        if kind == "training":
            raise NotImplementedError("training is not built: the entry takes interactive and batch requests only")
        if kind not in KINDS:
            raise Refused(f"unknown kind of work {kind!r}; one of {KINDS}")
        if equivalence not in EQUIVALENCE:
            raise Refused(f"unknown equivalence level {equivalence!r}; one of {EQUIVALENCE}")
        if model not in self._models:
            raise Refused(f"no model called {model!r} is served here")
        if max_tokens is not None and max_tokens < 1:
            raise Refused("max_tokens must be at least 1")
        if thinking_limit is not None and thinking_limit < 0 and thinking_limit != NO_LIMIT:
            raise Refused("the thinking cannot be held to fewer than 0 tokens")
        if behind and kind != "batch":
            raise Refused("behind is said of batch work only: an interactive request is never given to a slower device")
        target = self._models[model]
        if not isinstance(prompt, str):
            for message in prompt:
                _check_message(message)
            if prompt and prompt[-1]["role"] not in ("user", "tool"):
                raise Refused("the last message must be the user's or a tool's: that is what gets answered")
        if tools is not None:
            _check_tools(tools)
            if getattr(target.codec, "calls", None) is None:
                raise Refused(f"{model!r}: how it calls tools is not read here yet; send the request without tools")
        named = _named(tool_choice, tools or ())
        if sampling.narrowed and not getattr(target.line, "draws_narrowed", lambda: False)():
            raise Refused(f"{model!r}: the devices serving it now do not draw with top_k, top_p or penalties; "
                          "send the request without them")
        thinks = getattr(target.codec, "thinking", None)
        if thinking is True and thinks is None:
            raise Refused(f"{model!r} does not think before it answers")
        if thinking is False and thinks == "always":
            raise Refused(f"{model!r} always thinks before it answers; its thinking cannot be turned off")
        asked = {"thinking": thinking} if thinks == "optional" and thinking is not None else {}
        asked.update(_effort(model, target.codec, effort))
        shown = [t for t in tools or () if t["function"]["name"] not in unlisted]
        if shown:
            asked["tools"] = shown
        try:
            tokens = list(target.codec.encode(prompt, **asked)) if prompt else []
        except ValueError as error:  # what the model's chat format cannot write (one of its own marks in a message, say)
            raise Refused(f"{model!r}: {error}") from None
        if not tokens:
            raise Refused("the prompt is empty")
        opens = getattr(target.codec, "opening", None)
        opening = opens(tokens, **asked) if opens is not None else 0
        begun = getattr(target.codec, "begins", None)
        begins = begun(prompt, tokens, **asked) if begun is not None else 0
        # As vLLM does: a prompt that leaves no room for an answer is refused; an answer that would not fit is cut
        # where the context ends, and says it was cut (it hit its limit), as one cut at max_tokens does. With no
        # max_tokens the answer may run until the context ends.
        if len(tokens) >= target.context:
            raise TooLong(model, len(tokens), target.context, target.back)
        room = target.context - len(tokens)
        max_tokens = room if max_tokens is None else min(max_tokens, room)
        # The id is made here and never taken from the caller: devices key state by it.
        about = {
            "job": self._new_id(), "model": model, "kind": kind, "equivalence": equivalence,
            "prompt_tokens": len(tokens), "arrived": self._clock(), "max_tokens": max_tokens, "via": via,
        }
        if sampling.counts and sampling.counted_from is None:  # a penalty counts what this answer writes, not the prompt
            sampling = replace(sampling, counted_from=len(tokens))
        must = tool_choice != "auto"
        within = self._within(model, target, tokens, tools, must, named, max_tokens) if tools and self._calls_within else None
        if must and within is None:
            raise Refused(f"{model!r}: a call cannot be required here, as its calls are not written within their "
                          "grammar; send tool_choice auto")
        if tools:
            loose = getattr(within.grammar, "loose", ()) if within is not None else ()
            about["calls"] = ("within" + (f" (pattern not held: {', '.join(loose)})" if loose else "")
                              + (f", {named or 'a call'} required" if must else "")) if within is not None else "read after"
        if thinking_limit is None and shown and model in self._tool_answers:
            thinking_limit = self._tool_answers[model].thinking(max_tokens, via)
        limited = self._limited(target, tokens, None if thinking_limit == NO_LIMIT else thinking_limit, max_tokens, within) if thinking is not False else None
        kept_to = limited if limited is not None else within
        answer = target.line.submit(
            about["job"], tokens, max_tokens, sampling, stop=target.codec.end_tokens, kind=kind,
            **({"behind": behind} if behind else {}),
            **({"machines": machines} if machines is not None else {}),
            **({"within": kept_to} if kept_to is not None else {}),
            # What its length was held to above: a line laid out for fewer positions since then holds it to those.
            **({"taken_for": target.context} if hasattr(target.line, "context") else {}),
            **({"caller": caller} if caller else {}),
            **({"opening": opening} if opening else {}),
            **({"begins": begins} if begins else {}),
        )
        with self._open_lock:
            self._open[about["job"]] = (model, len(tokens) + max_tokens)
        sorting = getattr(target.codec, "sorting", None)
        reply = Reply(self, answer, target.codec, about, sorting=sorting(tokens) if sorting is not None else None,
                      within=within, limited=limited)
        return CallsAt(reply, target.codec.calls, tools, kept=within is not None) if tools else reply

    @staticmethod
    def _limited(target: Model, prompt: Sequence[int], most: int | None, max_tokens: int,
                 calls: CallsWithin | None) -> ThinkingWithin | None:
        """The answer's thinking held to ``most`` tokens, around its ``calls``; None where nothing is to be held."""
        thinking, plain = getattr(target.codec, "format", None), getattr(target.codec, "plain", None)
        closes = thinking.answer_after() if thinking is not None else None
        if most is None or plain is None or not closes or getattr(target.codec, "thinking", None) is None:
            return None
        closing = [*plain(CLOSING), min(closes)]
        if not ThinkingWithin.fits(most, closing, max_tokens):
            return None
        return ThinkingWithin(most, closing, max_tokens, thinking.thinks(prompt), lambda: target.codec.sorting(prompt), calls)

    def _within(self, model: str, target: Model, prompt: Sequence[int], tools: Sequence[Mapping], must: bool = False,
                named: str | None = None, max_tokens: int = 0) -> CallsWithin | None:
        """The answer's calls written within their grammar, where they can be here: the model's way of calling has
        a grammar, its tokenizer's tokens are read as bytes, and the device that chooses its tokens chooses within a
        set (``scored``, the length of one, is the model's). None otherwise: its calls are read once written.
        ``must``: a call is required (``named``: of that function, whose grammar alone it is written within); None
        also where the model's thinking is not closed by a token of its own, after which the call would begin. Its
        thinking is then closed for it where ``CALL_ROOM`` tokens of ``max_tokens`` are left (half, of a small one)."""
        grammar_of = getattr(target.codec.calls, "grammar", None)
        spelled_of = getattr(target.codec, "spelled", None)
        scored = getattr(target.line, "scored", None)
        chooses = getattr(target.line, "chooses_within", None)
        if grammar_of is None or spelled_of is None or scored is None or chooses is None or not chooses():
            return None
        with self._masks_lock:
            masks = self._masks.get((model, scored))
            if masks is None:
                spelled = spelled_of()
                if spelled is None:
                    return None
                try:
                    masks = self._masks[(model, scored)] = Masks(*spelled, scored)
                except ValueError:
                    return None
        try:
            calls = target.codec.calls
            opens = masks.tokens.index((getattr(calls, "begins", None) or calls.opening).encode())
            ends_text = [masks.tokens.index(mark.encode()) for mark in [getattr(calls, "ends_text", None)] if mark]
            grammar = grammar_of([t for t in tools if t["function"]["name"] == named] if named else tools)
        except ValueError:  # the opening is not a token of its own; a name no grammar is made for
            return None
        sorting = getattr(target.codec, "sorting", None)
        thinking = getattr(target.codec, "format", None)
        closes = thinking.answer_after() if thinking is not None else frozenset()
        if must and closes is None:
            return None
        return CallsWithin(grammar, masks, opens, (lambda: sorting(prompt)) if sorting is not None else None, must=must,
                           thinks=thinking is not None and thinking.thinks(prompt), closes=closes or frozenset(),
                           reserve=min(CALL_ROOM, max_tokens // 2), ends_text=ends_text)

    def thinks(self, model: str) -> str | None:
        """Whether a served model thinks before it answers: "optional" (it may be asked not to), "always", or None."""
        if model not in self._models:
            raise Refused(f"no model called {model!r} is served here")
        return getattr(self._models[model].codec, "thinking", None)

    def context(self, model: str) -> int:
        """How many positions a served model is served for, the prompt and the answer together."""
        if model not in self._models:
            raise Refused(f"no model called {model!r} is served here")
        return self._models[model].context

    def warmth(self, model: str) -> dict | None:
        """Where a model stands in loading on its devices, for a line that loads it only when asked (``Warmth.said``:
        its state, and while warming each device's bytes done of how many); None for one that does not say."""
        if model not in self._models:
            return None
        warmth = getattr(self._models[model].line, "warmth", None)
        return warmth.said() if warmth is not None else None

    def load_ahead(self, model: str) -> str | None:
        """Someone is about to ask this model: it starts loading where it is let go while no one asks. Returns where it
        then stands ("cold", "warming", "warm"); None for a line that does not say. Nothing of what is to be asked is
        taken here, nor written down."""
        if model not in self._models:
            raise Refused(f"no model called {model!r} is served here")
        ahead = getattr(self._models[model].line, "load_ahead", None)
        return ahead() if ahead is not None else None

    def set_context(self, model: str, tokens: int, back: tuple[int, float] | None = None) -> None:
        """Serve ``model`` for ``tokens`` positions from the next request on: its devices were laid out for them (or
        will be laid out for no more soon). ``back``: served for more again later, how many and from when."""
        if model not in self._models:
            raise Refused(f"no model called {model!r} is served here")
        self._models[model] = replace(self._models[model], context=tokens, back=back)

    def longest_open(self, model: str) -> int:
        """The most positions a request to ``model`` not ended yet may fill, its prompt and its answer's limit
        together: 0 when none is open."""
        with self._open_lock:
            return max((need for name, need in self._open.values() if name == model), default=0)

    def count(self, model: str, prompt: str | Sequence[Mapping[str, str]], thinking: bool | None = None,
              tools: Sequence[Mapping] | None = None, effort: str | None = None) -> tuple[int, int]:
        """How many positions ``prompt`` fills as the model would read it (its template, ``thinking``, ``tools`` and
        ``effort`` as ``submit`` takes them), and how many it is served for: nothing is computed, and nothing is kept."""
        if model not in self._models:
            raise Refused(f"no model called {model!r} is served here")
        target = self._models[model]
        asked = {"thinking": thinking} if getattr(target.codec, "thinking", None) == "optional" and thinking is not None else {}
        asked.update(_effort(model, target.codec, effort))
        if tools is not None:
            _check_tools(tools)
            if getattr(target.codec, "calls", None) is None:
                raise Refused(f"{model!r}: how it calls tools is not read here yet; send the request without tools")
            asked["tools"] = list(tools)
        return len(target.codec.encode(prompt, **asked)), target.context

    def _ended(self, about: dict, first_text, tokens: int, by_helper, outcome: str) -> None:
        with self._open_lock:
            self._open.pop(about["job"], None)
        record = Record(**about, first_text=first_text, ended=self._clock(), tokens=tokens, by_helper=by_helper, outcome=outcome)
        self.records.append(record)
        if len(self.records) > 2 * KEPT_RECORDS:  # let go of the older half at once, not one at a time
            del self.records[:-KEPT_RECORDS]
        if self._on_record is not None:
            self._on_record(record)
