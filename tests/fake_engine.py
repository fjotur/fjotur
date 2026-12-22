"""An engine that needs no model, for testing everything above the engine."""

import struct
import threading

from dataclasses import replace

from fjotur.contract import Array, JobState, LayerState, Output, Sampling, Update, version_after
from fjotur.engine import EngineError, by_a_temperature_alone

LAYERS = 4  # how many layers every fake model has
STATE_BYTES = 8  # what a fake layer is said to remember per token



def choice(history):
    """The fake model's next token: depends on everything read so far."""
    return hash(tuple(history)) % 1000


class FakeEngine:
    """Remembers, per chunk and job, every token read. A chunk that gives
    scores answers with a function of that whole history, so a wrong rewind,
    a job that was not forgotten, or two jobs mixed up all change the answer."""

    def __init__(self, sizes=None, clock=None, cost=None):
        """With ``clock`` and ``cost``, every pass moves the clock forward by
        ``cost(chunk, call number)`` seconds, so timing code can be tested."""
        self.sizes = sizes or {}
        self.loaded, self.history, self.loads, self.steps = set(), {}, [], 0
        self.shared = {}  # job -> whether its writing was allowed to share passes
        self.lanes = {}  # lane -> the chunks last placed in it
        self.started_in = {}  # job -> the lane its work was last started in
        self.clock, self.cost = clock, cost
        self.room = None  # what the fake device says it can hold at most (``room_bytes``); None: it cannot tell

    # -- training: the fake model's one trained number per version of a set of weights. The
    # loss on an example is how far that number is from each token that should follow.

    def _number(self, ref):
        return self.__dict__.setdefault("trained", {}).get((ref.weights, ref.version), 0.0)

    def _targets(self, examples):
        return [float(t) for _, targets in examples for t in targets]

    def train_step(self, ref, examples):
        if ref not in self.loaded:
            raise EngineError("not loaded")
        targets, number = self._targets(examples), self._number(ref)
        slope = sum(2 * (number - t) for t in targets) / len(targets)
        loss = sum((number - t) ** 2 for t in targets) / len(targets)
        return Update(ref.weights, ref.part, ref.version, {"number": Array((1,), "float32", struct.pack("f", slope))},
                      len(targets), loss)

    def evaluate(self, ref, examples):
        targets, number = self._targets(examples), self._number(ref)
        return sum((number - t) ** 2 for t in targets) / len(targets), len(targets)

    def apply(self, ref, updates, rate, expect=None):
        if not updates or not all(update.of(ref) for update in updates):
            raise EngineError("an update is applied to the chunk and version it was computed on")
        if any(key[0].weights == ref.weights and history for key, history in self.history.items()):
            raise EngineError("remembers jobs")
        new = version_after(ref.version, rate, updates)
        if expect is not None and expect != new:
            raise EngineError(f"these updates lead to version {new}, not to {expect}")
        weight = sum(update.positions for update in updates)
        step = sum(struct.unpack("f", u.arrays["number"].data)[0] * u.positions / weight for u in updates)
        self.trained[(ref.weights, new)] = self._number(ref) - rate * step
        self.loaded = {replace(r, version=new) if r.weights == ref.weights and r.version == ref.version else r
                       for r in self.loaded}
        return new

    def load(self, ref):
        if ref.version != "base" and (ref.weights, ref.version) not in self.__dict__.get("trained", {}):
            raise EngineError(f"version {ref.version} is not held here")
        self.loaded.add(ref)
        self.loads.append(ref)
        return self.sizes.get(ref, 10)

    def place(self, lanes, running=None, rooms=None):
        self.lanes = {name: frozenset(refs) for name, refs in lanes.items()}
        self.rooms = dict(rooms or {})
        self.started_in.update({job: lane for (_, job), lane in (running or {}).items()})

    numbers = ("fake", "exact")  # what this engine says it computes with

    def numerics(self, ref):
        return self.numbers

    def used_bytes(self):
        return self.bytes_together(self.loaded)

    def bytes_together(self, refs):
        return sum(self.sizes.get(ref, 10) for ref in set(refs))

    def unload(self, ref):
        self.loaded.remove(ref)
        self.history = {key: h for key, h in self.history.items() if key[0] != ref}

    # A guessing layer of its own on the chunk that gives scores, where a test sets ``drafting``: its drafts are the
    # fake model's own next tokens, wrong from the ``drafts_wrong_from``-th on where that is set. As the engine's
    # layer does, it follows a job only from its first position on and through every pass that brings it ``draft``
    # and the tokens; after one that does not (or writing by ``generate``, or a job put in from elsewhere) it gives
    # that job no drafts until the job is read again from nothing. A fork follows as the job forked from did.
    drafting, drafts_wrong_from = False, None

    def guesses_itself(self, ref):
        return self.drafting and ref.part.gives_scores

    def guessing_bytes(self, ref):
        return (2, 10) if self.guesses_itself(ref) else (0, 0)

    def run(self, ref, job, *, tokens=None, hidden=None, rewind=0, last=1, sampling=Sampling(), with_scores=False,
            lane=None, allowed=None, draft=None, sure_above=0):
        guessing = draft is not None and self.guesses_itself(ref)
        if draft is not None and not guessing:
            raise EngineError("asked for drafts of a chunk with no guessing layer")
        if tokens is not None and hidden is not None and not (sampling.counts or guessing):
            raise EngineError("pass either tokens or a hidden state")  # as the engines that take one or the other answer
        self.__dict__.setdefault("pass_log", []).append((ref, job, tokens is not None and hidden is not None, draft))
        if allowed is not None:  # (as an engine that chooses among no allowed tokens answers)
            raise EngineError("this engine does not choose among allowed tokens: what it writes keeps to no form")
        if ref.part.gives_scores and not getattr(self, "draws_narrowed", False):  # (a part that chooses; a test's engine that says it draws so is taken at its word)
            by_a_temperature_alone(sampling)  # as an engine that draws by a temperature and a seed alone answers
        if lane is not None:
            self.started_in[job] = lane
        if ref not in self.loaded:
            raise EngineError("not loaded")
        history = self.history.setdefault((ref, job), [])
        if rewind:
            del history[-rewind:]
        if self.guesses_itself(ref):
            follows = self.__dict__.setdefault("follows", {})
            seen = draft is not None and (tokens is not None)
            follows[(ref, job)] = seen and (not history or follows.get((ref, job), False))
        new = list(tokens) if tokens is not None else list(struct.unpack(f"{hidden.shape[0]}q", hidden.data))
        history.extend(new)
        self.steps += 1
        if self.clock is not None:
            self.clock.advance(self.cost(ref, self.steps))
        if not ref.part.gives_scores:
            return Output(hidden=Array((len(new),), "int64", struct.pack(f"{len(new)}q", *new)), read=len(history))
        tokens = tuple(choice(history[: len(history) - last + 1 + i]) for i in range(last))
        if not guessing or not draft or not self.follows.get((ref, job)):
            return Output(tokens=tokens, read=len(history))
        guessed = new[len(new) - last + 1:]
        kept = 0
        while kept < last - 1 and tokens[kept] == guessed[kept]:
            kept += 1
        text = history[: len(history) - (last - 1 - kept)] + [tokens[kept]]
        stands, drafts = len(text), []
        for i in range(draft):
            token = choice(text)
            if self.drafts_wrong_from is not None and i >= self.drafts_wrong_from:
                token = (token + 1) % 1000
            drafts.append(token)
            text.append(token)
        return Output(tokens=tokens, read=len(history), drafts=tuple(drafts), sure=(65536,) * draft, drafted_after=stands)

    def generate(self, ref, job, tokens, max_tokens, sampling=Sampling(), stop=(), shared=False, lane=None):
        self.shared[job] = shared
        if lane is not None:
            self.started_in[job] = lane
        feed = list(tokens)
        for _ in range(max_tokens):
            feed = [self.run(ref, job, tokens=feed, **({"draft": 0} if self.guesses_itself(ref) else {})).tokens[0]]
            self.__dict__.get("follows", {})[(ref, job)] = False  # (what it writes by itself, its guessing layer does not follow)
            yield feed[0]
            if feed[0] in stop:
                return

    def rewind(self, ref, job, tokens):
        if tokens:  # (the last none of them is none, not all: ``del history[-0:]`` would empty it)
            del self.history[(ref, job)][-tokens:]

    def _layers(self, ref):
        return range(ref.part.first_layer, LAYERS if ref.part.last_layer is None else ref.part.last_layer)

    def positions(self, ref):
        return getattr(self, "most_positions", None)  # set by a test: the fake model's file holds so many

    def reads_in_pieces(self, ref):
        return getattr(self, "pieces", True)  # every token read is kept by itself, however many a pass holds

    def scored_tokens(self, ref):
        return None

    def table_before(self, ref):
        return getattr(self, "table", None)  # (the layer a table is read before, for whoever sets one up)

    def computes_table(self, ref):
        return getattr(self, "tables", False)

    def tokens_read(self, ref, job):
        return len(self.history.get((ref, job), ()))

    def export_state(self, ref, job):
        """Real contract types, so the state can cross a wire: each layer
        "remembers" the token ids themselves, eight bytes apiece."""
        history = list(self.history[(ref, job)])

        def layer(most):  # (all it read; of a layer said to keep only so many positions, the last of them)
            kept = history if most is None else history[-most:]
            return LayerState(Array((len(kept),), "int64", struct.pack(f"{len(kept)}q", *kept)), Array((0,), "int64", b""))

        last = self.keeps_last(ref)
        return JobState(len(history), {number: layer(last.get(number)) for number in self._layers(ref)}, ref.weights)

    def import_state(self, ref, job, state):
        if state.weights != ref.weights:
            raise EngineError("different model chunk")
        keys = state.layers[self._layers(ref)[0]].keys
        self.history[(ref, job)] = list(struct.unpack(f"{keys.shape[0]}q", keys.data))
        self.__dict__.get("follows", {})[(ref, job)] = False

    def fork(self, ref, job, as_job, upto=None):
        if (ref, job) not in self.history:
            raise EngineError(f"nothing remembered for {job}")
        self.history[(ref, as_job)] = list(self.history[(ref, job)])[:upto]
        follows = self.__dict__.get("follows", {})
        follows[(ref, as_job)] = follows.get((ref, job), False)

    def drop(self, ref, job):
        self.history.pop((ref, job), None)

    def job_bytes(self, ref, job):
        return 8 * len(self.history.get((ref, job), ()))

    def take_back_bytes(self, ref, job):
        return 0

    def given_back(self, ref):
        return getattr(self, "gives_back", None)  # set by a test: as a core that keeps so few to give back

    def goes_back(self, ref):
        return getattr(self, "rests_back", None)  # set by a test: as a core whose jobs at rest go back so far

    def keeps_last(self, ref):
        return {number: most for number, most in getattr(self, "last_kept", {}).items() if number in self._layers(ref)}  # set by a test

    def room_bytes(self):
        return self.room

    def room_by_length(self):
        return getattr(self, "rooms_by_length", None)  # set by a test

    def job_holds_by_layer(self, ref):
        return getattr(self, "holds_by_layer", None)  # set by a test


class Stepped(FakeEngine):
    """Computes only when let: each pass waits for ``let(n)`` to have allowed
    it, so a test decides which device is ahead without any sleeping."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._allowed, self.waiting = threading.Semaphore(0), threading.Event()

    def let(self, passes):
        for _ in range(passes):
            self._allowed.release()

    def run(self, *args, **kwargs):
        self.waiting.set()
        if not self._allowed.acquire(timeout=10):
            raise EngineError("the test never let this pass run")
        return super().run(*args, **kwargs)


class After:
    """A signal that is set from the n-th time it is looked at."""

    def __init__(self, looks):
        self.left = looks

    def is_set(self):
        self.left -= 1
        return self.left <= 0

    def wait(self, timeout=None):
        return self.is_set()



class Choosing(FakeEngine):
    """Also chooses among allowed tokens: each of the fake model's 1000 tokens scores a function of the history and
    the token, the best of all is ``choice``'s, and under a set the best of those in it is chosen."""

    chooses_within = True
    SCORED = 1000

    def scored_tokens(self, ref):
        return self.SCORED

    def run(self, ref, job, *, tokens=None, hidden=None, rewind=0, last=1, sampling=Sampling(), with_scores=False,
            lane=None, allowed=None):
        out = super().run(ref, job, tokens=tokens, hidden=hidden, rewind=rewind, last=last, sampling=sampling,
                          with_scores=with_scores, lane=lane)
        if allowed is None or not ref.part.gives_scores:
            return out
        if len(allowed.at) != last:
            raise EngineError(f"allowed tokens for {len(allowed.at)} positions, where a token is chosen at the last {last}")
        history = self.history[(ref, job)]
        chosen, unmasked = list(out.tokens), []
        for i, which in enumerate(allowed.at):
            if which is None:
                unmasked.append(None)
                continue
            mask = allowed.masks[which].data
            seen = tuple(history[: len(history) - last + 1 + i])
            score = lambda t: 4096 if t == choice(seen) else hash((seen, t)) % 4096  # noqa: E731
            within = [t for t in range(self.SCORED) if mask[t >> 3] >> (t & 7) & 1]
            if not within:
                raise EngineError("no token is allowed")
            best = max(within, key=score)
            chosen[i] = best
            unmasked.append((choice(seen), 4096, score(best)))
        return replace(out, tokens=tuple(chosen), unmasked=tuple(unmasked))
