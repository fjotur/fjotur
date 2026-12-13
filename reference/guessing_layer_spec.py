"""The layer a model carries for guessing at tokens to come (``guessing_layer``), in whole numbers.

It is written for one whole-number model, and reads that model's token table, its scores' weights and the streams
that model leaves: its arrays say which model ("of": the model's ``integer_spec.digest_of``), and it is refused
beside another. Its arrays are those of a model of one layer (``integer_spec``: the layer's weights and grids, the
mixing before the scores, the tables of turnings by the layer's own angle), without a token table or scores'
weights of its own, and, for what enters the layer ("enter."):

- "enter.kind": which way of entering this is, one number. 1 is the one below, the only one known; a file that
  says another is refused;
- "enter.in.f": the grids of what comes in: the token's row (the model's grid for a token's row), the model's
  streams (its grid after its last layer), and this layer's own streams, which a guess further on reads in the
  model's place (its grid after its two steps);
- "enter.floor": for each of those three, the original's small number under the root on that grid, and its root
  (``integer_spec.under_the_root``);
- the token's row is brought to length one ("enter.x.f": the grids of the token's and of the streams', all the
  streams as one row) and multiplied by 12-bit gains with one power-of-two scale ("enter.token.G",
  "enter.stream.G", "enter.G.f"), onto a 16-bit grid ("enter.g.f"); the root of how many numbers a row has, which
  a mean takes and a length does not, is in the gains;
- the token's row is summed by one matrix ("enter.token") and each stream by another ("enter.stream"), each sum
  put on the grid the layer's streams begin on ("resid.f"[0]); every stream's entering is its own sum and the
  token's, cut off at the stream's limit.

From there it is a layer as the model's own are, and ``integer_spec.Reference`` computes it. Guessing further on is
as ``guessing_layer`` says: a guess is the position it would stand at in the text gone on with the guesses, turned
as that position, entering by this layer's own stream, and looking at what that position would look at
(``integer_spec.Choosing``, of the positions read up to where it started, the guesses before it and itself). So
whoever computes the layer may read a guess as a position like any other, to be taken back.
"""

import math
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import guessing_layer as plain  # noqa: E402
import integer_spec as spec  # noqa: E402

F, shift = plain.F, spec.shift
ENTERING = 1  # the way of entering written and computed here ("enter.kind")
WHAT = ("token", "stream")  # the two things that enter, in the order their grids and gains are kept in
DEEP = 2  # the grids are chosen on what the layer reads and on so many guesses further on after each position
A_TIME = 64  # positions whose scores are taken at once


def through(layer, tokens, streams, deep=DEEP, guesses=None, at=None, kept=None, choose=None, only_at=False):
    """A text read by the layer (the floating-point one or the whole-number one), the scores at each position, and
    ``deep`` guesses further on after every position that may have them (or after the positions ``at``), each
    guess the best-scoring token (or, with ``guesses``, the tokens given for each depth's positions; or what
    ``choose(scores, positions)`` takes of each position's scores, where a writer does not take the best): what
    was read, the scores, and for each depth the positions, the tokens guessed and their scores.

    The scores are taken some positions at a time, and with ``kept`` what that makes of each part of them is given
    in their place: a model's scores, a number for every token it knows, are not all held at once. With
    ``only_at`` they are taken at the positions ``at`` alone (a row each, in that order): most of a text may be
    a prompt nobody guesses after."""
    def scored(after, positions):
        best, of_them = [], []
        for first in range(0, len(after), A_TIME):
            part = layer.scores(after[first:first + A_TIME])
            best.append(part.argmax(-1) if choose is None else torch.as_tensor(choose(part, positions[first:first + A_TIME])))
            of_them.append(part if kept is None else kept(part))
        return torch.cat(best), torch.cat(of_them) if kept is None else of_them

    read = layer.read(tokens, streams)
    every = torch.arange(len(tokens))
    at = every if at is None else torch.as_tensor(at)
    if only_at:
        tokens_guessed, scores = scored(read.after[at], at)
    else:
        best, scores = scored(read.after, every)
        tokens_guessed = best[at]
    last, guessed, further = read.after[at], [], []
    for depth in range(deep):
        most = layer.guesses_up_to
        may = torch.ones(len(at), dtype=torch.bool) if most is None else at + 1 + depth <= most
        if not bool(may.any()):
            break
        if not bool(may.all()):  # (the later positions drop out, one more at every depth)
            at, last, tokens_guessed = at[may], last[may], tokens_guessed[may]
            guessed = [one.of(may) for one in guessed]
        if guesses is not None:
            tokens_guessed = torch.as_tensor(guesses[depth])
        one = layer.further(read, at, tokens_guessed.tolist(), last, guessed)
        best, its_scores = scored(one.after, at + 1 + depth)
        further.append((at, tokens_guessed, its_scores))
        guessed, last, tokens_guessed = [*guessed, one], one.after, best
    return read, scores, further


def record(layer, trunk, texts, deep=DEEP, every=1):
    """The floating-point layer reads ``texts`` and keeps, at every site, the samples the whole-number layer's
    grids are chosen by. A text is its tokens and, for each, the stream the whole-number model (``trunk``, its
    arrays) left at the position before, in that model's whole numbers (nothing for the first): the layer's grids
    are chosen on what it will be given. ``every``: guesses further on are made after every so-many-th position.
    (The grids to choose by are chosen on whatever chooses: a guess as well as a position read. Texts of which only
    the guesses reach past what attention looks at whole give those grids few samples.)"""
    f, model = int(trunk["resid.f"][-1]), layer.model
    model.recording = True
    try:
        for tokens, streams in texts:
            through(layer, tokens, streams.to(F) / 2.0**f, deep, at=range(0, len(tokens), every), kept=nothing)
    finally:
        model.recording = False


def nothing(scores):
    """(of a part of the scores, where only the best-scoring tokens are wanted)"""
    return None


def export(layer, trunk, digest=None):
    """The whole numbers of the layer, which has read the calibration texts already (``record``), for the
    whole-number model whose arrays ``trunk`` are (``digest``: its ``digest_of``, where that is taken already).
    Its sums take values as that model's do, and its tables of turnings are as long."""
    model = layer.model
    mix = int(trunk["values.mix"][0]) if "values.mix" in trunk else 0
    out = spec.export(model, None, positions=len(trunk["cos"]), mix=mix, tables=False)
    out["values.run"] = np.array(trunk["values.run"])
    weights = spec.Written(model, mix, torch.from_numpy(out["mix.signs"]) if mix else None)
    scales = []
    for what in WHAT:
        spec.put(out, f"enter.{what}", weights.named(layer.name_of(what)))
        gains = layer.gain(what)
        scales.append(math.floor(math.log2(2047 / float(gains.abs().max()))))
        out[f"enter.{what}.G"] = torch.floor(gains * 2.0 ** scales[-1] + 0.5).to(torch.int64).numpy()
    out["enter.G.f"] = np.array(scales)
    out["enter.x.f"] = np.array([model.grid(f"entering {what}, of length one", 0, 16) for what in WHAT])
    out["enter.g.f"] = np.array([model.grid(f"entering {what}", 0, 16) for what in WHAT])
    grids = [int(trunk["resid.f"][0]), int(trunk["resid.f"][-1]), int(out["resid.f"][2])]
    wide = model.streams.count * model.width
    out["enter.kind"] = np.array([ENTERING])
    out["enter.in.f"] = np.array(grids)
    out["enter.floor"] = np.array([spec.under_the_root(model.config["rms_norm_eps"], numbers, f) for numbers, f in zip((model.width, wide, wide), grids)])
    out["of"] = np.frombuffer((digest or spec.digest_of(trunk)).encode(), dtype=np.uint8).copy()
    return out


def whole_numbers(layer, trunk, texts, deep=DEEP, every=1, recorded=False):
    """The whole-number layer of ``layer`` (a ``guessing_layer.GuessingLayer``) for the whole-number model
    ``trunk``, its grids chosen on ``texts`` (as ``record`` takes them; with ``recorded``, read already). Gives
    the arrays, how far the layer's attention scores reached on the texts, and how finely it keeps them."""
    if not recorded:
        record(layer, trunk, texts, deep, every)
    digest = spec.digest_of(trunk)
    return settled(export(layer, trunk, digest), trunk, texts, deep, every, digest)


def settled(arrays, trunk, texts, deep=DEEP, every=1, digest=None):
    """The layer's arrays with how finely it keeps its attention scores settled on ``texts``, as a model's is:
    scores that would pass the stream's limit are kept less finely. With them, how far the scores reached and how
    finely they are kept. (The floating-point layer is not needed for this, nor the model's arrays but for its
    tables.)"""
    for _ in range(6):
        measuring = Whole(arrays, trunk, digest)
        measuring.ref.reach = [0]
        for tokens, streams in texts:
            through(measuring, tokens, streams, deep, at=range(0, len(tokens), every), kept=nothing)
        reach = measuring.ref.reach[0] / 2.0 ** int(arrays["q.f"][0] + arrays["k.f"][0] + 3)
        fine = min(spec.SCORE, math.floor(math.log2(spec.STREAM / (2 * max(reach, 1e-9)))))
        if [fine] == measuring.ref.score_f:
            return arrays, reach, fine
        arrays["score.f"] = np.array([fine])
    raise SystemExit("how finely to keep the attention scores did not settle")


class Whole:
    """The exported layer computed plainly, beside the whole-number model it was written for. Every value is a
    64-bit integer. It reads, guesses further on and scores as ``guessing_layer.GuessingLayer`` does; the streams
    it is given are the model's whole numbers."""

    def __init__(self, arrays, trunk, digest=None):
        """``arrays``: the layer's; ``trunk``: the model's (``digest``: its ``digest_of``, where taken already)."""
        written_for = bytes(np.asarray(arrays["of"], dtype=np.uint8)).decode()
        if written_for != (digest or spec.digest_of(trunk)):
            raise ValueError(f"the guessing layer was written for the whole-number model {written_for}, and this is another: its grids are chosen on that model's streams")
        tables = {key: trunk[key] for key in trunk if key.startswith(("embed.", "head."))}
        self.ref = spec.Reference({**arrays, **tables})
        if self.ref.layers != 1 or self.ref.steps[0] is not spec.STEPS[1] or not isinstance(self.ref.streams, spec.SeveralStreams):
            raise ValueError("a guessing layer is one layer of attention with a gate, with several streams to a position: the file was written by another program")
        self.step = self.ref.steps[0]
        kind = [int(n) for n in arrays["enter.kind"]] if "enter.kind" in arrays else None
        if kind != [ENTERING]:
            raise ValueError(f"the guessing layer's entering is of kind {kind}, where {[ENTERING]} is known: the file was written by another program")
        comes, ought = [int(n) for n in arrays["enter.in.f"]], [int(trunk["resid.f"][0]), int(trunk["resid.f"][-1]), int(arrays["resid.f"][2])]
        if comes != ought:  # (the token's row, the model's streams, the layer's own: each is read on the grid it is left on)
            raise ValueError(f"the guessing layer says what enters it comes on the grids {comes}, and it is left on {ought}: the file was written by another program")

    @property
    def guesses_up_to(self):
        """The last position a guess further on may stand at: the last the layer has a turning for; or, where it has
        no grids to choose by, the last that looks at every position before it."""
        ref = self.ref
        return ref.chosen[0] + ref.chosen[1] - 2 if ref.chosen and not ref.chooses else len(ref.a["cos"]) - 1

    def entering(self, tokens, streams, own=False):
        """What enters the layer at positions that read ``tokens`` and the streams ``streams`` (the model's of the
        position before each; with ``own``, this layer's)."""
        ref, a = self.ref, self.ref.a
        grids, to = [int(n) for n in a["enter.in.f"]], int(a["resid.f"][0])

        def summed(y, which, came):
            what, x_f, g_f = WHAT[which], int(a["enter.x.f"][which]), int(a["enter.g.f"][which])
            unit = ref.bare(y, x_f, floor=[int(n) for n in a["enter.floor"][came]])
            gained = shift(unit * a[f"enter.{what}.G"], x_f + int(a["enter.G.f"][which]) - g_f)
            ref.counted(f"the entering {what} normalised", gained, spec.TOP)
            gained = ref.note(f"entering {what}", gained.clamp(-spec.TOP, spec.TOP))
            return ref.product(gained.reshape(len(y), -1, ref.width), "enter", what, g_f, to, None)

        entering = (summed(ref.rows(torch.as_tensor(tokens), grids[0]), 0, 0) + summed(streams, 1, 2 if own else 1)).reshape(len(streams), -1)
        ref.counted("a stream", entering, spec.STREAM)
        return ref.note("entering", entering.clamp(-spec.STREAM, spec.STREAM))

    def read(self, tokens, streams):
        """A text's positions from its first: its tokens and, for each, the model's stream of the position before
        (positions x the streams' width; the first position's all zeros)."""
        ref, count, offered, chosen_by = self.ref, len(tokens), [], {}
        ref.refuse_longer_than_it_chooses_for(count)

        def mixing(x, f, f_out):
            q, let, keys, values = self.step.offered(ref, x, 0, f, count)
            offered.extend((keys, values))
            return self.step.looked(ref, q, let, keys, values, 0, f, f_out, spec.CHOOSING.seen(ref, x, 0, f, count, chosen_by) if ref.chosen else None)

        return plain.Read(ref.a_layer(self.entering(tokens, streams), 0, mixing), *offered, chosen_by.get("small"), chosen_by.get("groups"))

    def further(self, read, at, tokens, streams, guessed=()):
        """One guess further on after each of the positions ``at`` of what was read (``GuessingLayer.further``)."""
        ref, at, offered, choosing = self.ref, torch.as_tensor(at), [], spec.CHOOSING
        positions = at + 1 + len(guessed)
        if int(positions.max()) > self.guesses_up_to:
            raise ValueError(f"a guess at position {int(positions.max())}: " + (
                f"this layer has turnings for positions up to {len(ref.a['cos']) - 1}" if int(positions.max()) >= len(ref.a["cos"]) else
                "past where every position looks at all before it, and the layer was written from texts too short for any to be chosen, so it has no grids for choosing by"))

        def mixing(x, f, f_out):
            q, let, keys, values = self.step.offered(ref, x, 0, f, len(at), positions)
            offered.extend((keys, values))
            if ref.chooses:
                budget, group, _, _ = ref.chosen
                asks, small = choosing.asked(ref, x, 0, f, len(at), positions)
                offered.append(small)
                seen = plain.looked_at(read, at, guessed, small, group, budget, lambda small, firsts: choosing.keys_of(ref, 0, f, small, firsts),
                                       lambda row, keys: choosing.scores(ref, f, asks[row:row + 1], keys)[0], lambda scores: choosing.best(scores, budget, group))
                ref.note("0 seen by guesses", seen)
            else:
                seen = torch.cat([torch.arange(read.keys.shape[1])[None, :] <= at[:, None], *[torch.eye(len(at), dtype=torch.bool)] * (len(guessed) + 1)], 1)
            return self.step.looked(ref, q, let, torch.cat([read.keys, *(one.keys for one in guessed), keys], 1),
                                    torch.cat([read.values, *(one.values for one in guessed), values], 1), 0, f, f_out, seen)

        return plain.Read(ref.a_layer(self.entering(tokens, streams, own=True), 0, mixing), *offered)

    def scores(self, after):
        """The scores for the token that follows (to 2^-``integer_spec.LOGIT``), at positions whose streams the layer left as ``after``."""
        return self.ref.scores(after)


def the_models_streams(reference, tokens):
    """What a whole-number model (its ``integer_spec.Reference``) leaves of a text at each position, as the position
    after is given it: its streams after its last layer, in whole numbers, moved on by one, nothing for the first."""
    kept, reference.seen = reference.seen, []
    try:
        reference.forward(tokens)
        left = dict(reference.seen)[f"{reference.layers - 1} stream"]
    finally:
        reference.seen = kept
    return torch.cat([torch.zeros_like(left[:1]), left[:-1]])
