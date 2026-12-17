"""The layer a model carries for guessing at tokens to come, computed as the library computes it.

A model with several streams to a position has, past its own layers, one more (``mtp.`` in its files). A text read
for its scores never goes through it. At a position it reads the token that is there and the model's stream of the
position *before* (as the model's last layer left it, not yet mixed for the scores; nothing, for a text's first
position), and gives scores for the token after this position's. The model itself gives those only once the token
has gone through all its layers. So whoever writes with the model and has just chosen a token can ask this layer
what follows it, give the model both in one pass, and keep the second where the model, having read the first,
chooses the same.

How it is computed is read from llama.cpp's graph for this kind of model (``graph_mtp``, 2026-12-07); nothing here
has been set against the library's own numbers:

- the token's row is divided by the root of its mean square, and so is the stream (all its streams as one row),
  each with a gain;
- beside each of the streams the token's row is put, and the two are summed by a matrix each, the same for
  every stream: that is what enters the layer, as many streams as the model has;
- then one layer as the model's own are (attention, looking at what this layer made of the positions before, and
  a mixture of experts; the streams mixed before each step and added to after it);
- the streams are mixed by this layer's own mixing, and the scores are taken against the model's own table.

Guessing further on: the next position reads the token just guessed and, in place of the model's stream, this
layer's own stream of the position before, as its two steps left it. It looks at what the layer made of the
positions that were read, of the guesses before it, and of itself: at those of them that the position it stands
at would look at, in the text gone on with the guesses. Where attention looks only at positions chosen for it
(``integer_model.Chosen``), a guess is a position as any other: it is among the groups' positions, its small key
is in its group's key, and it chooses by its own small queries (``looked_at``).
"""

import dataclasses
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import integer_model as before  # noqa: E402

F = before.F
ITS = "mtp."
PLAINLY = before.How("as the library computes it")


ENTERING = {"token": "embedding", "stream": "hidden"}  # what enters the layer is made of two things: each has a gain and a matrix, named so in the original


class AsAModel:
    """The guessing layer of a model's tensors (``source``: what ``integer_model.Model`` takes them from) as the
    tensors of a model of that one layer: the layer, its mixing before the scores, and the model's two tables.
    What makes the layer's entering is no part of such a model: its tensors are given under the names they have
    (``GuessingLayer`` reads them), which a model passes over."""

    heads_out = 0

    def __init__(self, source):
        self.source = source
        config = source.said.get("text_config", source.said)
        own = config.get("mtp") or {}
        if own.get("num_hidden_layers") != 1 or (config.get("hc_count") or 1) < 2:
            raise ValueError("the model's configuration does not name one layer for guessing at tokens to come (mtp), of a model with several streams")
        for switch in ("mtp_use_dedicated_embeddings",):
            if config.get(switch):
                raise ValueError(f"the model's configuration says {switch} = {config[switch]!r}: not computed here")
        if own.get("mtp_use_hidden_state_from_layer") is not None:
            raise ValueError("the model's configuration has the guessing layer read another layer's stream than the last: not computed here")
        turning = {**config["rope_parameters"], "rope_theta": own.get("rope_theta", config["rope_parameters"]["rope_theta"])}
        self.said = {**config, "num_hidden_layers": 1, "layer_types": list(own["layer_types"]), "ple_layer_ids": [], "rope_parameters": turning}
        self.theirs = {name.removeprefix(ITS): name for name in source.shapes if name.startswith((ITS + "layers.0.", ITS + "hyper_connection_mixer."))}
        self.theirs |= {name: name for name in ("embed_tokens.weight", "lm_head.weight") if name in source.shapes}
        self.theirs |= {name: name for which in ENTERING.values() for name in (f"{ITS}pre_fc_norm_{which}.weight", f"{ITS}fc_{which}.weight")}
        self.shapes = {mine: tuple(source.shapes[theirs]) for mine, theirs in self.theirs.items()}

    def read(self, name):
        return self.source.read(self.theirs[name])

    def rows(self, name, which):
        return self.source.rows(self.theirs[name], which)

    def blocks(self, name):
        return self.source.blocks(self.theirs[name])

    turning = None  # (a file that keeps its matrices turned gives this layer's turned back, as numbers)

    def turned(self, name):
        return None


@dataclasses.dataclass
class Read:
    """What the layer made of some positions: their streams as its two steps left them (positions x the streams'
    width), and the keys and values they offer to positions after them (heads of keys x positions x a head's width)."""

    after: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor
    small: torch.Tensor | None = None  # where positions are chosen to look at: each position's small key, as it is summed (positions x its width)
    groups: torch.Tensor | None = None  # ... and, of a text that was read, the keys of its full groups (made when first wanted)

    def of(self, which):
        """What it made of some of its positions (of guesses: the guesses after some of the positions)."""
        return Read(self.after[which], self.keys[:, which], self.values[:, which], None if self.small is None else self.small[which])


def looked_at(read, at, guessed, small, group, budget, keys_of, scores_of, best):
    """Which positions each of some guesses looks at, where positions are chosen: a row for each guess, and a column
    for each position that was read (``read``), then for each guess before it (``guessed``, what was made of them,
    in order: a column for the guess after each of ``at``), then for the guesses themselves.

    A guess after position ``at``, with so many guesses before it, stands at the position after them, and looks at
    what that position would in the text gone on: every position while the full groups hold no more than
    ``budget``; past that the positions of the groups it scores best and of the group not yet full. A group all of
    whose positions were read has the key the text gives it; one that guesses are among has the key of its
    positions' small keys in order (``small``: these guesses' own). ``keys_of(small keys, first positions)``
    makes groups' keys; ``scores_of(row, keys)``: a guess's scores of groups; ``best``: the groups taken, of
    scores."""
    at, depth, count = torch.as_tensor(at), len(guessed), read.keys.shape[1]
    rows, before = len(at), torch.arange(count)
    seen = torch.cat([before[None, :] <= at[:, None], *[torch.eye(rows, dtype=torch.bool)] * (depth + 1)], 1)
    for row in range(rows):
        start, stands = int(at[row]), int(at[row]) + 1 + depth
        filled = (stands + 1) // group  # the groups full once this position is read
        if filled * group <= budget:
            continue
        if read.groups is None:
            read.groups = keys_of(read.small[:count // group * group].reshape(count // group, group, -1), torch.arange(count // group) * group)
        of_the_text = (start + 1) // group  # the groups whose positions were all read
        keys = read.groups[:of_the_text]
        if filled > of_the_text:
            def small_key(position):
                if position <= start:
                    return read.small[position]
                return small[row] if position == stands else guessed[position - start - 1].small[row]

            among = torch.stack([torch.stack([small_key(position) for position in range(number * group, (number + 1) * group)]) for number in range(of_the_text, filled)])
            keys = torch.cat([keys, keys_of(among, torch.arange(of_the_text, filled) * group)])
        taken = best(scores_of(row, keys))
        seen[row, :count] = (before <= start) & (torch.isin(before // group, taken) | (before >= filled * group))
        for guess in range(depth + 1):  # the guesses before it and itself, each a position as any other
            position = start + 1 + guess
            seen[row, count + guess * rows + row] = bool((taken == position // group).any()) or position >= filled * group
    return seen


class GuessingLayer:
    def __init__(self, source, room=None):
        """``source``: the model's tensors, the guessing layer's among them under the original's names; ``room``: as
        ``integer_model.Model`` takes it (the layer's weights read as asked for, so many bytes kept at most)."""
        self.source, self.model = source, before.Model(AsAModel(source), room)
        model = self.model
        if model.embed_by is not None or not isinstance(model.mix[0], before.GatedAttention):
            raise NotImplementedError("a guessing layer of this kind of model is not computed here")

    def entering(self, tokens, streams):
        """What enters the layer at positions that read ``tokens`` and, each, the stream ``streams`` has for it
        (positions x the streams' width): the model's of the position before, or this layer's own.

        (Each of the two is divided by the root of its mean square: here, brought to length one and multiplied by
        the root of how many numbers it has, which is the same and is what a whole-number layer's grids are
        chosen on.)"""
        model = self.model

        def with_its_gain(y, what):
            small = model.config["rms_norm_eps"] * y.shape[-1]
            unit, _ = model.site(f"entering {what}, of length one", 0, y * torch.rsqrt((y * y).sum(-1, keepdim=True) + small), None)
            return model.site(f"entering {what}", 0, unit * self.gain(what), None)[0]

        token = with_its_gain(self.source.rows("embed_tokens.weight", [int(token) for token in tokens]).to(F), "token") @ self.by("token").T
        apart = with_its_gain(streams.to(F), "stream").reshape(len(streams), model.streams.count, model.width) @ self.by("stream").T
        return model.site("resid", 0, (token[:, None, :] + apart).reshape(len(streams), -1), None)[0]

    guesses_up_to = None  # the last position a guess further on may stand at (None: any)

    def gain(self, what):
        """What the token's row ("token") or the streams ("stream"), brought to length one, are multiplied by."""
        name = f"{ITS}pre_fc_norm_{ENTERING[what]}.weight"
        return self.model.gain(name).to(F) * self.model.shapes[name][-1] ** 0.5

    def by(self, what):
        """The matrix the token's row, or each stream, is summed by."""
        return self.model.raw[self.name_of(what)].to(F)

    @staticmethod
    def name_of(what):
        return f"{ITS}fc_{ENTERING[what]}.weight"

    def _through(self, entering, looked):
        model, w = self.model, self.model.weights(PLAINLY)
        h, _ = model.step(0, "attn", entering, None, PLAINLY, looked)
        return model.step(0, "mlp", h, None, PLAINLY, lambda x, fx: model.feed.forward(model, 0, x, fx, PLAINLY, w))[0]

    def read(self, tokens, streams):
        """A text's positions from its first: its tokens and, for each, the model's stream of the position before
        (``streams``, positions x the streams' width; the first position's all zeros)."""
        model, mix, w, positions = self.model, self.model.mix[0], self.model.weights(PLAINLY), torch.arange(len(tokens))
        offered = []

        chosen_by = {}

        def looked(x, fx):
            q, gate, keys, values = mix.offered(model, 0, x, fx, PLAINLY, w, positions)
            offered.extend((keys, values))
            return mix.looked(model, 0, q, gate, keys, values, mix.sees(model, 0, x, positions, chosen_by), w)

        return Read(self._through(self.entering(tokens, streams), looked), *offered, chosen_by.get("small"), chosen_by.get("groups"))

    def further(self, read, at, tokens, streams, guessed=()):
        """One guess further on after each of the positions ``at`` of what was read: it reads the token guessed to
        follow (``tokens``) and this layer's stream of the position before it (``streams``: ``read.after[at]`` for
        the first, then what this gave last). ``guessed``: what this gave for the guesses before, in order. Each
        looks at what the position it stands at would, of the positions read up to its own, its own guesses
        before, and itself (``looked_at``)."""
        model, mix, w = self.model, self.model.mix[0], self.model.weights(PLAINLY)
        at = torch.as_tensor(at)
        positions = at + 1 + len(guessed)
        offered, chosen, part = [], mix.chosen, int(model.head * mix.turns)

        def looked(x, fx):
            q, gate, keys, values = mix.offered(model, 0, x, fx, PLAINLY, w, positions)
            offered.extend((keys, values))
            if chosen:
                asks, small = chosen.asked(model, 0, x, positions, part, mix.theta)
                offered.append(small)
                seen = looked_at(read, at, guessed, small, chosen.group, chosen.budget, lambda small, firsts: chosen.keys_of(model, 0, small, firsts, part, mix.theta),
                                 lambda row, keys: chosen.scores(model, 0, asks[row:row + 1], keys)[0], chosen.best)
            else:
                seen = torch.cat([torch.arange(read.keys.shape[1])[None, :] <= at[:, None], *[torch.eye(len(at), dtype=torch.bool)] * (len(guessed) + 1)], 1)
            return mix.looked(model, 0, q, gate, torch.cat([read.keys, *(one.keys for one in guessed), keys], 1),
                              torch.cat([read.values, *(one.values for one in guessed), values], 1), seen, w)

        return Read(self._through(self.entering(tokens, streams), looked), *offered)

    def scores(self, after):
        """The scores for the token that follows, at positions whose streams the layer left as ``after``."""
        model = self.model
        x, fx = model.streams.ended(model, after, None, PLAINLY)
        return model.product(x, fx, model.weights(PLAINLY)[model.head_name])
