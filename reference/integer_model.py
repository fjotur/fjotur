"""What does a language model lose when it is computed in whole numbers only?

Whole-number arithmetic gives every engine the same bits (``exact_integers.py``).
This asks the other half: is the model still as good? Qwen2.5-0.5B is
computed here by code of this file, first as the library computes it (and
checked against the library), then with one thing at a time replaced by
its whole-number form, then all together:

- weights as whole numbers of a few bits, each row with a power-of-two scale;
- the values going into every product as whole numbers on a fixed grid,
  the grid chosen once from other text and never from the text being read
  (a grid that follows the text makes the result depend on how the text
  was fed, which is what whole numbers were meant to end);
- exp, the normalisation's root, the activation and the position's sine and
  cosine replaced by tables and whole-number root and division.

Every number here is a whole number times a power of two, held in 64-bit
floating point, where sums and products of such numbers are exact up to
2^53; ``--check`` replays the products in 64-bit integers and requires
equality. So this measures what the whole-number *design* costs in quality.
It does not run the model inside 32-bit floating point on a graphics chip:
the table at the end says which sums would pass 2^24 there and need to be
taken in parts.

Measured against the unchanged model: its scores along a text (the same
prompts and measures as the tolerance test), a set of multiple-choice
questions answered by both, and where free writing first parts.

    uv run --group torch python reference/integer_model.py --weights DIR --data DIR
"""

import argparse
import contextlib
import csv
import dataclasses
import json
import math
import pathlib
import random
import re
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from fjotur.tolerance import QUESTIONS, STEPS  # noqa: E402

F = torch.float64
LETTERS = "ABCD"
BESIDE = ("only weights, 8 bits", "ALL WHOLE: 8-bit weights, 16-bit values, 24-bit stream")

# Text the grids are chosen from. None of it is in the prompts or questions measured.
CALIBRATION = (
    "The committee met on Tuesday to discuss the budget for the coming year, and after three hours agreed to postpone the vote.",
    "def merge(a, b):\n    out = []\n    while a and b:\n        out.append(a.pop(0) if a[0] <= b[0] else b.pop(0))\n    return out + a + b",
    "光合作用是植物把陽光、水和二氧化碳變成養分的過程,同時釋放出氧氣。沒有它,地球上大部分的生命都無法存在。",
    "Q: A train leaves at 9:40 and arrives at 13:05. How long is the journey? A: 3 hours 25 minutes.",
    "SELECT name, COUNT(*) FROM orders WHERE created_at > '2024-01-01' GROUP BY name HAVING COUNT(*) > 5 ORDER BY 2 DESC;",
    "Dear Ms. Alvarez, thank you for your letter of 3 March. We regret that the item you ordered is no longer available.",
    "In 1687 Newton published the Principia, in which he set out the laws of motion and the law of universal gravitation.",
    "Recipe: whisk two eggs with 100 g of sugar, fold in 80 g of flour, bake for 25 minutes at 180 degrees.",
    "La bibliothèque ouvre à neuf heures et ferme à dix-huit heures, sauf le dimanche. Der Zug fährt um acht Uhr ab.",
    "The mitochondrion is the organelle in which most of a cell's ATP is produced, through oxidative phosphorylation.",
    "ERROR 2024-05-11 03:12:55 worker-7 connection reset by peer (attempt 3 of 5), retrying in 8 s",
    "She had not expected the house to be so quiet. The clock in the hall had stopped, and dust lay on every table.",
)
WRITE = ("Explain in two sentences why the sky is blue.", "List three differences between a stack and a queue.",
         "Explain the difference between TCP and UDP to a ten-year-old.")


@dataclasses.dataclass(frozen=True)
class How:
    """Which parts are computed in whole numbers, and in how many bits. None: left as it was."""

    name: str
    weights: int | None = None  # bits of every weight, a power-of-two scale per row
    groups: bool = False  # weights in groups of 64 with a whole-number scale each
    fold: bool = False  # the normalisation's per-column gain goes into the weights that follow it
    resid: int | None = None  # the stream every layer adds to
    norm_in: int | None = None  # what the normalisation hands to the products after it
    qk: int | None = None
    v: int | None = None
    o_in: int | None = None
    mlp: int | None = None  # the two products of the feed-forward step
    down_in: int | None = None
    norm: str = "real"  # or "whole": whole-number root and division
    softmax: str = "real"  # or "table"
    silu: str = "real"  # or "table" (needs mlp)
    rope: str = "real"  # or "table"


class Kept:
    """Tensors by name, each made when asked for (``made(name)``) and kept only while those kept take no more
    than ``room`` bytes together, the ones asked for longest ago going first: a model larger than the memory
    there is can be gone through a layer at a time."""

    def __init__(self, names, made, room):
        self.names, self.made, self.room, self.held = list(names), made, room, {}

    def __getitem__(self, name):
        if name in self.held:
            self.held[name] = self.held.pop(name)
        else:
            self.held[name] = self.made(name)
            while len(self.held) > 1 and sum(value.numel() * value.element_size() for value in self.held.values()) > self.room:
                del self.held[next(iter(self.held))]
        return self.held[name]

    def __contains__(self, name):
        return name in self.names

    def keys(self):
        return list(self.names)


class _AsTheyAre:
    """The weights as a way of computing that changes none of them has them: each with no grid, when asked for."""

    def __init__(self, raw, source):
        self.raw, self.source = raw, source

    def __getitem__(self, key):
        return self.raw[key], None

    def rows(self, key, which):
        """Some rows of the token table, read by themselves: the table whole is most of a machine's memory."""
        return self.source.rows(key, which)


# The curve a feed-forward step puts its gate through, by the name a model's configuration gives it.
CURVES = {"silu": lambda gate: gate * torch.sigmoid(gate), "gelu_pytorch_tanh": lambda gate: torch.nn.functional.gelu(gate, approximate="tanh")}


class Dense:
    """A layer's feed-forward as one gate, one up and one down that every position goes through."""

    def __init__(self, curve=CURVES["silu"]):
        self.curve = curve

    def names(self, layer):
        """The tensors of a layer that this step reads."""
        return {f"layers.{layer}.mlp.{short}_proj.weight" for short in ("gate", "up", "down")}

    def forward(self, model, layer, x, fx, how, w, stream=None):
        """What the step makes of ``x`` (the stream as the step reads it: normalised, with the step's gains);
        ``stream``: the stream itself, for a step that reads it otherwise as well."""
        name = f"layers.{layer}."
        gate, _ = model.site("gate", layer, model.product(x, fx, w[name + "mlp.gate_proj.weight"]), how.mlp)
        up, _ = model.site("up", layer, model.product(x, fx, w[name + "mlp.up_proj.weight"]), how.mlp)
        curve = self.curve(gate)
        # with the gate on a grid, this is a table read by the gate's whole number
        curve, _ = model.site("curve", layer, curve, 16 if how.silu == "table" else None)
        inner, fi = model.site("down_in", layer, curve * up, how.down_in)
        return model.product(inner, fi, w[name + "mlp.down_proj.weight"])


class SoftmaxOfChosen:
    """A position's chosen experts are weighted by the softmax of their own scores (which is also what choosing
    after a softmax over every expert and dividing by the chosen ones' sum gives)."""

    name = "softmax of the chosen"

    def weights(self, scores, picked):
        """``scores``: positions x experts, every expert's score; ``picked``: positions x chosen. Gives the chosen
        experts' weights, each row adding to 1."""
        return torch.softmax(torch.gather(scores, 1, picked), -1)


class SoftmaxOfAll:
    """A position's chosen experts are weighted by what each has of the softmax over every expert, as it is: the
    chosen ones' weights add up to less than 1, by what the experts left out had."""

    name = "softmax of all, the chosen as they are"

    def weights(self, scores, picked):
        return torch.gather(torch.softmax(scores, -1), 1, picked)


def taken(what):
    """One of a mixture's matrices out of a model's tensors, by where the model's files have it (``lies``: the
    tensor's name, and which part of that tensor the matrix is: None for all of it)."""
    def of(where, raw, layer, expert=None):
        name, part = where.lies(layer, what, expert)
        return raw[name] if part is None else raw[name][part]
    return of


class Stacked:
    """Where a mixture's weights are in files that keep every expert of a layer in one array: the experts' gate and
    up one after the other in the rows of ``input_linear``, their down in ``output_linear``, the router beside them."""

    shared = False  # no expert that every position goes through

    def __init__(self, shapes):
        self.experts, both, _ = shapes["layers.0.block_sparse_moe.input_linear.weight"]
        self.inner = both // 2

    @staticmethod
    def fits(shapes):
        return "layers.0.block_sparse_moe.input_linear.weight" in shapes

    def names(self, layer):
        return {f"layers.{layer}.block_sparse_moe.{name}.weight" for name in ("input_linear", "output_linear", "router.layer")}

    def lies(self, layer, what, expert=None):
        name = f"layers.{layer}.block_sparse_moe."
        return {"route": (name + "router.layer.weight", None), "gate": (name + "input_linear.weight", (expert, slice(0, self.inner))),
                "up": (name + "input_linear.weight", (expert, slice(self.inner, None))), "down": (name + "output_linear.weight", expert)}[what]

    router, gate, up, down = (taken("route"), taken("gate"), taken("up"), taken("down"))


class PerExpert:
    """Where a mixture's weights are in files that name every expert's gate, up and down on their own
    (``mlp.experts.N.gate_proj`` ...), the router beside them (``mlp.gate``). Such a model may also have an expert
    every position goes through (``mlp.shared_expert``), counted for the sigmoid of a score of its own
    (``mlp.shared_expert_gate``, one row)."""

    def __init__(self, shapes):
        self.experts = shapes["layers.0.mlp.gate.weight"][0]
        self.inner = shapes["layers.0.mlp.experts.0.gate_proj.weight"][0]
        self.shared = "layers.0.mlp.shared_expert.gate_proj.weight" in shapes

    @staticmethod
    def fits(shapes):
        return "layers.0.mlp.experts.0.gate_proj.weight" in shapes

    def names(self, layer):
        name = f"layers.{layer}.mlp."
        found = {name + "gate.weight"} | {name + f"experts.{expert}.{short}_proj.weight" for expert in range(self.experts) for short in ("gate", "up", "down")}
        if self.shared:
            found |= {name + f"shared_expert.{short}_proj.weight" for short in ("gate", "up", "down")} | {name + "shared_expert_gate.weight"}
        return found

    def lies(self, layer, what, expert=None):
        name = f"layers.{layer}.mlp."
        if what == "route":
            return name + "gate.weight", None
        if what == "share":
            return name + "shared_expert_gate.weight", None
        return name + ("shared_expert" if expert == "shared" else f"experts.{expert}") + f".{what}_proj.weight", None

    router, gate, up, down = (taken("route"), taken("gate"), taken("up"), taken("down"))

    def shared_expert(self, raw, layer):
        """The gate, up and down of the expert every position goes through, and the row its score is summed against."""
        return tuple(taken(what)(self, raw, layer, "shared") for what in ("gate", "up", "down")) + (taken("share")(self, raw, layer),)


class StackedWithShared:
    """Where a mixture's weights are in files that keep every expert of a layer in two arrays of the layer's own
    (``mlp.experts.gate_up_proj``: in an expert's rows its gate and then its up; ``mlp.experts.down_proj``), the
    router beside them (``mlp.gate``), and with them an expert every position goes through, named on its own
    (``mlp.shared_expert``), counted for the sigmoid of a score of its own (``mlp.shared_expert_gate``, one row).
    The models with layers of two kinds are given out so; the library, saving such a model itself, names every
    expert on its own (``PerExpert``)."""

    shared = True

    def __init__(self, shapes):
        self.experts, both, _ = shapes["layers.0.mlp.experts.gate_up_proj"]
        self.inner = both // 2

    @staticmethod
    def fits(shapes):
        return "layers.0.mlp.experts.gate_up_proj" in shapes

    def names(self, layer):
        name = f"layers.{layer}.mlp."
        return ({name + "gate.weight", name + "experts.gate_up_proj", name + "experts.down_proj", name + "shared_expert_gate.weight"}
                | {name + f"shared_expert.{short}_proj.weight" for short in ("gate", "up", "down")})

    def lies(self, layer, what, expert=None):
        name = f"layers.{layer}.mlp."
        if what in ("route", "share") or expert == "shared":
            return PerExpert.lies(self, layer, what, expert)
        return {"gate": (name + "experts.gate_up_proj", (expert, slice(0, self.inner))), "up": (name + "experts.gate_up_proj", (expert, slice(self.inner, None))),
                "down": (name + "experts.down_proj", expert)}[what]

    router, gate, up, down = (taken("route"), taken("gate"), taken("up"), taken("down"))
    shared_expert = PerExpert.shared_expert


class Mixture:
    """A layer's feed-forward as a mixture of experts: a router scores every expert for a position, the position
    goes through the ``chosen`` best (of equal scores the lower-numbered), each a gate, an up and a down of its
    own, and what they make is added up by ``mixing``'s weights. Where the model has an expert every position
    goes through, that one's is added too, counted for the sigmoid of its own score.

    Here it is only computed as the library computes it (and the values that pass are kept, for the grids): its
    whole-number form is ``integer_spec``'s."""

    curve = staticmethod(CURVES["silu"])  # the curve every expert puts its gate through

    def __init__(self, where, chosen, mixing):
        self.where, self.experts, self.chosen, self.mixing = where, where.experts, chosen, mixing
        self.picked = None  # with a list: every layer's choices (positions x chosen) are added to it, in the order computed

    def names(self, layer):
        return self.where.names(layer)

    def choose(self, scores):
        """The chosen experts of each position, best first; of equal scores the lower-numbered."""
        return torch.argsort(-scores, dim=-1, stable=True)[:, :self.chosen]

    def forward(self, model, layer, x, fx, how, w, stream=None):
        if any(part is not None for part in (how.weights, how.mlp, how.down_in)) or how.silu != "real" or how.fold or how.groups:
            raise NotImplementedError("a mixture of experts is computed here as the library computes it, and no other way")
        raw, where = model.raw, self.where
        scores, _ = model.site("route", layer, x @ where.router(raw, layer).T, None)
        picked = self.choose(scores)
        if self.picked is not None:
            self.picked.append(picked)
        weights = self.mixing.weights(scores, picked)
        out = torch.zeros_like(x)
        if where.shared:
            gate_w, up_w, down_w, counts_w = where.shared_expert(raw, layer)
            gate, _ = model.site("shared_gate", layer, x @ gate_w.T, None)
            up, _ = model.site("shared_up", layer, x @ up_w.T, None)
            curve, _ = model.site("shared_curve", layer, gate * torch.sigmoid(gate), None)
            inner, _ = model.site("shared_down_in", layer, curve * up, None)
            counts, _ = model.site("shared_counts", layer, x @ counts_w.T, None)
            out += torch.sigmoid(counts) * (inner @ down_w.T)
        for expert in torch.unique(picked).tolist():
            rows, slots = torch.where(picked == expert)
            mine = x[rows]
            gate, _ = model.site("gate", layer, mine @ where.gate(raw, layer, expert).T, None)
            up, _ = model.site("up", layer, mine @ where.up(raw, layer, expert).T, None)
            curve, _ = model.site("curve", layer, gate * torch.sigmoid(gate), None)
            inner, _ = model.site("down_in", layer, curve * up, None)
            made, _ = model.site("expert", layer, inner @ where.down(raw, layer, expert).T, None)
            out[rows] += weights[rows, slots, None] * made
        return out


def plainly(how):
    """Whether ``how`` computes everything as the library does (nothing in whole numbers)."""
    return all(getattr(how, field.name) in (None, False, "real") for field in dataclasses.fields(how) if field.name != "name")


def turned(x, positions, theta, table, span=None):
    """Every pair of columns of ``x`` (the first half against the second) turned by an angle that grows with the
    position: pair j by the position times theta^(-j/span), ``span`` being the number of pairs unless said (a model
    that turns only some of a head's pairs may still count j against all of them)."""
    half = x.shape[-1] // 2
    angles = positions[:, None].to(F) * (theta ** (-torch.arange(half, dtype=F) / (half if span is None else span)))[None]
    cos, sin = torch.cos(angles), torch.sin(angles)
    if table:
        cos, sin = torch.floor(cos * 2.0**14 + 0.5) / 2.0**14, torch.floor(sin * 2.0**14 + 0.5) / 2.0**14
    cos, sin = torch.cat([cos, cos], -1), torch.cat([sin, sin], -1)
    return x * cos + torch.cat([-x[..., half:], x[..., :half]], -1) * sin


class Attention:
    """A layer's positions mixed by attention as the first models here have it: every head as wide as the model's
    width over its heads, the whole of it turned by the position, a query against every key before it."""

    def names(self, layer):
        """The tensors of a layer that this step reads (a bias among them may be absent)."""
        name = f"layers.{layer}.self_attn."
        return {name + f"{short}_proj.weight" for short in "qkvo"} | {name + f"{short}_proj.bias" for short in "qkv"}

    def forward(self, model, layer, x, fx, how, w, positions):
        """What the step adds to the stream."""
        name = f"layers.{layer}."
        bias = {short: model.raw[name + f"self_attn.{short}_proj.bias"] if name + f"self_attn.{short}_proj.bias" in model.shapes else None for short in "qkv"}
        q = model.product(x, fx, w[name + "self_attn.q_proj.weight"], bias["q"])
        k = model.product(x, fx, w[name + "self_attn.k_proj.weight"], bias["k"])
        v = model.product(x, fx, w[name + "self_attn.v_proj.weight"], bias["v"])
        q, _ = model.site("q", layer, q, how.qk)
        k, _ = model.site("k", layer, k, how.qk)
        v, _ = model.site("v", layer, v, how.v)
        q = model.turn(q.reshape(-1, model.heads, model.head).transpose(0, 1), positions, how)
        k = model.turn(k.reshape(-1, model.kv_heads, model.head).transpose(0, 1), positions, how)
        if how.qk is not None and how.rope == "table":
            q, _ = model.site("q", layer, q, how.qk)
            k, _ = model.site("k", layer, k, how.qk)
        v = v.reshape(-1, model.kv_heads, model.head).transpose(0, 1)
        share = model.heads // model.kv_heads
        mixed = model.attend(q, k.repeat_interleave(share, 0), v.repeat_interleave(share, 0), how)
        mixed, fm = model.site("o_in", layer, mixed.transpose(0, 1).reshape(-1, model.width), how.o_in)
        return model.product(mixed, fm, w[name + "self_attn.o_proj.weight"])


class GatedAttention:
    """Attention as the models with layers of two kinds have it in a quarter of their layers: a head of a width
    of its own (the heads together are wider than the model); every head's query and key divided by the root of
    their mean square, with a gain; only the first part of a head turned by the position; and what attention
    gives multiplied, number by number, by the sigmoid of a gate that the query's product makes beside the
    query (that product is twice as wide).

    Here it is only computed as the library computes it (and the values that pass are kept, for the grids)."""

    def __init__(self, config):
        if not config.get("attn_output_gate", True):
            raise ValueError("the model's configuration says attn_output_gate = False: attention without its gate is not computed here")
        if config["rope_parameters"].get("rope_type", "default") != "default":
            raise ValueError(f"the model's configuration says rope_type = {config['rope_parameters']['rope_type']!r}: not computed here")
        self.theta, self.turns = config["rope_parameters"]["rope_theta"], config["rope_parameters"].get("partial_rotary_factor", 1.0)
        self.chosen = Chosen(config) if config.get("indexer_budget") else None  # the positions a position may look at; None: all before it

    def names(self, layer):
        name = f"layers.{layer}.self_attn."
        return {name + f"{short}_proj.weight" for short in "qkvo"} | {name + "q_norm.weight", name + "k_norm.weight"} | (self.chosen.names(layer) if self.chosen else set())

    def forward(self, model, layer, x, fx, how, w, positions):
        q, gate, k, v = self.offered(model, layer, x, fx, how, w, positions)
        return self.looked(model, layer, q, gate, k, v, self.sees(model, layer, x, positions), w)

    def sees(self, model, layer, x, positions, kept=None):
        """Position by position of a text, whether the row's may look at the column's: every position up to itself,
        or, in a model that chooses them, the chosen ones (``kept``: as ``Chosen.seen`` takes it)."""
        if self.chosen:
            return self.chosen.seen(model, layer, x, positions, int(model.head * self.turns), self.theta, kept)
        return torch.tril(torch.ones(len(positions), len(positions), dtype=torch.bool))

    def offered(self, model, layer, x, fx, how, w, positions):
        """What each position asks by and what it offers, as attention sums them: its queries (heads x positions x
        a head's width) and its gate (positions x all the heads' widths), its keys and its values (heads of keys
        x positions x a head's width)."""
        if not plainly(how):
            raise NotImplementedError("attention with a gate is computed here as the library computes it, and no other way")
        name, heads, kv_heads, head = f"layers.{layer}.self_attn.", model.heads, model.kv_heads, model.head
        asked = model.product(x, fx, w[name + "q_proj.weight"]).reshape(-1, heads, 2 * head)
        q, gate = asked[..., :head], asked[..., head:].reshape(-1, heads * head)
        k = model.product(x, fx, w[name + "k_proj.weight"]).reshape(-1, kv_heads, head)
        v = model.product(x, fx, w[name + "v_proj.weight"]).reshape(-1, kv_heads, head)

        def over_root(y, gain):
            return y * torch.rsqrt((y * y).mean(-1, keepdim=True) + model.config["rms_norm_eps"]) * gain

        q, _ = model.site("q_sum", layer, q, None)
        k, _ = model.site("k_sum", layer, k, None)
        q, _ = model.site("q", layer, over_root(q, model.gain(name + "q_norm.weight")), None)
        k, _ = model.site("k", layer, over_root(k, model.gain(name + "k_norm.weight")), None)
        v, _ = model.site("v", layer, v, None)
        gate, _ = model.site("attn_gate", layer, gate, None)
        part = int(head * self.turns)  # the columns of a head that are turned; the rest pass as they are
        q, k = (torch.cat([turned(y[..., :part].transpose(0, 1), positions, self.theta, False), y[..., part:].transpose(0, 1)], -1) for y in (q, k))
        return q, gate, k, v.transpose(0, 1)

    def looked(self, model, layer, q, gate, k, v, seen, w):
        """What the step adds to the stream of the positions that ask (``q`` and ``gate``), looking at those that
        offer (``k`` and ``v``): ``seen`` says, asking position by offering position, which it may look at."""
        heads, head = model.heads, model.head
        share = heads // model.kv_heads
        scores = q @ k.repeat_interleave(share, 0).transpose(1, 2) / math.sqrt(head)
        mixed = torch.softmax(scores.masked_fill(~seen, -math.inf), -1) @ v.repeat_interleave(share, 0)
        mixed, _ = model.site("o_in", layer, mixed.transpose(0, 1).reshape(-1, heads * head) * torch.sigmoid(gate), None)
        return model.product(mixed, None, w[f"layers.{layer}.self_attn.o_proj.weight"])


class Chosen:
    """Which positions a position of attention may look at, in the models where that is not all of them. Beside its
    query and key, a position makes a few small queries and one small key for choosing. The keys of every ``group``
    positions in a row are averaged, divided by the root of their mean square (with a gain) and turned as the first
    of those positions is; a position's queries are divided and turned as itself. A position scores a group by its
    queries' sums with the group's key, those below 0 counted as 0, added up. It may look at the positions of the
    best-scoring groups, as many groups as hold ``budget`` positions, and at the positions of the group not yet full.
    Only full groups are scored, its own among them once it fills it: a position that fills a group may not be among
    those it looks at. Of equal scores the earlier group is taken (the library says so only where it is told to be
    exact; otherwise it leaves it open).

    While there are no more full groups than the budget holds, that is every position so far."""

    def __init__(self, config):
        self.heads, self.wide, self.budget, self.group = (config[key] for key in ("indexer_n_heads", "indexer_head_dim", "indexer_budget", "indexer_compress_ratio"))
        if config.get("indexer_kv_heads", 1) != 1 or self.budget % self.group:
            raise ValueError(f"the model's configuration says indexer_kv_heads = {config.get('indexer_kv_heads')!r} and a budget of {self.budget} positions "
                             f"in groups of {self.group}: not computed here")

    def names(self, layer):
        name = f"layers.{layer}.self_attn.indexer."
        return {name + "index_qk_proj.weight", name + "q_layernorm.weight", name + "k_layernorm.weight"}

    def asked(self, model, layer, x, positions, part, theta):
        """What each position makes for choosing of what the step reads: its small queries, divided and turned as
        itself (positions x queries x their width), and its small key as it is summed (positions x its width)."""
        name, count = f"layers.{layer}.self_attn.indexer.", len(positions)
        asked = x @ model.raw[name + "index_qk_proj.weight"].T
        q, _ = model.site("choose_q_sum", layer, asked[:, :self.heads * self.wide].reshape(count, self.heads, self.wide), None)
        k, _ = model.site("choose_k_sum", layer, asked[:, self.heads * self.wide:], None)
        q = self.turn(self.over_root(model, q, model.gain(name + "q_layernorm.weight")).transpose(0, 1), positions, part, theta).transpose(0, 1)
        return model.site("choose_q", layer, q, None)[0], k

    @staticmethod
    def over_root(model, y, gain):
        return y * torch.rsqrt((y * y).mean(-1, keepdim=True) + model.config["rms_norm_eps"]) * gain

    @staticmethod
    def turn(y, at, part, theta):  # the first columns turned as the position ``at`` is, the rest as they are
        return torch.cat([turned(y[..., :part], at, theta, False), y[..., part:]], -1)

    def keys_of(self, model, layer, small, firsts, part, theta):
        """The keys of groups of positions: ``small``, each group's positions' small keys in order (groups x a
        group's positions x their width); ``firsts``: the first position of each."""
        gain = model.gain(f"layers.{layer}.self_attn.indexer.k_layernorm.weight")
        return model.site("choose_k", layer, self.turn(self.over_root(model, small.mean(1), gain), firsts, part, theta), None)[0]

    def scores(self, model, layer, q, keys):
        """positions x groups: what each position's queries (``asked``) make of each group's key."""
        each, _ = model.site("choose_each", layer, q @ keys.T, None)  # positions x queries x groups
        return model.site("choose", layer, torch.relu(each).sum(1) / math.sqrt(self.wide), None)[0]

    def best(self, scores):
        """Of the groups a position has scored, the ones whose positions it looks at."""
        return torch.argsort(-scores, stable=True)[:self.budget // self.group]

    def seen(self, model, layer, x, positions, part, theta, kept=None):
        """positions x positions: whether the row's position may look at the column's. ``kept``: a dict that is
        given every position's small key as summed ("small") and, where any were made, the groups' keys ("groups")."""
        count, group = len(positions), self.group
        q, k = self.asked(model, layer, x, positions, part, theta)
        if kept is not None:
            kept["small"] = k
        full = count // group
        seen = torch.tril(torch.ones(count, count, dtype=torch.bool))
        if full * group <= self.budget:
            return seen
        keys = self.keys_of(model, layer, k[:full * group].reshape(full, group, self.wide), positions[:full * group:group], part, theta)
        if kept is not None:
            kept["groups"] = keys
        scores = self.scores(model, layer, q, keys)
        for at in range(count):
            filled = (at + 1) // group  # the groups full once this position is read
            if filled * group <= self.budget:
                continue
            best = self.best(scores[at, :filled])
            seen[at] = False
            seen[at, (best[:, None] * group + torch.arange(group)).reshape(-1)] = True
            seen[at, filled * group:at + 1] = True
        return seen


class GatedDelta:
    """A layer's positions mixed without looking back: each head keeps a matrix (a key's width by a value's) that
    every position changes and reads, in order. A position's query, key and value come of one product, each
    column of it then summed with the three positions before by weights of its own (four to a column) and put
    through the curve; query and key are divided by their length (the query by the root of its width besides).
    Then, for each head: the matrix fades by a factor the position sets (never above 1); what the matrix gives
    for the key is taken from the value, a share of the difference (the position sets how much, between 0 and
    1) is written back along the key; and the matrix is read by the query. What is read is divided by the root
    of its mean square, takes a gain and is multiplied by the curve of a fourth product (the gate) before the
    product that leaves the step. Several heads of values share one head of queries and keys.

    Here it is only computed as the library computes it (and the values that pass are kept, for the grids). The
    library reads a text in stretches of 64 positions by another arrangement of the same sums; here every
    position is taken in turn, which is what the model is when it writes."""

    def __init__(self, config):
        self.key_heads, self.value_heads = config["linear_num_key_heads"], config["linear_num_value_heads"]
        self.key_wide, self.value_wide = config["linear_key_head_dim"], config["linear_value_head_dim"]
        if config["linear_conv_kernel_dim"] < 1 or self.value_heads % self.key_heads:
            raise ValueError("heads of values that are not a whole number of times the heads of keys: not computed here")
        # What the gate is put through before it multiplies what was read. The library computes the models with one
        # stream to a position with the curve whatever their configuration says; some say it ("swish" and "silu"
        # are both names of the curve). A model that says a sigmoid is one the library computes by other code: the
        # models with several streams to a position, and only in those is the sigmoid taken.
        gate = config.get("output_gate_type")
        if gate not in (None, "swish", "silu", "sigmoid") or config.get("hidden_act", "silu") != "silu" or (gate == "sigmoid" and (config.get("hc_count") or 1) < 2):
            raise ValueError(f"the model's configuration says output_gate_type = {gate!r} and hidden_act = {config.get('hidden_act')!r}: not computed here")
        self.gate_is_a_sigmoid = gate == "sigmoid"

    def names(self, layer):
        name = f"layers.{layer}.linear_attn."
        return {name + f"in_proj_{short}.weight" for short in ("qkv", "z", "a", "b")} | {name + "conv1d.weight", name + "A_log", name + "dt_bias", name + "norm.weight", name + "out_proj.weight"}

    def forward(self, model, layer, x, fx, how, w, positions):
        if not plainly(how):
            raise NotImplementedError("a layer that keeps a matrix is computed here as the library computes it, and no other way")
        name, raw, count = f"layers.{layer}.linear_attn.", model.raw, len(positions)
        heads, share, key_wide, value_wide = self.value_heads, self.value_heads // self.key_heads, self.key_wide, self.value_wide
        entering, _ = model.site("delta_in", layer, model.product(x, fx, w[name + "in_proj_qkv.weight"]), None)
        gate, _ = model.site("delta_gate", layer, model.product(x, fx, w[name + "in_proj_z.weight"]), None)
        writes, _ = model.site("delta_writes", layer, model.product(x, fx, w[name + "in_proj_b.weight"]), None)
        fades, _ = model.site("delta_fades", layer, model.product(x, fx, w[name + "in_proj_a.weight"]), None)
        # each column with the positions before it: the last of a column's weights is the position's own
        taps = raw[name + "conv1d.weight"][:, 0, :]
        before = torch.cat([torch.zeros(taps.shape[1] - 1, entering.shape[1], dtype=F), entering])
        summed = sum(before[j:j + count] * taps[:, j] for j in range(taps.shape[1]))
        keys = self.key_heads * key_wide
        if model.recording:  # query, key and value apart: as the product gives them, and summed over the positions
            for short, part in (("q", slice(0, keys)), ("k", slice(keys, 2 * keys)), ("v", slice(2 * keys, None))):
                model.site(f"delta_{short}_in", layer, entering[:, part], None)
                model.site(f"delta_{short}_sum", layer, summed[:, part], None)
        summed, _ = model.site("delta_summed", layer, summed * torch.sigmoid(summed), None)
        q, k, v = summed[:, :keys], summed[:, keys:2 * keys], summed[:, 2 * keys:]

        def over_length(y):
            return y * torch.rsqrt((y * y).sum(-1, keepdim=True) + 1e-6)

        q, _ = model.site("delta_q", layer, over_length(q.reshape(count, -1, key_wide)) / math.sqrt(key_wide), None)
        k, _ = model.site("delta_k", layer, over_length(k.reshape(count, -1, key_wide)), None)
        v, _ = model.site("delta_v", layer, v.reshape(count, heads, value_wide), None)
        q, k = q.repeat_interleave(share, 1), k.repeat_interleave(share, 1)
        share_written, _ = model.site("delta_share", layer, torch.sigmoid(writes), None)
        fade, _ = model.site("delta_fade", layer, torch.exp(-torch.exp(raw[name + "A_log"]) * torch.nn.functional.softplus(fades + raw[name + "dt_bias"])), None)
        kept = torch.zeros(heads, key_wide, value_wide, dtype=F)
        read, there, written = (torch.zeros(count, heads, value_wide, dtype=F) for _ in range(3))
        reach = torch.zeros(count, dtype=F)
        for at in range(count):
            kept = kept * fade[at][:, None, None]
            there[at] = (kept * k[at][:, :, None]).sum(1)
            written[at] = (v[at] - there[at]) * share_written[at][:, None]
            kept = kept + k[at][:, :, None] * written[at][:, None, :]
            read[at] = (kept * q[at][:, :, None]).sum(1)
            reach[at] = kept.abs().max()
        if model.recording:  # what the matrix gives for a key, what is written, the matrix as the text leaves it, and how far it reached at each position
            for kind, value in (("delta_there", there), ("delta_written", written), ("delta_kept", kept), ("delta_reach", reach)):
                model.site(kind, layer, value, None)
        read, _ = model.site("delta_read", layer, read, None)
        gate = gate.reshape(count, heads, value_wide)
        curve = torch.sigmoid(gate) if self.gate_is_a_sigmoid else gate * torch.sigmoid(gate)
        out = read * torch.rsqrt((read * read).mean(-1, keepdim=True) + model.config["rms_norm_eps"]) * raw[name + "norm.weight"] * curve
        out, _ = model.site("delta_out", layer, out.reshape(count, heads * value_wide), None)
        if model.heads_out:  # the last matrix's columns lie in another order of heads than the model's: the heads are given to it in that order
            out = out.reshape(count, heads, value_wide)[:, heads_at(model.heads_out, self.key_heads, heads)].reshape(count, heads * value_wide)
        return model.product(out, None, w[name + "out_proj.weight"])


@dataclasses.dataclass(frozen=True)
class Layout:
    """A layer's own numbers of attention, in a model whose layers differ in them: how many heads ask and how many
    heads of keys and values answer, a head's width, how many of a head's pairs of columns are turned by the
    position (``pairs``; as the model's files have a head, pair j is column j against column j + head/2, turned by
    the position times theta^(-j / (head/2))), how many positions a position looks at, itself among them
    (``window``; None: every one up to itself), whether a head's value is the key's sum as the matrix gave it
    (``v_from_k``: the layer has no matrix for values), whether a head's value is brought to length one or taken as
    its matrix gives it (``values_normed``), and whether what attention gives is multiplied, number by number, by
    the sigmoid of a matrix's sums of what the layer reads (``gate``)."""

    heads: int
    head: int
    kv_heads: int
    pairs: int
    theta: float
    window: int | None
    v_from_k: bool
    values_normed: bool = True
    gate: bool = False

    def order(self):
        """A head's columns with the turned pairs first: then the turned part is the head's first columns, column j
        against column j + pairs, as a part-turned head is laid out everywhere here."""
        half = self.head // 2
        return [*range(self.pairs), *range(half, half + self.pairs), *range(self.pairs, half), *range(half + self.pairs, self.head)]


def layouts_of(config):
    """Each layer's numbers of attention in a model of Gemma 4's family, as the library takes them from the
    configuration: a layer that looks at everything has heads of a width of its own, and (where a value is the
    key's sum) a number of heads of keys of its own. A configuration the library itself saved says those two for
    each such layer outright (``per_layer_config``), and is then taken at its word, as the library takes it; the
    models as given out leave them to be worked out."""
    eq, said, found, widths = config.get("attention_k_eq_v", True), config.get("per_layer_config"), [], {}
    if said is not None:
        said = {int(layer): own for layer, own in said.items()}  # (the library writes a layer's number as text, with zeros before it: "05")
    for layer, kind in enumerate(config["layer_types"]):
        if kind not in ("sliding_attention", "full_attention"):
            raise ValueError(f"the model's configuration names a kind of layer not computed here: {kind!r}")
        everything = kind == "full_attention"
        if said is None:
            head = config.get("global_head_dim", 512) if everything else config["head_dim"]
            fewer = config.get("num_global_key_value_heads") if everything and eq else None
        else:
            own = said.get(layer) or {}
            other = sorted(set(own) - {"head_dim", "num_key_value_heads"})
            if other:
                raise ValueError(f"the model's configuration gives layer {layer} a {other[0]} of its own (per_layer_config): not computed here")
            head, fewer = own.get("head_dim", config["head_dim"]), own.get("num_key_value_heads")
        if widths.setdefault(kind, head) != head:  # (the library has one table of turnings to a kind of layer)
            raise ValueError(f"the model's configuration gives layers of one kind ({kind}) heads of different widths: not computed here")
        turning = config["rope_parameters"][kind]
        how = turning.get("rope_type", "default")
        if how not in ("default", "proportional"):
            raise ValueError(f"the model's configuration says rope_type = {how!r}: not computed here")
        pairs = head // 2 if how == "default" else int(turning.get("partial_rotary_factor", 1.0) * head // 2)
        found.append(Layout(config["num_attention_heads"], head, config["num_key_value_heads"] if fewer is None else fewer, pairs,
                            turning["rope_theta"], None if everything else config["sliding_window"], bool(config.get("attention_k_eq_v")) and everything))
    return found


class NormedAttention:
    """Attention as Gemma 4 has it, a layer by its own numbers (``Layout``). Every head's query and key are divided
    by the root of their mean square, with a gain, and turned by the position (where the layer turns any pair); a
    head's value is brought to length one, with no gain, and is not turned; a score is the sum of a query against
    a key as it is (nothing divides it); a position looks at the positions of its layer's window; and what
    attention gives goes through the last matrix with no gate.

    Muse Glimmer has the same with two of the layer's numbers the other way: a value is taken as its matrix gives
    it, and what attention gives is multiplied by the sigmoid of a gate, a matrix's sums of what the layer reads
    (``Layout.values_normed``, ``Layout.gate``).

    The library divides a value by the root of its mean square, which leaves it longer than one by the root of
    the head's width. What the last matrix makes is normalised before it is added (``OneStreamNormedBack``), so
    that length changes nothing but the small number under that root, which is divided by the width to match.

    The model's files are read with every head's turned pairs first (``Folded``): what is turned here is a head's
    first columns. Here it is only computed as the library computes it (and the values that pass are kept, for
    the grids)."""

    def __init__(self, layout):
        self.at = layout

    def names(self, layer):
        name = f"layers.{layer}.self_attn."
        return ({name + f"{short}_proj.weight" for short in ("qko" if self.at.v_from_k else "qkvo")} | {name + "q_norm.weight", name + "k_norm.weight"}
                | ({name + "gate_proj.weight"} if self.at.gate else set()))

    def forward(self, model, layer, x, fx, how, w, positions):
        if not plainly(how):
            raise NotImplementedError("attention with every head normalised is computed here as the library computes it, and no other way")
        at, name, count, small = self.at, f"layers.{layer}.self_attn.", len(positions), model.config["rms_norm_eps"]

        def over_root(y):
            return y * torch.rsqrt((y * y).mean(-1, keepdim=True) + small)

        q, _ = model.site("q_sum", layer, model.product(x, fx, w[name + "q_proj.weight"]).reshape(count, at.heads, at.head), None)
        k, _ = model.site("k_sum", layer, model.product(x, fx, w[name + "k_proj.weight"]).reshape(count, at.kv_heads, at.head), None)
        v = k if at.v_from_k else model.site("v_sum", layer, model.product(x, fx, w[name + "v_proj.weight"]).reshape(count, at.kv_heads, at.head), None)[0]
        q, _ = model.site("q", layer, over_root(q) * model.gain(name + "q_norm.weight"), None)
        k, _ = model.site("k", layer, over_root(k) * model.gain(name + "k_norm.weight"), None)
        v, _ = model.site("v", layer, over_root(v) / math.sqrt(at.head) if at.values_normed else v, None)
        part = 2 * at.pairs
        q, k = (torch.cat([turned(y[..., :part].transpose(0, 1), positions, at.theta, False, span=at.head // 2), y[..., part:].transpose(0, 1)], -1) for y in (q, k))
        share = at.heads // at.kv_heads
        back = positions[:, None] - positions[None, :]  # how far before the asking position the offering one is
        seen = (back >= 0) if at.window is None else (back >= 0) & (back < at.window)
        scores = q @ k.repeat_interleave(share, 0).transpose(1, 2)
        mixed = torch.softmax(scores.masked_fill(~seen, -math.inf), -1) @ v.transpose(0, 1).repeat_interleave(share, 0)
        mixed = mixed.transpose(0, 1).reshape(count, at.heads * at.head)
        if at.gate:
            mixed = mixed * torch.sigmoid(model.site("attn_gate", layer, model.product(x, fx, w[name + "gate_proj.weight"]), None)[0])
        mixed, fm = model.site("o_in", layer, mixed, None)
        return model.product(mixed, fm, w[name + "o_proj.weight"])


class DenseBesideMixture:
    """A layer's feed-forward as Gemma 4's models with experts have it: the one gate, up and down that every
    position goes through, and beside them a mixture of experts. What each of the two makes is normalised with
    gains of its own, and the two are added.

    The router and the experts do not read what the dense step reads. Both read the stream itself, normalised:
    the router with gains of its own (the stream at length one, times a number to each column), the experts with
    another set of gains. A position goes through the ``chosen`` best experts (of equal scores the lower-numbered),
    each a gate, an up and a down of its own, counted for its part of the softmax of the chosen ones' scores times
    a number of that expert's own (so the weights do not add up to 1 exactly).

    Here it is only computed as the library computes it (and the values that pass are kept, for the grids)."""

    def __init__(self, shapes, chosen, curve):
        self.dense, self.curve, self.chosen = Dense(curve), curve, chosen
        self.experts, both, _ = shapes["layers.0.experts.gate_up_proj"]
        self.inner = both // 2
        self.picked = None  # with a list: every layer's choices (positions x chosen) are added to it, in the order computed

    def names(self, layer):
        name = f"layers.{layer}."
        return self.dense.names(layer) | {name + short for short in (
            "experts.gate_up_proj", "experts.down_proj", "router.proj.weight", "router.scale", "router.per_expert_scale",
            "pre_feedforward_layernorm_2.weight", "post_feedforward_layernorm_1.weight", "post_feedforward_layernorm_2.weight")}

    def forward(self, model, layer, x, fx, how, w, stream=None):
        if not plainly(how):
            raise NotImplementedError("a dense step beside a mixture of experts is computed here as the library computes it, and no other way")
        raw, name, small = model.raw, f"layers.{layer}.", model.config["rms_norm_eps"]

        def over_root(y):
            return y * torch.rsqrt((y * y).mean(-1, keepdim=True) + small)

        made, _ = model.site("beside_dense_made", layer, self.dense.forward(model, layer, x, fx, how, w), None)
        dense, _ = model.site("beside_dense, before the gain", layer, over_root(made), None)
        dense, _ = model.site("beside_dense", layer, dense * model.gain(name + "post_feedforward_layernorm_1.weight"), None)
        bare = model.streams.bare(model, layer, stream)
        asked, _ = model.site("route_in", layer, bare * raw[name + "router.scale"], None)
        scores, _ = model.site("route", layer, asked @ raw[name + "router.proj.weight"].T, None)
        picked = torch.argsort(-scores, dim=-1, stable=True)[:, :self.chosen]
        if self.picked is not None:
            self.picked.append(picked)
        weights = torch.softmax(torch.gather(scores, 1, picked), -1) * raw[name + "router.per_expert_scale"][picked]
        read, _ = model.site("norm_experts", layer, bare * model.gain(name + "pre_feedforward_layernorm_2.weight"), None)
        total = torch.zeros_like(x)
        for expert in torch.unique(picked).tolist():
            rows, slots = torch.where(picked == expert)
            both = read[rows] @ raw[name + "experts.gate_up_proj"][expert].T
            gate, _ = model.site("expert_gate", layer, both[:, :self.inner], None)
            up, _ = model.site("expert_up", layer, both[:, self.inner:], None)
            curve, _ = model.site("expert_curve", layer, self.curve(gate), None)
            inner, _ = model.site("expert_down_in", layer, curve * up, None)
            made, _ = model.site("expert", layer, inner @ raw[name + "experts.down_proj"][expert].T, None)
            total[rows] += weights[rows, slots, None] * made
        total, _ = model.site("beside_experts_made", layer, total, None)
        experts, _ = model.site("beside_experts, before the gain", layer, over_root(total), None)
        experts, _ = model.site("beside_experts", layer, experts * model.gain(name + "post_feedforward_layernorm_2.weight"), None)
        return dense + experts


class OneStream:
    """A position's stream as one row of numbers. Before a step it is normalised (a gain to each layer and step);
    what the step makes is added to it; before the scores it is normalised once more."""

    def names(self, layers):
        return {"norm.weight"} | {f"layers.{layer}.{which}_layernorm.weight" for layer in range(layers) for which in ("input", "post_attention")}

    def begun(self, model, entering, how):
        return model.site("resid", 0, entering, how.resid)

    def before(self, model, layer, step, h, fh, how):
        """What the step reads, its grid, and what ``after`` needs."""
        first = step == "attn"
        gain = model.gain(f"layers.{layer}." + ("input_layernorm.weight" if first else "post_attention_layernorm.weight"))
        return (*model.norm(h, fh, gain, how, "norm_" + step, layer, 2 * layer + (0 if first else 1)), h)

    def after(self, model, layer, step, kept, added, how):
        return model.site("resid", 2 * layer + (1 if step == "attn" else 2), kept + added, how.resid)

    def ended(self, model, h, fh, how):
        return model.norm(h, fh, model.gain("norm.weight"), dataclasses.replace(how, fold=False), "norm_last", 0, 2 * model.layers)


class OneStreamNormedBack:
    """A position's stream as one row of numbers, in the models that normalise what a step makes before adding it
    (Gemma 4). Before a step the stream is normalised, with a gain to each layer and step; what the step makes is
    divided by the root of its own mean square and multiplied by a gain of its own, and that is added.

    ``small``: the small number under the root where the stream is read, layer by layer and once more for the
    scores: the stream is kept here without the constants the model multiplies it by (``Folded``), so the model's
    small number is smaller or larger by them. ``small_back``: the one under the root of what a layer's attention
    makes (which is shorter here than the library has it: ``NormedAttention``); what the feed-forward step makes
    has the model's own."""

    def __init__(self, small, small_back, own):
        self.small, self.small_back, self.own = small, small_back, own

    def names(self, layers):
        return {"norm.weight"} | {f"layers.{layer}.{which}_layernorm.weight" for layer in range(layers)
                                  for which in ("input", "post_attention", "pre_feedforward", "post_feedforward")}

    def begun(self, model, entering, how):
        return model.site("resid", 0, entering, how.resid)

    def bare(self, model, layer, h):
        """The stream as a layer reads it before any gain: over the root of its mean square."""
        return h * torch.rsqrt((h * h).mean(-1, keepdim=True) + self.small[layer])

    def before(self, model, layer, step, h, fh, how):
        if not plainly(how):
            raise NotImplementedError("a stream whose steps are normalised before they are added is computed here as the library computes it, and no other way")
        first = step == "attn"
        gain = model.gain(f"layers.{layer}." + ("input_layernorm.weight" if first else "pre_feedforward_layernorm.weight"))
        return (*model.norm(h, fh, gain, how, "norm_" + step, layer, 2 * layer + (0 if first else 1), small=self.small[layer]), h)

    def after(self, model, layer, step, kept, added, how):
        first = step == "attn"
        small = self.small_back[layer] if first else self.own
        added, _ = model.site(f"made_{step}", layer, added, None)
        back, _ = model.site(f"back_{step}, before the gain", layer, added * torch.rsqrt((added * added).mean(-1, keepdim=True) + small), None)
        back, _ = model.site(f"back_{step}", layer, back * model.gain(f"layers.{layer}." + ("post_attention_layernorm.weight" if first else "post_feedforward_layernorm.weight")), None)
        return model.site("resid", 2 * layer + (1 if first else 2), kept + back, how.resid)

    def ended(self, model, h, fh, how):
        return model.norm(h, fh, model.gain("norm.weight"), how, "norm_last", 0, 2 * model.layers, small=self.small[model.layers])


class SeveralStreams:
    """A position's stream as several rows beside one another (the token's row copied, to begin with). Before a
    step, each is divided by the root of its mean square, with a gain. All of them together go through a narrow
    matrix (over their number, then the curve) and a wide one, and the sigmoid of that is a weight for every number
    of every stream; the step reads the streams' mean, each number by its weight. What the step makes is added to
    every stream, times a number of that stream's own: twice the sigmoid of a third product of the normalised
    streams, over their number. The streams that are added to are the ones that came, not the normalised ones.
    Before the scores they are mixed once more, and that is what the scores are taken of.

    Here it is only computed as the library computes it (and the values that pass are kept, for the grids)."""

    PARTS = ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight")

    def __init__(self, config):
        self.count = config["hc_count"]

    def names(self, layers):
        last = {"hyper_connection_mixer." + part for part in self.PARTS}
        return last | {f"layers.{layer}.{step}_hyper_connection.{part}" for layer in range(layers) for step in ("attn", "mlp") for part in (*self.PARTS, "block_inject_weight.weight")}

    def begun(self, model, entering, how):
        if not plainly(how):
            raise NotImplementedError("a model with several streams to a position is computed here as the library computes it, and no other way")
        return model.site("resid", 0, entering.repeat(1, self.count), None)

    def normalised(self, model, h, gain):
        """Each stream over the root of its mean square, with its gain: positions x streams x width."""
        apart = h.reshape(len(h), self.count, model.width)
        return apart * torch.rsqrt((apart * apart).mean(-1, keepdim=True) + model.config["rms_norm_eps"]) * gain.reshape(self.count, model.width)

    def mixed(self, model, name, number, h):
        raw = model.raw
        if model.recording:  # each stream over the root of its mean square, before its gain: what the whole-number model's first grid is chosen on
            model.site("streams, before the gain", number, self.normalised(model, h, torch.ones(self.count * model.width, dtype=F)), None)
        normed, _ = model.site("streams", number, self.normalised(model, h, model.gain(name + "hc_norm.weight")), None)
        beside = normed.reshape(len(h), -1)
        low, _ = model.site("streams_low", number, beside @ raw[name + "input_mix_weight_down.weight"].T / self.count, None)
        low = low * torch.sigmoid(low)
        weights, _ = model.site("streams_weights", number, low @ raw[name + "input_mix_weight_up.weight"].T, None)
        read, _ = model.site("streams_read", number, (torch.sigmoid(weights).reshape(normed.shape) * normed).mean(1), None)
        return read, beside

    def before(self, model, layer, step, h, fh, how):
        name, number = f"layers.{layer}.{step}_hyper_connection.", 2 * layer + (0 if step == "attn" else 1)
        read, beside = self.mixed(model, name, number, h)
        back, _ = model.site("streams_back", number, beside @ model.raw[name + "block_inject_weight.weight"].T / self.count, None)
        return read, None, (h, 2 * torch.sigmoid(back))

    def after(self, model, layer, step, kept, added, how):
        h, by = kept
        return model.site("resid", 2 * layer + (1 if step == "attn" else 2), h + (by[:, :, None] * added[:, None, :]).reshape(len(h), -1), None)

    def ended(self, model, h, fh, how):
        return self.mixed(model, "hyper_connection_mixer.", 2 * model.layers, h)[0], None


def odd_numbers_of_places(tokens, places, table, seed):
    """The fixed odd number each place of an n-gram is multiplied by (the token's own place first), for the
    ``table``-th such table of a model that knows ``tokens`` tokens: made from the seed by a mixing of bits that is
    the same everywhere (SplitMix64), and small enough that a token's number times it stays below 2^63."""
    mask, step = 2**64 - 1, 0x9E3779B97F4A7C15

    def mixed(value):
        value = (value + step) & mask
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        return value ^ (value >> 31)

    half = max(1, ((2**63 - 1) // max(tokens, 1)) // 2)
    return [2 * (mixed((seed + 10007 * table + step * (place + 1)) & mask) % half) + 1 for place in range(places)]


def primes_from(first, count):
    """The ``count`` primes from ``first`` on: the rows of a table's heads, one after another."""
    found, at = [], first
    while len(found) < count:
        if at > 1 and all(at % by for by in range(2, math.isqrt(at) + 1)):
            found.append(at)
        at += 1
    return found


def streams_of(config):
    """How this model keeps a position's stream, from what its configuration says."""
    return SeveralStreams(config) if (config.get("hc_count") or 1) > 1 else OneStream()


class TableByTokens:
    """What some models add to the streams before one of their layers, read from a large table by the token and
    the one or two before it. The table has several heads, half of them for a token and the one before, half for
    a token and the two before; a head has a prime number of rows. Which row: each token's number times a fixed odd
    number of its place (the token's own, the one before, the one before that), the products combined bit by bit
    (exclusive or), the remainder over the head's rows. All in whole numbers. The tokens before do not reach back
    across an end-of-text token, nor before the text: what is missing counts as that token.

    The rows of a position, end to end, are as wide as the model. One matrix makes of them a key for every stream,
    another a value for all. Each stream, and each key, is divided by the root of its mean square, with a gain;
    their sum of products, over the root of the width, is put through a root that keeps the sign, and a sigmoid: a
    number for that stream, by which the value is multiplied. That is added to the stream; and so is, of the same
    (normalised again, with a gain), each number summed with the same number of three positions before, every
    third position back, by weights of its own, through the curve.

    Here it is only computed as the library computes it (and the values that pass are kept, for the grids)."""

    def __init__(self, config, shapes, layer):
        self.name = f"layers.{layer}.ple."
        table = self.name + "ple_embedding.ngram_embedding."
        self.pieces = sorted((key for key in shapes if key.startswith(table)), key=lambda key: int(key.split("shard_")[1].split(".")[0]) if "shard_" in key else 0)
        self.rows = [shapes[key][0] for key in self.pieces]  # the table may be kept in several pieces, one after another
        self.size, self.per, self.back = config["ngram_size"], config["heads_per_ngram"], config.get("ple_conv_kernel_size", 4)
        end = config["eos_token_id"]
        self.end = end[0] if isinstance(end, list) else end
        if self.size < 2 or not self.pieces:
            raise ValueError(f"the model's configuration says ngram_size = {self.size} and its files hold {len(self.pieces)} pieces of the table: not computed here")
        # The numbers the rows are found by follow from what the model says of itself; its files hold them too.
        which = sorted(config["ple_layer_ids"]).index(layer + 1)
        heads = (self.size - 1) * self.per
        self.by = odd_numbers_of_places(config["vocab_size"], self.size, which, config.get("seed", 1234))
        self.sizes = primes_from(config["ngram_vocab_size_base"], (which + 1) * heads)[which * heads:]
        self.starts = [sum(self.sizes[:head]) for head in range(heads)]
        if sum(self.sizes) > sum(self.rows):
            raise ValueError(f"the table before layer {layer} has {sum(self.rows)} rows, and its heads need {sum(self.sizes)}")

    def names(self):
        short = ("key_proj.weight", "value_proj.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight", "conv1d.weight",
                 "ple_embedding.layer_multipliers", "ple_embedding.ngram_heads_vocab_sizes", "ple_embedding.ngram_heads_offsets")
        return {self.name + part for part in short} | set(self.pieces)

    def which(self, model, tokens):
        """The rows of the table each position reads: positions x heads."""
        count = len(tokens)
        by, sizes, starts = (torch.tensor(numbers, dtype=torch.long) for numbers in (self.by, self.sizes, self.starts))
        for part, mine in (("layer_multipliers", by), ("ngram_heads_vocab_sizes", sizes), ("ngram_heads_offsets", starts)):
            if self.name + "ple_embedding." + part not in model.shapes:  # (a source need not carry them: they follow from the configuration)
                continue
            theirs = model.raw[self.name + "ple_embedding." + part]
            if not theirs.is_floating_point() and not torch.equal(theirs, mine):  # (a source that gives every tensor in floating point cannot be asked)
                raise ValueError(f"{self.name}ple_embedding.{part} in the model's files is not what the model's configuration gives: {theirs.tolist()} against {mine.tolist()}")
        mine = torch.tensor(list(tokens), dtype=torch.long)
        before = [mine]
        for back in range(1, self.size):  # the token ``back`` places before, or the end-of-text token where there is none to reach
            there = torch.cat([torch.full((back,), self.end, dtype=torch.long), mine[:count - back]])[:count]
            cut = torch.zeros(count, dtype=torch.bool)
            for step in range(1, back + 1):
                cut |= torch.cat([torch.ones(step, dtype=torch.bool), mine[:count - step] == self.end])[:count]
            before.append(torch.where(cut, torch.full_like(there, self.end), there))
        rows, combined = [], before[0] * by[0]
        for many in range(2, self.size + 1):
            combined = combined ^ (before[many - 1] * by[many - 1])
            heads = slice((many - 2) * self.per, (many - 1) * self.per)
            rows.append(combined[:, None] % sizes[heads][None] + starts[heads][None])
        return torch.cat(rows, 1)

    def read(self, model, rows):
        """Those rows, a position's end to end: asked of the model's source row by row, the table never read whole."""
        flat, out, first = rows.reshape(-1), None, 0
        for key, count in zip(self.pieces, self.rows):
            here = (flat >= first) & (flat < first + count)
            if bool(here.any()):
                read = model.source.rows(key, (flat[here] - first).tolist()).to(F)
                out = torch.zeros(len(flat), read.shape[1], dtype=F) if out is None else out
                out[here] = read
            first += count
        return out.reshape(len(rows), -1)

    def forward(self, model, layer, h, tokens, how, streams):
        if not plainly(how):
            raise NotImplementedError("what is read from a table by the tokens is computed here as the library computes it, and no other way")
        raw, name, count, width = model.raw, self.name, len(tokens), model.width
        read, _ = model.site("table_rows", layer, self.read(model, self.which(model, tokens)), None)
        summed_keys, _ = model.site("table_keys_sum", layer, read @ raw[name + "key_proj.weight"].T, None)
        keys, _ = model.site("table_keys", layer, streams.normalised(model, summed_keys, model.gain(name + "norm_key.weight")), None)
        value, _ = model.site("table_value", layer, read @ raw[name + "value_proj.weight"].T, None)
        asked, _ = model.site("table_asked", layer, streams.normalised(model, h, model.gain(name + "norm_query.weight")), None)
        if model.recording:  # each over the root of its mean square, before its gain: what the whole-number model's grids for them are chosen on
            one = torch.ones(streams.count * width, dtype=F)
            model.site("table_keys, before the gain", layer, streams.normalised(model, summed_keys, one), None)
            model.site("table_asked, before the gain", layer, streams.normalised(model, h, one), None)
        told, _ = model.site("table_told", layer, (keys * asked).sum(-1, keepdim=True) / math.sqrt(width), None)
        told = torch.sqrt(told.abs().clamp_min(1e-6)) * torch.sign(told)
        added, _ = model.site("table_added", layer, torch.sigmoid(told) * value[:, None, :], None)
        again, _ = model.site("table_again", layer, streams.normalised(model, added.reshape(count, -1), model.gain(name + "norm_conv.weight")).reshape(count, -1), None)
        if model.recording:
            model.site("table_again, before the gain", layer, streams.normalised(model, added.reshape(count, -1), torch.ones(streams.count * width, dtype=F)), None)
        taps = raw[name + "conv1d.weight"][:, 0, :]  # a number's weights: the last is the position's own, the one before it ``size`` positions back, ...
        reach = (taps.shape[1] - 1) * self.size
        padded = torch.cat([torch.zeros(reach, again.shape[1], dtype=F), again])
        summed, _ = model.site("table_summed", layer, sum(padded[j * self.size:j * self.size + count] * taps[:, j] for j in range(taps.shape[1])), None)
        return added.reshape(count, -1) + summed * torch.sigmoid(summed)


def tables_of(config, shapes):
    """For each layer, what is read from a table by the tokens before it (None: nothing)."""
    before = {number - 1 for number in config.get("ple_layer_ids") or []}  # the model numbers its layers from 1 here
    if before and (config.get("hc_count") or 1) < 2:
        raise ValueError("the model's configuration says ple_layer_ids without several streams (hc_count): not computed here")
    return [TableByTokens(config, shapes, layer) if layer in before else None for layer in range(config["num_hidden_layers"])]


class ReadAsFiled:
    """What the families whose files are computed just as they lie have in common: the tensors are taken as the
    files hold them, the stream and the feed-forward step are told from the configuration's keys and the files'
    shapes, and the scores are the last sums as they are."""

    left_out = ("visual.", "mtp.")  # the parts of a model's files that a text never goes through, or the library itself does not load
    cap = staticmethod(lambda config: None)  # the scores are not bent towards a limit

    def read(self, source):
        return source

    def feed(self, config, shapes):
        return feed_of(config, shapes, self)

    def streams(self, config, source):
        return streams_of(config)


class AttentionThroughout(ReadAsFiled):
    """The families whose every layer is attention and a feed-forward step. A normalisation's gains are kept as they
    are; where the feed-forward step is a mixture of experts and the configuration does not say whether the chosen
    experts' weights are made to add up to 1, they are not (the softmax over all the experts, as it is)."""

    gains_over_one = False
    chosen_add_up = False

    def mixers(self, config):
        """How each of the model's layers mixes its positions."""
        if config.get("layer_types") is not None:
            raise ValueError("the model's configuration names kinds of layers (layer_types), which its family has none of: not computed here")
        return [Attention()] * config["num_hidden_layers"]


class LayersOfTwoKinds(ReadAsFiled):
    """The families whose layers are of two kinds, named layer by layer (``layer_types``): attention with a gate, and
    a layer that keeps a matrix. A normalisation's gains are kept as what they are over 1; the chosen experts'
    weights add up to 1 unless the configuration says otherwise (as given out, it says nothing)."""

    gains_over_one = True
    chosen_add_up = True

    def mixers(self, config):
        kinds = config.get("layer_types")
        if kinds is None:
            raise ValueError("the model's configuration does not name its layers' kinds (layer_types), which its family always does")
        # ("indexed_attention" is what the library, saving a model whose attention looks at chosen positions, calls
        # what the models given out call "full_attention": whether positions are chosen is told by the budget for it.)
        made = {"full_attention": GatedAttention, "indexed_attention": GatedAttention, "linear_attention": GatedDelta}
        if "indexed_attention" in kinds and not config.get("indexer_budget"):
            raise ValueError("the model's configuration names attention over chosen positions and gives no budget for it (indexer_budget)")
        unknown = sorted(set(kinds) - set(made))
        if unknown:
            raise ValueError(f"the model's configuration names a kind of layer not computed here: {unknown[0]!r}")
        return [made[kind](config) for kind in kinds]


STORED = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64}  # how a file says a tensor's numbers are kept


class Folded:
    """A Gemma 4 model's tensors (from ``source``) as they are computed here, which is not as the files hold them.
    Three things the model does at every position are done to the weights instead, once:

    - The model multiplies a token's row by a constant as it enters the stream, and the whole stream by a number
      of each layer's own at the layer's end (``layer_scalar``). Every reading of the stream divides it by the root
      of its mean square first, so how large the stream is matters only against what is added to it. The stream is
      kept here without those constants (the model's stream over ``scales[layer]``, their product so far), and what
      a layer adds is made smaller by the same: the gains of the two normalisations after a layer's steps are
      divided by it. A layer's number must be above 0 for that (0 would empty the stream, a number below 0 turn it
      round), or the model is refused.
    - The router reads the stream at length one, times a number to each column: its gains here are those numbers
      over the root of the width, for the stream over the root of its mean square as every step has it.
    - A layer that turns only some of a head's pairs of columns has every head's columns put in the order
      ``Layout.order`` gives (the rows of the query's and the key's matrices, their gains), and, where a value is
      the key's sum, the columns of the last matrix in the same order, head by head of those that ask.

    The constant a token's row is multiplied by is the root of the width as the library has it: a 32-bit number
    brought to the kind of number the weights are kept in (for 5,376 in bfloat16 that is 73.5, not 73.32...)."""

    def __init__(self, source, config, layouts):
        kinds = getattr(source, "kinds", None)
        if kinds is None:
            raise ValueError("a model of this family is read from its own files, or from a file whose original says how it keeps its numbers: "
                             "how the weights are kept decides a constant of the model")
        self.source, self.said, self.heads_out, self.layouts, self.width = source, source.said, source.heads_out, layouts, config["hidden_size"]
        self.scales = [float(torch.tensor(self.width ** 0.5, dtype=torch.float32).to(STORED[kinds["embed_tokens.weight"]]))]
        for layer in range(config["num_hidden_layers"]):
            own = source.read(f"layers.{layer}.layer_scalar")
            if own.numel() != 1 or not float(own) > 0:
                raise ValueError(f"layer {layer} multiplies the stream by {own.reshape(-1).tolist()}: one number above 0 is what is computed here")
            self.scales.append(self.scales[-1] * float(own))
        self.shapes = {name: shape for name, shape in source.shapes.items() if not name.endswith(".layer_scalar")}

    def read(self, name):
        held, found = self.source.read(name), re.fullmatch(r"layers\.(\d+)\.(.+)", name)
        if not found:
            return held
        layer, short = int(found[1]), found[2]
        at = self.layouts[layer]
        order = at.order()
        if short in ("post_attention_layernorm.weight", "post_feedforward_layernorm.weight"):
            return held / self.scales[layer]
        if short == "router.scale":
            return held * self.width ** -0.5
        if order != list(range(at.head)):
            if short in ("self_attn.q_proj.weight", "self_attn.k_proj.weight"):
                return held.reshape(-1, at.head, held.shape[1])[:, order].reshape(held.shape)
            if short in ("self_attn.q_norm.weight", "self_attn.k_norm.weight"):
                return held[order]
            if short == "self_attn.o_proj.weight" and at.v_from_k:
                return held.reshape(held.shape[0], at.heads, at.head)[:, :, order].reshape(held.shape)
        return held

    def rows(self, name, which):
        return self.source.rows(name, which)  # (only ever a table of tokens' rows, which is read as it is)

    def blocks(self, name):
        return None  # read as numbers: a tensor changed here is no longer the runs the file kept

    turning = None  # (and for the same reason none is given as its file keeps it turned)

    def turned(self, name):
        return None


class StepsNormedBack:
    """Gemma 4's family: every layer attention with every head normalised (``NormedAttention``) and a feed-forward
    step, dense or dense beside a mixture of experts; what a step makes is normalised before it is added
    (``OneStreamNormedBack``); the model's constants are taken into the weights as they are read (``Folded``);
    and the scores are bent towards a limit (``cap``: a score s is given as cap * tanh(s / cap)). A normalisation's
    gains are kept as they are."""

    gains_over_one = False
    left_out = ("vision_tower.", "embed_vision.")  # what reads pictures, which a text never goes through
    cap = staticmethod(lambda config: config.get("final_logit_softcapping"))

    def checked(self, config):
        for switch, plain in (("hidden_size_per_layer_input", 0), ("num_kv_shared_layers", 0), ("use_double_wide_mlp", False), ("attention_bias", False)):
            if config.get(switch, plain) not in (plain, None):
                raise ValueError(f"the model's configuration says {switch} = {config[switch]!r}: not computed here")
        if config.get("use_bidirectional_attention") == "all":
            raise ValueError("the model's configuration says use_bidirectional_attention = 'all': a text read both ways is not computed here")
        if config.get("hidden_activation") not in CURVES:
            raise ValueError(f"the model's configuration says hidden_activation = {config.get('hidden_activation')!r}: not computed here")
        return config

    def read(self, source):
        config = self.checked(source.said.get("text_config", source.said))
        return Folded(source, config, layouts_of(config))

    def mixers(self, config):
        return [NormedAttention(layout) for layout in layouts_of(self.checked(config))]

    def feed(self, config, shapes):
        curve = CURVES[config["hidden_activation"]]
        return DenseBesideMixture(shapes, config["top_k_experts"], curve) if config.get("enable_moe_block") else Dense(curve)

    def streams(self, config, source):
        small = config["rms_norm_eps"]
        return OneStreamNormedBack([small / scale ** 2 for scale in source.scales], [small / layout.head for layout in source.layouts], small)


class TakenIn:
    """A Muse Glimmer model's tensors (from ``source``) as they are computed here, which is not as the files hold
    them. What the model does with constants at every position is done to the weights instead, once:

    - a token's row is divided by the root of its mean square as it enters the stream (``rows_normed``): the table
      is kept with its rows so divided;
    - a layer's four normalisations keep their gains as what they are over 1 (``over_one``: the names' endings),
      and are given here as the gains; the last normalisation's are kept as they are;
    - a head's query is divided by the root of its mean square, multiplied by one number for the whole model, and
      a score is then divided by the root of a head's width; a key is divided by the root of its mean square and
      nothing more. The model has no tensors for that: the gains attention reads here (a row to a layer for the
      queries, one for the keys) are made of those constants, every number of a row the same;
    - the scores are multiplied by one number before they are bent: the last normalisation's gains are kept
      times it, which is the same product and leaves the scores' matrix as its file has it.

    A tensor changed here is no longer the runs of small whole numbers its file may keep it in; every other one
    is given as the source gives it."""

    heads_out = 0

    def __init__(self, source, config, layouts, rows_normed, over_one):
        self.source, self.said, self.config, self.layouts, self.rows_normed, self.over_one = source, source.said, config, layouts, rows_normed, tuple(over_one)
        self.made = {f"layers.{layer}.self_attn.{short}_norm.weight": torch.full((at.head,), by, dtype=F) for layer, at in enumerate(layouts)
                     for short, by in (("q", config["qk_scale_factor"] / math.sqrt(at.head)), ("k", 1.0))}
        held = sorted(set(self.made) & set(source.shapes))
        if held:  # (a file that says them itself is read by what names its tensors, which decides what they mean)
            raise ValueError(f"the model's files hold {held[0]!r}: a gain this model has as a constant of its configuration, not as a tensor")
        self.shapes = {**source.shapes, **{name: tuple(row.shape) for name, row in self.made.items()}}
        self.turning = source.turning

    def _row_normed(self, rows):
        return rows * torch.rsqrt((rows * rows).mean(-1, keepdim=True) + self.config["rms_norm_eps"]) if self.rows_normed else rows

    def read(self, name):
        if name in self.made:
            return self.made[name]
        held = self.source.read(name)
        if name == "embed_tokens.weight":
            return self._row_normed(held)
        held = held + 1 if name.endswith(self.over_one) else held
        return held * self.config["output_multiplier"] if name == "norm.weight" else held

    def rows(self, name, which):
        return self._row_normed(self.source.rows(name, which))  # (only ever a table of tokens' rows)

    def blocks(self, name):
        return None if name in self.made or name in ("embed_tokens.weight", "norm.weight") or name.endswith(self.over_one) else self.source.blocks(name)

    @property
    def kept_in_runs(self):
        """Whether the files under this keep their matrices in runs of small whole numbers (the table of tokens,
        which is given here with its rows divided, is then written in runs of its own, like any matrix such a
        source keeps in floating point)."""
        return self.source.blocks("embed_tokens.weight") is not None

    def turned(self, name):
        return self.source.turned(name)


class GatedStepsNormedBack:
    """Muse Glimmer's family: every layer attention with every head's query and key normalised, a value taken as
    its matrix gives it and a gate of the layer's own on what attention gives (``NormedAttention`` by a layer's
    numbers), and a dense feed-forward step; what a step makes is normalised before it is added
    (``OneStreamNormedBack``); the model's constants are taken into the weights as they are read (``TakenIn``);
    and the scores are bent towards a limit. Three layers of every four, counted from the last, look at their last
    positions only and turn by the position; the fourth looks at everything and turns nothing."""

    gains_over_one = False  # (as the tensors are given here: ``TakenIn`` gives the gains themselves)
    left_out = ("vision_tower.", "vision_adapter.", "vision_projection.")  # what reads pictures, which a text never goes through
    cap = staticmethod(lambda config: config.get("final_logit_softcapping"))
    values_normed, gate, rows_normed = False, True, True
    over_one = ("input_layernorm.weight", "post_attention_layernorm.weight", "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight")

    def checked(self, config):
        if config.get("attention_bias", False):
            raise ValueError(f"the model's configuration says attention_bias = {config['attention_bias']!r}: not computed here")
        if config.get("hidden_activation") not in CURVES:
            raise ValueError(f"the model's configuration says hidden_activation = {config.get('hidden_activation')!r}: not computed here")
        how = (config.get("rope_parameters") or {}).get("rope_type", "default")
        if how != "default":
            raise ValueError(f"the model's configuration says rope_type = {how!r}: not computed here")
        return config

    def layouts(self, config):
        """Each layer's numbers of attention, as the library takes them from the configuration: a layer turns
        every pair of a head's columns or none (``layer_rope_theta``: the base of its angles, 0 for none)."""
        config, found = self.checked(config), []
        for layer, (kind, theta) in enumerate(zip(config["layer_types"], config["layer_rope_theta"], strict=True)):
            if kind not in ("sliding_attention", "full_attention"):
                raise ValueError(f"the model's configuration names a kind of layer not computed here: {kind!r}")
            found.append(Layout(config["num_attention_heads"], head_of(config), config["num_key_value_heads"], head_of(config) // 2 if theta else 0, float(theta or 1.0),
                                config["sliding_window"] if kind == "sliding_attention" else None, False, self.values_normed, self.gate))
        return found

    def read(self, source):
        config = self.checked(source.said.get("text_config", source.said))
        return TakenIn(source, config, self.layouts(config), self.rows_normed, self.over_one)

    def mixers(self, config):
        return [NormedAttention(layout) for layout in self.layouts(config)]

    def feed(self, config, shapes):
        return Dense(CURVES[config["hidden_activation"]])

    def streams(self, config, source):
        # (a value is not brought to length one here, so the number under the root of what attention makes is the model's own)
        return OneStreamNormedBack([config["rms_norm_eps"]] * (config["num_hidden_layers"] + 1), [config["post_norm_eps"]] * config["num_hidden_layers"], config["post_norm_eps"])


# A model's configuration names its family (``model_type``; a model that also takes pictures names the family of the
# part that reads text, apart or at the top), and the family says what the configuration's other keys mean: two
# families use one key for different things ("full_attention" is attention with a gate in one, attention with nothing
# of the sort in another), so a model is never recognised by which keys it happens to have.
FAMILIES = {
    "qwen2": AttentionThroughout(), "qwen2_moe": AttentionThroughout(), "granitemoe": AttentionThroughout(),
    "qwen3_5": LayersOfTwoKinds(), "qwen3_5_text": LayersOfTwoKinds(), "qwen3_5_moe": LayersOfTwoKinds(), "qwen3_5_moe_text": LayersOfTwoKinds(),
    "qwen4_moe": LayersOfTwoKinds(), "qwen4_moe_text": LayersOfTwoKinds(),
    "gemma4": StepsNormedBack(), "gemma4_text": StepsNormedBack(),
    "muse_glimmer": GatedStepsNormedBack(), "muse_glimmer_text": GatedStepsNormedBack(),
}


def head_of(config):
    """A head's width: the model's own where it gives one, or its width shared among its heads."""
    return config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]


class Said:
    """A model by what it says of itself alone, with none of its weights: the part of its configuration that reads
    text, how each of its layers mixes its positions, and a head's width. Enough for what follows from the
    configuration and from nothing else, such as its tables of turnings."""

    def __init__(self, said):
        self.config = said.get("text_config", said)
        self.family = family_of(said)
        self.mix, self.head = self.family.mixers(self.config), head_of(self.config)


def family_of(said, families=FAMILIES):
    """The family of a model, from what it says of itself; a model that names none, or one not among ``families``,
    is refused."""
    text = said.get("text_config")
    named = (text.get("model_type") if isinstance(text, dict) else None) or said.get("model_type")
    if named is None:
        raise ValueError("the model's configuration does not say what kind of model it is (model_type)")
    if named not in families:
        raise ValueError(f"a model of a kind not computed here: {named!r} (computed: {', '.join(sorted(families))})")
    return families[named]


def feed_of(config, shapes, family):
    """How this model's layers do their feed-forward step, from what its files hold."""
    if Stacked.fits(shapes):
        return Mixture(Stacked(shapes), config["num_experts_per_tok"], SoftmaxOfChosen())
    # A model with an expert every position goes through says whether the chosen experts' weights are made to add
    # up to 1 ("norm_topk_prob"); where it says nothing, its family does (``chosen_add_up``). Made to add up, they
    # are the chosen ones' part of the softmax over all, over its sum: the softmax of the chosen.
    said = config.get("norm_topk_prob")
    add_up = family.chosen_add_up if said is None else bool(said)
    for where in (StackedWithShared, PerExpert):
        if where.fits(shapes):
            return Mixture(where(shapes), config["num_experts_per_tok"], SoftmaxOfChosen() if add_up else SoftmaxOfAll())
    return Dense()


def ended(steps):
    """What a reading in steps ends with, once it is gone through to the end."""
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


# In which order a layer that keeps a matrix gives its heads of values to its last product, by the number a model's
# file says after the matrices' sizes ("kept"; a file that says none has the first): as the model itself has its
# heads, a key's heads of values together (head g * R + r at place g * R + r, R heads of values to a head of keys);
# or a key apart (that head at place r * Kh + g, of Kh heads of keys), which is how llama.cpp's files have the
# columns of that product's matrix. A matrix kept in blocks of more columns than a head has cannot have its columns
# put in the model's order; the heads are then given to it in the order its columns lie in.
ORDERS = ("a key's heads of values together", "a key's heads of values a key apart")


def heads_at(order, key_heads, heads):
    """Which of a model's heads of values lies at each place, in the order of that number (``ORDERS``)."""
    if not 0 <= order < len(ORDERS):
        raise ValueError(f"heads of values in an order this program does not know (number {order}): the file was written by a later one")
    places = torch.arange(heads)
    return places if order == 0 else places.reshape(key_heads, heads // key_heads).T.reshape(-1)


class Files:
    """A model's tensors as its own files hold them (a folder with ``config.json`` and safetensors files): what the
    model says of itself (``said``), each tensor's shape by name (``shapes``; a name without the part that says
    which half of a larger model it belongs to), and the tensors themselves when asked for (``read``)."""

    heads_out = 0  # the last matrix of a layer that keeps one has its columns in the model's own order of heads (``ORDERS``)
    turning = None  # its matrices are not kept turned (``gguf.Turning``: a file that keeps them so says how)

    def __init__(self, directory):
        from safetensors import safe_open

        self.open = safe_open
        self.said = json.loads((pathlib.Path(directory) / "config.json").read_text(encoding="utf-8"))
        self.where, self.shapes, self.kinds = {}, {}, {}  # (``kinds``: how the file keeps each tensor's numbers, as the file names it: "BF16", "F32" ...)
        for path in sorted(pathlib.Path(directory).glob("*.safetensors")):
            with safe_open(path, "pt") as opened:
                for key in opened.keys():
                    name = key.removeprefix("model.").removeprefix("language_model.")
                    self.where[name] = (path, key)
                    self.shapes[name], self.kinds[name] = tuple(opened.get_slice(key).get_shape()), opened.get_slice(key).get_dtype()

    def read(self, name):
        with self.open(self.where[name][0], "pt") as opened:
            held = opened.get_tensor(self.where[name][1])
            return held.to(F) if held.is_floating_point() else held.long()  # whole numbers as they are: some are too large to be exact otherwise

    def rows(self, name, which):
        """Some rows of a tensor (the rows' numbers): only those are read."""
        with self.open(self.where[name][0], "pt") as opened:
            held = opened.get_slice(self.where[name][1])
            return torch.cat([held[int(row):int(row) + 1] for row in which]).to(F)

    def blocks(self, name):
        """A tensor as runs of small whole numbers with a scale each, where the files keep it so: these never do."""
        return None

    def turned(self, name):
        """A tensor as its file keeps it turned (``gguf.AsItsOriginal.turned``): these never do."""
        return None


class Model:
    def __init__(self, source, room=None):
        """``source``: where the model's tensors come from (``Files``, or anything that gives the same: what the
        model says of itself, the tensors' shapes, each tensor when asked, a tensor's runs of small whole
        numbers where it is kept so, and in which order of heads it gives the columns of the last matrix of a layer
        that keeps one: ``heads_out``, a number of ``ORDERS``; and some rows of a tensor, ``rows``, for a table that
        is only ever read a few rows at a time); a folder is taken as the model's own files. ``room``: with a number of
        bytes, the weights are read as they are asked for and no more than that many bytes of them are kept at
        once (for a model that is not to be held whole)."""
        filed = source if hasattr(source, "read") else Files(source)
        said = filed.said
        self.config = said.get("text_config", said)  # a model that also takes pictures says what reads text apart
        self.family = family_of(said)
        self.source = self.family.read(filed)  # the tensors as this family's are computed here
        self.heads_out, self.shapes = self.source.heads_out, dict(self.source.shapes)
        self.mix, self.feed = self.family.mixers(self.config), self.family.feed(self.config, self.shapes)
        self.streams, self.tables = self.family.streams(self.config, self.source), tables_of(self.config, self.shapes)
        by_rows = {piece for table in self.tables if table for piece in table.pieces}  # read a few rows at a time, never whole: such a table can be larger than memory
        whole = {name: shape for name, shape in self.shapes.items() if name not in by_rows}
        self.raw = {name: self.source.read(name) for name in whole} if room is None else Kept(whole, self.source.read, room)
        # The scores are taken against the token table itself, or (the larger models) against a table of their own:
        # which, the model says in the part that reads text or, saying nothing there, at the top (Qwen3.5-9B).
        tied = self.config.get("tie_word_embeddings", said.get("tie_word_embeddings", True))
        self.head_name = "lm_head.weight" if "lm_head.weight" in self.shapes and not tied else "embed_tokens.weight"
        c = self.config
        self.layers, self.width, self.heads, self.kv_heads = c["num_hidden_layers"], c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
        self.head = head_of(c)
        self.gains_over_one = self.family.gains_over_one  # gains kept as what they are over 1: the gain is that and 1
        # Constants some models multiply by; None where the model has none (then nothing is multiplied): a token's
        # row as it enters the stream, attention's scores (in place of dividing by the root of a head's width),
        # what a step adds to the stream, and the final scores (which such a model divides).
        self.embed_by, self.attend_by, self.back_by = c.get("embedding_multiplier"), c.get("attention_multiplier"), c.get("residual_multiplier")
        self.scores_over = c.get("logits_scaling")
        self.cap = self.family.cap(c)  # the limit the scores are bent towards (None: they are not)
        self.read_or_refuse()
        self.samples, self.grids, self._made = {}, {}, (None, None)
        # How many of a site's samples are kept at most (None: all that are drawn), and of what was drawn there so
        # far, the share that is kept. A model of many experts read on long texts draws a site's samples thousands
        # of times over; all of them kept come to more than the model (``site``).
        self.samples_most, self.samples_share = None, {}
        self.recording = self.checking = False
        # While recording: whether the last reading of the stream (before the scores) is sampled at every position
        # of a text, as every other site is, or only where scores are asked (a text's last position, unless said).
        # Those samples are kept apart, and drawn by a generator of their own, until the texts are read
        # (``sampled_apart``, ``apart_joined``).
        self.ends_everywhere, self.apart, self.drawing_apart = False, {}, torch.Generator().manual_seed(0)
        self.drawing = None  # what a site's sample is drawn by: the library's own generator, unless texts are read a layer at a time (``forward_each``)
        self.checked = 0
        self.clipped = {}

    def read_or_refuse(self):
        """A model whose files hold a tensor that nothing here reads, or whose configuration turns on something
        nothing here does, is another model than the one this would compute: it is refused, by name. (What a
        whole-number model is measured against is this reading of the original; a part of the original passed
        over in silence would be passed over in the measure too.)"""
        read = {"embed_tokens.weight", "lm_head.weight"} | self.streams.names(self.layers)
        for layer in range(self.layers):
            read |= self.mix[layer].names(layer) | self.feed.names(layer) | (self.tables[layer].names() if self.tables[layer] else set())
        # Two parts of a model are left out knowingly, and said (``left_out``: the part -> how many tensors): what
        # reads pictures, which a text never goes through; and the extra layers some models carry for guessing
        # more than one token at a time, which the library itself does not load.
        self.left_out = {part: sum(key.startswith(part) for key in self.shapes) for part in self.family.left_out}
        unread = sorted(key for key in set(self.shapes) - read if not key.startswith(tuple(self.left_out)))
        if unread:
            raise ValueError(f"the model's files hold {len(unread)} tensor(s) that are not read here, the first {unread[0]!r}: a part of the model this does not compute")
        carried = {name for table in self.tables if table for name in table.names() if ".ple_embedding." in name and name not in table.pieces}  # whole numbers that follow from the configuration
        missing = sorted(key for key in read - set(self.shapes) - carried if not key.endswith(".bias") and key != "lm_head.weight")
        if missing:
            raise ValueError(f"the model's files lack {len(missing)} tensor(s) this reads, the first {missing[0]!r}")
        c = self.config
        for switch, plain in (("mlp_only_layers", []), ("decoder_sparse_step", 1), ("use_sliding_window", False), ("attention_bias", None)):
            if switch == "attention_bias":
                continue  # read from the files themselves: a bias is there or it is not
            if c.get(switch, plain) not in (plain, None):
                raise ValueError(f"the model's configuration says {switch} = {c[switch]!r}: not computed here")

    def recorded(self):
        """What reading texts while recording has left in the model: all that a whole-number model's grids are
        chosen by. Kept (``torch.save``), a later run takes it with ``take_recorded`` in place of reading the texts
        again, which is most of the time a large model's file takes to write."""
        return {"samples": self.samples, "share": self.samples_share, "grids": self.grids, "clipped": self.clipped}

    def take_recorded(self, kept):
        """What ``recorded`` gave, of this model and the same texts read the same way, as if read here."""
        self.samples, self.samples_share, self.grids, self.clipped = kept["samples"], kept["share"], kept["grids"], kept["clipped"]

    @contextlib.contextmanager
    def sampled_apart(self):
        """What is read within is sampled beside what the reading of a text leaves anyway (into ``apart``), by a
        generator of its own and never thinned: so that every sample drawn outside it, at every site and of
        every text after, is the one drawn where nothing is read within."""
        outside = self.samples, self.samples_share, self.samples_most, self.drawing
        self.samples, self.samples_share, self.samples_most, self.drawing = self.apart, {}, None, self.drawing_apart
        try:
            yield
        finally:
            self.samples, self.samples_share, self.samples_most, self.drawing = outside

    def apart_joined(self):
        """The samples kept apart go to their sites, once nothing more is drawn: a site's grid is then chosen on both."""
        for site, more in self.apart.items():
            self.samples[site] = self.samples.get(site, []) + more
        self.apart = {}

    def gain(self, name):
        """A normalisation's gain by its tensor's name."""
        return self.raw[name] + 1 if self.gains_over_one else self.raw[name]

    # --- grids -------------------------------------------------------------------------------

    def site(self, kind, number, x, bits):
        """Put values on this site's grid. Returns them with the grid's number of fractional bits."""
        if self.recording:
            flat = x.reshape(-1)
            keep = self.samples.setdefault((kind, number), [])
            share = self.samples_share.get((kind, number), 1.0)  # (1 unless this site's samples have been thinned: then what comes after is thinned alike)
            keep.append(flat[torch.randint(len(flat), (max(1, round(min(len(flat), 20000) * share)),), generator=self.drawing)])
            keep.append(flat.abs().max().reshape(1) * torch.sign(flat[flat.abs().argmax()]).reshape(1))
            if self.samples_most is not None and sum(len(part) for part in keep) > 2 * self.samples_most:
                # Past twice as many as are kept: so many of them, drawn evenly, and the largest of all (a grid's
                # reach is chosen by it). Every sample drawn at the site has then had the same chance of staying.
                drawn = torch.cat(keep)
                self.samples_share[kind, number] = share * self.samples_most / len(drawn)
                keep[:] = [drawn[torch.randperm(len(drawn), generator=self.drawing)[:self.samples_most]], drawn[drawn.abs().argmax()].reshape(1)]
        if bits is None:
            return x, None
        f = self.grid(kind, number, bits)
        top = 2 ** (bits - 1) - 1
        whole = torch.floor(x * 2.0**f + 0.5)
        over = whole.abs() > top
        seen = self.clipped.setdefault(kind, [0, 0])
        seen[0] += int(over.sum())
        seen[1] += whole.numel()
        return whole.clamp(-top, top) / 2.0**f, f

    def grid(self, kind, number, bits):
        """The power-of-two grid of ``bits`` bits that loses least on the calibration text."""
        if (kind, number, bits) not in self.grids:
            sample = torch.cat(self.samples[kind, number])
            top = 2 ** (bits - 1) - 1
            first = math.floor(math.log2(top / float(sample.abs().max())))
            best = None
            for f in range(first, first + 10):
                error = float(((torch.floor(sample * 2.0**f + 0.5).clamp(-top, top) / 2.0**f - sample) ** 2).mean())
                if best is None or error < best[0]:
                    best = (error, f)
            self.grids[kind, number, bits] = best[1]
        return self.grids[kind, number, bits]

    def weights(self, how):
        """The weights as this way of computing has them: (values, fractional bits per row or None)."""
        if self._made[0] == (how.weights, how.fold, how.groups):
            return self._made[1]
        if how.weights is None and not how.fold and isinstance(self.raw, Kept):  # as they are: nothing to make of them beforehand
            return _AsTheyAre(self.raw, self.source)
        self._made = (None, None)
        made = {}
        for key, value in self.raw.items():
            if value.ndim != 2:
                made[key] = (value, None)
                continue
            if how.fold and any(part in key for part in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")):
                gain = self.raw[".".join(key.split(".")[:2]) + (".input_layernorm.weight" if "attn" in key else ".post_attention_layernorm.weight")]
                value = value * gain
            if how.weights is None:
                made[key] = (value, None)
                continue
            top = 2 ** (how.weights - 1) - 1
            if how.groups and value.shape[1] % 64 == 0:
                # Levels of a few bits in groups of 64, each group with a whole-number scale of 8 bits on the
                # row's power-of-two grid: what today's 4-bit files do, with the scale made a whole number.
                grouped = value.reshape(value.shape[0], -1, 64)
                step = grouped.abs().amax(2) / top
                f = torch.floor(torch.log2(255 / step.amax(1).clamp_min(1e-30)))
                scale = torch.floor(step * 2.0 ** f[:, None] + 0.5).clamp(1, 255)
                level = torch.floor(grouped * 2.0 ** f[:, None, None] / scale[:, :, None] + 0.5).clamp(-top, top)
                made[key] = ((level * scale[:, :, None]).reshape(value.shape) / 2.0 ** f[:, None], f)
                continue
            first = torch.floor(torch.log2(top / value.abs().amax(1).clamp_min(1e-30)))
            best_error, best_value, best_f = None, None, None
            for more in range(3 if how.weights < 8 else 1):  # few bits: cutting off a row's largest weights can lose less
                f = (first + more)[:, None]
                tried = torch.floor(value * 2.0**f + 0.5).clamp(-top, top) / 2.0**f
                error = ((tried - value) ** 2).sum(1)
                if best_error is None:
                    best_error, best_value, best_f = error, tried, f[:, 0].clone()
                else:
                    better = error < best_error
                    best_error = torch.where(better, error, best_error)
                    best_value[better] = tried[better]
                    best_f[better] = f[better, 0]
            made[key] = (best_value, best_f)
        self._made = ((how.weights, how.fold, how.groups), made)
        return made

    # --- the steps ---------------------------------------------------------------------------

    def product(self, x, fx, weight, bias=None):
        """x times a weight matrix. With both in whole numbers the sum is exact, and the bias joins it on the sum's own grid."""
        w, fw = weight
        out = x @ w.T
        if fx is not None and fw is not None:
            if self.checking:
                exact = torch.round(x * 2.0**fx).long() @ torch.round(w * 2.0 ** fw[:, None]).long().T
                assert torch.equal(out * 2.0 ** (fw + fx), exact.to(F)), "a product was not exact"
                self.checked += 1
            if bias is not None:
                bias = torch.floor(bias * 2.0 ** (fw + fx) + 0.5) / 2.0 ** (fw + fx)
        return out if bias is None else out + bias

    def norm(self, h, fh, gain, how, kind, number, stream, small=None):
        """``small``: the small number under the root, where it is not the model's own."""
        if how.norm == "real":
            y = h * torch.rsqrt((h * h).mean(-1, keepdim=True) + (self.config["rms_norm_eps"] if small is None else small))
        else:
            bits = how.resid
            if fh is None:  # the stream is not on a grid: put it on its 24-bit one for this step
                bits = 24
                h, fh = self.site("resid", stream, h, bits)
            n = torch.round(h * 2.0**fh).long()
            narrow = max(0, bits - 16)  # the sum of squares is taken of the top 16 bits: the large values decide it anyway
            total = ((n >> narrow) ** 2).sum(-1, keepdim=True)
            square = total * 2**16 // self.width  # the mean square, with 16 more bits
            root = torch.floor(torch.sqrt(square.to(F))).long()
            root = torch.where(root * root > square, root - 1, root)
            root = torch.where((root + 1) * (root + 1) <= square, root + 1, root).clamp_min(1)  # 2^8 times the root of the mean square
            y = ((n * (2**36 // root)) >> (14 + narrow)).to(F) / 2.0**14  # n / root to 14 fractional bits, by one division per token
        y, _ = self.site(kind + ", before the gain", number, y, None)
        if how.fold:
            kind += ", before the gain"
        else:
            if how.norm == "whole":
                gain = torch.floor(gain * 2.0**12 + 0.5) / 2.0**12
            y = y * gain
        return self.site(kind, number, y, how.norm_in)

    def turn(self, x, positions, how):
        """The position encoding: every pair of columns turned by an angle that grows with the position."""
        half = self.head // 2
        angles = positions[:, None].to(F) * (self.config["rope_theta"] ** (-torch.arange(half, dtype=F) / half))[None]
        cos, sin = torch.cos(angles), torch.sin(angles)
        if how.rope == "table":
            cos, sin = torch.floor(cos * 2.0**14 + 0.5) / 2.0**14, torch.floor(sin * 2.0**14 + 0.5) / 2.0**14
        cos, sin = torch.cat([cos, cos], -1), torch.cat([sin, sin], -1)
        return x * cos + torch.cat([-x[..., half:], x[..., :half]], -1) * sin

    def attend(self, q, k, v, how):
        count = q.shape[1]
        scores = q @ k.transpose(1, 2)
        scores = scores / math.sqrt(self.head) if self.attend_by is None else scores * self.attend_by  # with 64 columns to a head the root is a shift; with 128 it is not
        hidden = torch.triu(torch.ones(count, count, dtype=torch.bool), 1)
        if how.softmax == "real":
            weights = torch.softmax(scores.masked_fill(hidden, -math.inf), -1)
        else:
            below = scores.masked_fill(hidden, -math.inf)
            index = torch.floor((below.amax(-1, keepdim=True) - below) * 128 + 0.5).clamp(max=20 * 128)  # how far under the best, in 128ths
            e = torch.floor(torch.exp(-index / 128) * 2.0**16 + 0.5).masked_fill(hidden, 0).long()  # what a table of 2561 entries holds
            weights = (e * 2**16 // e.sum(-1, keepdim=True)).to(F) / 2.0**16
        return weights @ v

    def forward(self, tokens, how, at=None):
        """Scores at the positions ``at`` (default: the last) after reading ``tokens``."""
        return ended(self.a_layer_at_a_time(tokens, how, at))

    def forward_each(self, texts, how, at=None):
        """The scores after each of several texts, the model gone through once: every text through a layer before
        any goes on to the next, so that a layer's weights are read once for all of them. (A model whose weights
        are read as they are asked for, and are slow to read, is otherwise read once for every text.) Each text's
        reading is what ``forward`` gives it.

        What is recorded at a site is a sample drawn at random, and here each text draws by a generator of its own
        (seeded from the library's, once), so that the samples do not depend on the order the texts are taken in.
        They are therefore not the samples ``forward`` text after text would draw: a whole-number model whose grids
        are chosen this way is another file than one chosen that way, to the last bit of a grid here and there."""
        return list(self.each_read(texts, how, [at] * len(texts)))

    def each_read(self, texts, how, ats, piece=None):
        """``forward_each``, every text with positions of its own (``ats``), and each text's scores given as they
        are made: the scores at every position of several texts are not all held at once. ``piece``: nor those of one
        text; they are given for so many of its positions at a time, as (the text's number, the scores). Not while
        recording: what is sampled at every position of the last reading is not sampled there."""
        if self.recording and piece is not None:
            raise ValueError("scores a piece at a time are not given while recording: samples would be left out")
        first = int(torch.randint(2**31 - 1, (1,))) if self.recording else 0
        drawing = [torch.Generator().manual_seed(first + number) for number in range(len(texts))]
        running = [self.a_layer_at_a_time(tokens, how, at, piece) for tokens, at in zip(texts, ats, strict=True)]

        def gone_on(number):
            self.drawing = drawing[number]
            try:
                return next(running[number], None)
            finally:
                self.drawing = None

        for _ in range(self.layers + 1):  # where each begins, then a layer at a time
            for number in range(len(texts)):
                gone_on(number)
        if piece is not None:
            for number in range(len(texts)):
                while (scores := gone_on(number)) is not None:
                    yield number, scores
                    del scores  # (not held while the next are made)
            return
        for number, each in enumerate(running):
            self.drawing = drawing[number]
            try:
                scores = ended(each)
            finally:
                self.drawing = None
            yield scores

    def step(self, layer, which, h, fh, how, made):
        """One of a layer's two steps ("attn", "mlp") on the stream as it comes to it: the stream after it. ``made``
        gives what the step makes of what it reads of the stream."""
        x, fx, kept = self.streams.before(self, layer, which, h, fh, how)
        added = made(x, fx)
        return self.streams.after(self, layer, which, kept, added if self.back_by is None else added * self.back_by, how)

    def a_layer_at_a_time(self, tokens, how, at=None, piece=None):
        """``forward`` in steps: it stops once the tokens' rows are read and after every layer, and ends with the scores
        (``piece``: it stops with those of so many positions at a time instead, and ends with nothing)."""
        w = self.weights(how)
        positions = torch.arange(len(tokens))
        entering = w.rows("embed_tokens.weight", tokens) if isinstance(w, _AsTheyAre) else w["embed_tokens.weight"][0][tokens]
        h, fh = self.streams.begun(self, entering if self.embed_by is None else entering * self.embed_by, how)
        yield
        for layer in range(self.layers):
            if self.tables[layer]:  # (the stream is on the same grid before and after: that grid is chosen on both)
                h, fh = self.site("resid", 2 * layer, h + self.tables[layer].forward(self, layer, h, tokens, how, self.streams), None)
            h, fh = self.step(layer, "attn", h, fh, how, lambda x, fx: self.mix[layer].forward(self, layer, x, fx, how, w, positions))
            h, fh = self.step(layer, "mlp", h, fh, how, lambda x, fx: self.feed.forward(self, layer, x, fx, how, w, h))
            yield
        at = [len(tokens) - 1] if at is None else at
        if piece is not None:
            for first in range(0, len(at), piece):
                yield self._scores(*self.streams.ended(self, h[at[first:first + piece]], fh, how), w)
            return None
        x, fx = self.streams.ended(self, h[at], fh, how)
        if self.recording and self.ends_everywhere:
            with self.sampled_apart():
                self.streams.ended(self, h, fh, how)
        return self._scores(x, fx, w)

    def _scores(self, x, fx, w):
        """The scores made of the last reading of the stream."""
        scores = self.product(x, fx, w[self.head_name])
        scores = scores if self.scores_over is None else scores / self.scores_over
        return scores if self.cap is None else torch.tanh(scores / self.cap) * self.cap


# --- measuring ---------------------------------------------------------------------------------


def distance(mine, theirs):
    """The tolerance test's measures: per position the largest difference in any token's score, and
    half the summed difference of the two distributions; and where the best token differs."""
    gap = (mine - theirs).abs().amax(-1)
    apart = 0.5 * (torch.softmax(mine, -1) - torch.softmax(theirs, -1)).abs().sum(-1)
    differ = mine.argmax(-1) != theirs.argmax(-1)
    top = theirs.topk(2, -1).values
    margin = float((top[:, 0] - top[:, 1])[differ].max()) if differ.any() else 0.0
    return gap, apart, int(differ.sum()), margin


def questions_from(directory, count):
    rows = []
    for path in sorted(pathlib.Path(directory).glob("*.csv")):
        with open(path, encoding="utf-8", newline="") as opened:
            rows += [(path.stem, *row) for row in csv.reader(opened) if len(row) == 6 and row[5] in LETTERS]
    random.Random(0).shuffle(rows)
    return rows[:count]


def worded(row):
    _, question, a, b, c, d, _ = row
    return f"{question}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer with the letter of the correct choice only."


def budget(model, how):
    """Where a sum could pass 2^24, if these whole numbers were carried in 32-bit floating point."""
    w, rows = model.weights(how), {}

    def note(what, bound):
        rows[what] = max(rows.get(what, 0), bound)

    for key, (value, f) in w.items():
        if f is None or value.ndim != 2 or "embed" in key:
            continue
        kind = key.split(".")[-2]
        bits = {"q_proj": how.norm_in, "k_proj": how.norm_in, "v_proj": how.norm_in, "gate_proj": how.norm_in, "up_proj": how.norm_in,
                "o_proj": how.o_in, "down_proj": how.down_in}[kind]
        if bits is not None:
            note(f"product {kind} ({value.shape[1]} terms)", float((value * 2.0 ** f[:, None]).abs().sum(1).max()) * (2 ** (bits - 1) - 1))
    if how.resid:
        note(f"normalisation: sum of {model.width} squares of the stream's top 16 bits", model.width * (2**15) ** 2)
        note("normalisation: one value of the stream times the reciprocal root", 2 ** (how.resid - 1) * 2**20)
        note("adding a layer's output to the stream", 2**how.resid)
    if how.qk:
        note(f"attention score ({model.head} terms)", model.head * (2 ** (how.qk - 1)) ** 2)
        note("position turn (one value times a 14-bit cosine, two terms)", 2 * 2 ** (how.qk - 1) * 2**14)
    if how.v:
        note("mixing values by 16-bit attention weights", 2**16 * 2 ** (how.v - 1))
    if how.mlp:
        note("activation times the other product", 2**15 * 2 ** (how.mlp - 1))
    print(f"\n  sums of '{how.name}' against 2^24 (worst case from the actual weights and each grid's limit):")
    for what, bound in sorted(rows.items(), key=lambda item: -item[1]):
        parts = math.ceil(bound / 2**24)
        print(f"    2^{math.log2(bound):4.1f}  {'fits' if parts == 1 else f'needs {parts:,} parts or narrower values'}  {what}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=pathlib.Path, required=True, help="the model's folder, as the hub lays it out")
    parser.add_argument("--data", type=pathlib.Path, help="multiple-choice questions, one csv per subject")
    parser.add_argument("--questions", type=int, default=200)
    parser.add_argument("--only", nargs="*", help="names of the ways to run")
    parser.add_argument("--check", action="store_true", help="replay the products in 64-bit integers; compare with the library")
    parser.add_argument("--write", type=int, default=48, help="tokens of free writing")
    args = parser.parse_args()
    torch.manual_seed(0)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)
    model = Model(args.weights)

    def encode(text):
        worded_as = tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
        return list(tokenizer.encode(worded_as, add_special_tokens=False))

    plain = How("as the library computes it")
    if args.check:
        from transformers import AutoModelForCausalLM

        library = AutoModelForCausalLM.from_pretrained(args.weights, local_files_only=True, dtype=F)
        for text in ("Explain recursion briefly.", QUESTIONS[9]):
            tokens = encode(text)
            with torch.no_grad():
                theirs = library(torch.tensor([tokens])).logits[0]
            mine = model.forward(tokens, plain, at=list(range(len(tokens))))
            print(f"against the library, {len(tokens)} tokens: largest difference in any score {float((mine - theirs).abs().max()):.2e}")
        del library

    model.recording = True
    for text in CALIBRATION:
        model.forward(encode(text), plain)
    model.recording = False

    tables = dict(norm="whole", softmax="table", silu="table", rope="table")
    wide = dict(resid=24, norm_in=16, qk=16, v=16, o_in=16, mlp=16, down_in=16, **tables)
    ways = [
        plain,
        How("only the tables and whole-number root (exp, root, activation, sine)", mlp=16, **tables),
        How("only weights, 8 bits", weights=8),
        How("only weights, 6 bits", weights=6),
        How("only weights, 4 bits", weights=4),
        How("only weights, 4 bits in groups with whole-number scales", weights=4, groups=True),
        How("only weights, 5 bits in groups with whole-number scales", weights=5, groups=True),
        How("only weights, 8 bits in groups with whole-number scales", weights=8, groups=True),
        How("8-bit weights + stream 24 bits", weights=8, resid=24),
        How("8-bit weights + stream 16 bits", weights=8, resid=16),
    ]
    for kind, label in (("norm_in", "after-normalisation"), ("qk", "queries and keys"), ("v", "values"), ("o_in", "into the attention's output product"),
                        ("mlp", "feed-forward's two products"), ("down_in", "into the down product")):
        for bits in (8, 12, 16):
            ways.append(How(f"8-bit weights + {label} {bits} bits", weights=8, **{kind: bits}))
    ways += [
        How("8-bit weights + after-normalisation 8 bits, gain folded", weights=8, norm_in=8, fold=True),
        How("8-bit weights + after-normalisation 12 bits, gain folded", weights=8, norm_in=12, fold=True),
        How("ALL WHOLE: 8-bit weights, 16-bit values, 24-bit stream", weights=8, **wide),
        How("ALL WHOLE: 8-bit weights, 12-bit values, 24-bit stream", weights=8, **{**wide, **dict(norm_in=12, qk=12, v=12, o_in=12, down_in=12)}),
        How("ALL WHOLE: 8-bit weights, 8-bit values (16 in the feed-forward), 24-bit stream", weights=8, **{**wide, **dict(norm_in=8, qk=8, v=8, o_in=8, down_in=8)}),
        How("ALL WHOLE: 8-bit grouped weights, 16-bit values, 24-bit stream", weights=8, groups=True, **wide),
        How("ALL WHOLE: 4-bit grouped weights, 16-bit values, 24-bit stream", weights=4, groups=True, **wide),
    ]
    if args.only:
        ways = [way for way in ways if way is plain or any(word in way.name for word in args.only)]

    # The unchanged model writes a few tokens after each prompt; every way then reads that text.
    began = time.perf_counter()
    texts, reference = [], []
    for question in QUESTIONS:
        tokens = encode(question)
        for _ in range(STEPS - 1):
            tokens.append(int(model.forward(tokens, plain).argmax()))
        texts.append(tokens)
        reference.append(model.forward(tokens, plain, at=list(range(len(tokens) - STEPS, len(tokens)))))
    print(f"the unchanged model wrote {STEPS} tokens after each of {len(QUESTIONS)} prompts in {time.perf_counter() - began:.0f} s")
    print("for scale, the tolerance test's rows on these prompts: the library in bfloat16 0.263 / 1.017 and 0.0025 / 0.039, 2 differ; MLX 4-bit 5.196 / 10.378 and 0.054 / 0.592, 12 differ")
    rows = questions_from(args.data, args.questions) if args.data else []
    kept = {}
    letters = {}

    for way in ways:
        model.clipped = {}
        began = time.perf_counter()
        if way is not plain:
            gaps, aparts, differ, widest = [], [], 0, 0.0
            for tokens, theirs in zip(texts, reference):
                gap, apart, d, margin = distance(model.forward(tokens, way, at=list(range(len(tokens) - STEPS, len(tokens)))), theirs)
                gaps.append(gap)
                aparts.append(apart)
                differ, widest = differ + d, max(widest, margin)
            gaps, aparts = torch.cat(gaps), torch.cat(aparts)
            if way.name in BESIDE:
                kept[way.name] = [model.forward(tokens, way, at=list(range(len(tokens) - STEPS, len(tokens)))) for tokens in texts]
            cut = ", ".join(f"{kind} {over / total:.2%}" for kind, (over, total) in sorted(model.clipped.items()) if over / total >= 0.0001)
            print(f"\n{way.name}\n  score gap {float(gaps.median()):.3f} / {float(gaps.max()):.3f}; distributions apart {float(aparts.median()):.4f} / {float(aparts.max()):.4f}; "
                  f"best token differs at {differ} of {len(gaps)} (widest lead given up {widest:.2f}); {time.perf_counter() - began:.0f} s"
                  + (f"\n  values beyond their grid's limit: {cut}" if cut else ""))
        if way is plain or way.name.startswith("ALL") or way.name.startswith("only weights"):
            if rows:
                began = time.perf_counter()
                given = [tokenizer.decode([int(model.forward(encode(worded(row)), way).argmax())]).strip()[:1].upper() for row in rows]
                letters[way.name] = given
                right = sum(g == row[6] for g, row in zip(given, rows))
                same = sum(a == b for a, b in zip(given, letters[plain.name]))
                print(f"  questions: {right}/{len(rows)} right ({right / len(rows):.1%}); the same letter as the unchanged model on {same}/{len(rows)}; {time.perf_counter() - began:.0f} s")
            if args.write:
                if way is plain:
                    written = []
                    for text in WRITE:
                        tokens, margins = encode(text), []
                        start = len(tokens)
                        for _ in range(args.write):
                            scores = model.forward(tokens, plain)[0]
                            top = scores.topk(2).values
                            margins.append(float(top[0] - top[1]))
                            tokens.append(int(scores.argmax()))
                        written.append((start, tokens, margins))
                else:
                    said = []
                    for start, theirs, margins in written:
                        tokens = theirs[:start]
                        while len(tokens) < len(theirs) and (len(tokens) == start or tokens[-1] == theirs[len(tokens) - 1]):
                            tokens.append(int(model.forward(tokens, way).argmax()))
                        same = len(tokens) - start - (tokens[-1] != theirs[len(tokens) - 1])
                        said.append(f"all {args.write}" if same == args.write else f"{same} (the unchanged model's lead there was {margins[same]:.2f})")
                    print(f"  free writing, tokens the same before it first parts: {'; '.join(said)}")
        if way.name.startswith("ALL"):
            budget(model, way)
            if args.check:
                short = encode("What is a mutex?")
                model.checking, model.checked = True, 0
                whole = model.forward(short, way, at=list(range(len(short))))
                model.checking = False
                prefixes = all(torch.equal(model.forward(short[:n], way)[0], whole[n - 1]) for n in range(len(short) - 4, len(short)))
                print(f"  {model.checked} products replayed in 64-bit integers: all equal. Read a token at a time (as prefixes) instead of at once: {'the same bits' if prefixes else 'DIFFERENT'}")
    if len(kept) == 2:  # whole numbers against the same weights with real values, directly
        measured = [distance(mine, theirs) for mine, theirs in zip(kept[BESIDE[1]], kept[BESIDE[0]])]
        gaps, aparts = torch.cat([m[0] for m in measured]), torch.cat([m[1] for m in measured])
        print(f"\n'{BESIDE[1]}' against '{BESIDE[0]}' (not against the unchanged model):\n  score gap {float(gaps.median()):.3f} / {float(gaps.max()):.3f}; "
              f"distributions apart {float(aparts.median()):.4f} / {float(aparts.max()):.4f}; best token differs at {sum(m[2] for m in measured)} of {len(gaps)}")


if __name__ == "__main__":
    with torch.no_grad():
        main()
