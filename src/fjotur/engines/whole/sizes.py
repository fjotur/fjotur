"""What size every array of a model's file has, by what the file says of the model: looked at once, as a core opens it.

A core makes room for what a step gives by the model's own sizes (its width, its heads, its experts), and takes each
matrix by the matrix's. Nothing in a pass tells it where the two differ: a file whose arrays do not go together is not a
model's, and is refused here, before anything of it is laid out or computed. Which array has which size is said once, in
``sizes``: both cores go by it. An array it says nothing of is let be, as a later file may have more than is read here; that
every array of the kinds of model known has its size, or is one no size is needed of, the tests hold (``beyond``)."""

from __future__ import annotations

import re

from . import shifts as said

TABLE = 2 * 32767 + 1  # an entry for every number of 16 bits either way: a curve, the sigmoid's table, the root's
FADES, CHANCES = 53249, 2561  # the entries of the table a head's fading is read by, and of the chances'

# Arrays no core takes by a size worked out elsewhere: numbers a layer or the model has one of, read one by one in Python
# (too few of them is an error there), what a matrix kept in runs is made of (``runs.shape`` holds those together), and the
# rows of the table read by tokens, which are found and checked where they are read (``table.py``).
BY_THEMSELVES = re.compile(r"[a-z_A-Z]+(_sum|_x|_in)?\.(f|bits|gate|run|mix|kind)|hc\.\w+\.f|table\.\w+\.f|enter\.\w+\.f|mix\.signs|cap|shape|head|layout|kinds|kept|moe|feed|"
                           r"of|streams|table|chosen|inner|rows|back|score\.f|of|values\.turned|\d+\.table\.(by|sizes|starts|even|m|root|rows|five)|"
                           r".+\.(runs|small|run\.scale|run\.less|block\.scale|block\.less)")


def sizes(arrays, shapes) -> dict[str, tuple]:
    """The size of every array that a core takes by the model's sizes, by name; an array the file has not is named all the
    same where another kind of file has it. A number in place of a size: that array's own to say, and the others' to follow."""
    layers, width, _, _ = (int(n) for n in arrays["shape"])
    streams = said.streams_said(arrays)
    every, vocab = width * streams, shapes["embed.w"][0] if "embed.w" in shapes else None
    found: dict[str, tuple] = {}

    def matrix(name, rows, cols):
        found.update({name + ".w": (rows, cols), name + ".f": (rows,), name + ".b": (rows,)})

    def gains(name, count, of=width):
        """Gains of every layer or place, with a scale each or one for all of its own; and what stands under their root."""
        found[name] = (count, of)
        if shapes.get(name + ".f") != (count,):
            found[name + ".f"] = (count, of)

    def of_a_step(name, inner_of, own_curve):
        """A gate, an up and a down, with as many inner numbers as ``inner_of``'s gate has rows."""
        inner = shapes[inner_of + ".gate.w"][0] if inner_of + ".gate.w" in shapes else 0
        matrix(name + ".gate", inner, width), matrix(name + ".up", inner, width), matrix(name + ".down", width, inner)
        if own_curve:
            found[name + ".curve"] = (TABLE,)

    if vocab is not None:
        matrix("embed", vocab, width), matrix("head", vocab, width)
    for name, count in (("G_attn", layers), ("G_mlp", layers), ("G_back_attn", layers), ("G_back_mlp", layers), ("G_route", layers),
                        ("G_experts", layers), ("G_beside_dense", layers), ("G_beside_experts", layers), ("G_last", 1)):
        gains(name, count)
    for which in ("attn", "mlp", "back_attn", "back_mlp", "route", "experts", "beside_dense", "beside_experts"):
        found["floor_" + which] = (layers, 2)
    found.update({"floor_last": (1, 2), "sigmoid": (TABLE,), "soft": (TABLE,), "keep": (FADES,), "exp": (CHANCES,)})
    mixture, beside = said.mixture_said(arrays), "feed" in arrays.keys() and int(arrays["feed"][0]) == said.BESIDE
    kinds = [int(kind) for kind in arrays["kinds"]] if "kinds" in arrays.keys() else [said.ATTENTION] * layers
    if len(kinds) != layers:
        raise ValueError(f"the file says what mixes the positions of {len(kinds)} layers and has {layers}: it is not a model's")
    chosen = said.chosen_said(arrays)
    positions = shapes["cos"][0] if "cos" in shapes else 0
    for n, at in enumerate(said.layouts(arrays)):
        if min(at.heads, at.head, at.kv_heads) < 1 or at.heads % at.kv_heads or not 0 <= at.turned <= at.head or at.turned % 2 or at.window < 0:
            raise ValueError(f"layer {n}: {at.heads} heads {at.head} wide over {at.kv_heads} of keys, {at.turned} columns turned, looking at {at.window} positions: "
                             "such sizes do not go together, and the file is not a model's")
        for turning in ("cos", "sin") if at.turned else ():  # (a layer that turns nothing reads no table)
            if found.setdefault(turning + at.table, (positions, at.turned // 2)) != (positions, at.turned // 2):
                raise ValueError(f"layer {n}: {at.turned} columns are turned by a table ('cos{at.table}') other layers turn another number by: the file is not a model's")
        if kinds[n] == said.MATRIX:
            (key_heads, value_heads, key_wide, wide), _ = said.kept_sizes(arrays)
            if min(key_heads, value_heads, key_wide, wide) < 1 or value_heads % key_heads:
                raise ValueError(f"layers that keep a matrix: {value_heads} heads of values to {key_heads} of keys, {wide} and {key_wide} wide: the file is not a model's")
            keys, values = key_heads * key_wide, value_heads * wide
            for name, rows in (("q", keys), ("k", keys), ("v", values), ("z", values), ("write", value_heads), ("fade", value_heads)):
                matrix(f"{n}.{name}", rows, width)
            matrix(f"{n}.o", width, values)
            first = next(layer for layer, kind in enumerate(kinds) if kind == said.MATRIX)
            taps = shapes[f"{first}.taps.w"][1] if len(shapes.get(f"{first}.taps.w", ())) == 2 else 0
            found.update({f"{n}.taps.w": (2 * keys + values, taps), f"{n}.taps.f": (2 * keys + values,), f"{n}.fade.A": (value_heads,),
                          f"{n}.read.gain": (wide,), f"{n}.read.gain.f": (1,), f"{n}.read.floor": (2,)})
        else:
            for name, rows in (("q", at.across), ("let", at.across), ("k", at.kept), ("v", at.kept)):
                matrix(f"{n}.{name}", rows, width)
            matrix(f"{n}.o", width, at.across)
            for name in "qkv":
                found.update({f"{n}.{name}.gain": (at.head,), f"{n}.{name}.gain.f": (1,), f"{n}.{name}.floor": (2,)})
            if chosen is not None:
                _, _, queries, small, _ = chosen
                matrix(f"{n}.choose.q", queries * small, width), matrix(f"{n}.choose.k", small, width)
                for name in "qk":
                    found.update({f"{n}.choose.{name}.gain": (small,), f"{n}.choose.{name}.gain.f": (1,)})
        found[f"{n}.curve"] = (TABLE,)
        if mixture is None or beside:
            of_a_step(str(n), "0", False)
        if mixture is not None:
            experts, _, _, shared = mixture
            matrix(f"{n}.route", experts, width)
            found[f"{n}.experts.curve"] = (TABLE,)
            for expert in range(experts):
                of_a_step(f"{n}.e{expert}", f"{n}.e{expert}", False)  # (each as wide as itself: a core that takes them all of one size says so)
            if shared:
                matrix(f"{n}.share", 1, width)
                of_a_step(f"{n}.shared", "0.shared", True)
    if streams > 1:
        places = 2 * layers + 1
        low = shapes["hc0.down.w"][0] if "hc0.down.w" in shapes else 0
        gains("hc.G", places, every)
        found["hc.floor"] = (places, 2)
        for place in range(places):
            matrix(f"hc{place}.down", low, every), matrix(f"hc{place}.up", every, low), matrix(f"hc{place}.back", streams, every)
    if "table" in arrays.keys():
        at, _, _, _, taps = (int(n) for n in arrays["table"])
        under = f"{at}.table"
        wide = shapes[under + ".key.w"][1] if len(shapes.get(under + ".key.w", ())) == 2 else 0
        matrix(under + ".key", every, wide), matrix(under + ".value", width, wide)
        for name in ("key", "asked", "again"):
            found.update({f"{under}.{name}.G": (every,), f"{under}.{name}.G.f": (1,)})
        found.update({under + ".floor": (3, 2), under + ".taps.w": (every, taps), under + ".taps.f": (every,)})
    if "enter.kind" in arrays.keys():
        matrix("enter.token", width, width), matrix("enter.stream", width, width)
        found.update({"enter.token.G": (width,), "enter.stream.G": (every,), "enter.floor": (3, 2)})
    return found


def beyond(shapes, found) -> list[str]:
    """The arrays of a file whose size nothing here says, and that are not known to need none."""
    return sorted(name for name in shapes if name not in found and not BY_THEMSELVES.fullmatch(name))


def refuse_unless_sized(arrays, shapes, mix: int = 0) -> None:
    """``shapes``: every array's, a matrix kept in runs under its weights' name too. ``mix``: in blocks of how many columns
    values are mixed before a sum (0: they are not), by signs of which there are to be as many as the widest sum takes."""
    found = sizes(arrays, shapes)
    if "cap" in shapes and (len(shapes["cap"]) != 1 or shapes["cap"][0] < 1):  # (a score past its last number is taken as the last)
        raise ValueError(f"cap: what scores are bent to is {' x '.join(map(str, shapes['cap']))} numbers: the file is not a model's")
    for name, size in found.items():
        if name in shapes and tuple(shapes[name]) != size:
            what = f"the router of a mixture of experts is not of {size[0]} rows by the stream's {size[1]} columns" if name.endswith((".route.w", ".share.w")) else \
                f"by what the file says of its model it is of {' x '.join(map(str, size))}"
            raise ValueError(f"{name}: {what}, and it is of {' x '.join(map(str, shapes[name])) or 'one number'}: the file is not a model's")
        if name in shapes and 0 in size and name[-2:] != ".b":
            raise ValueError(f"{name}: it has nothing in it: the file is not a model's")
    if mix:
        widest = max(shapes[name][1] for name in found if name.endswith(".w") and name in shapes)
        if mix < 0 or mix & (mix - 1) or shapes.get("mix.signs", (0,))[0] < widest or any(shapes[name][1] % mix for name in found if name.endswith(".w") and ".taps." not in name and name in shapes):
            raise ValueError(f"its values are mixed in blocks of {mix} columns by {shapes.get('mix.signs', (0,))[0]} signs, over matrices up to {widest} wide: the file is not a model's")
