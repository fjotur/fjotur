"""The whole-number model of ``integer_spec.py`` on the graphics chip, in whole-number types.

``integer_engine.py`` keeps every number inside 32-bit floating point, cut into pieces wherever it could pass
2^24; that is right on any chip and slow, most of its time going into the pieces. A chip that has 64-bit whole
numbers of its own needs floating point for one thing only: the matrix products, which is what such a chip is
fast at. Here every step is the one ``Reference`` takes, in 64-bit whole numbers, and only the sums of products
go through 32-bit floating point, each kept below 2^24:

- the weights' sums take 8-bit values ("values.run"): a run's sum of 8-bit against 8-bit stays below 2^24 for
  runs up to 1024 columns, so each run is one exact product; times its step and added in whole numbers; where
  the model mixes its values first ("values.mix"), that is one more product, of a block's values against +1 and -1;
- attention's scores are sums of 16-bit against 16-bit over a head: each number as two halves, four products;
- attention's mixing is sums of weights against 16-bit values over the positions: a row's weights add up to
  barely more than 2^16 whatever the number of positions, so against half a value the sum stays below 2^24:
  the values as two halves, the weights as they are.

Only models whose sums take 8-bit values; the fewer runs, the less there is to do after each product.

The steps are written once, against a few operations on arrays of 64-bit whole numbers and 32-bit floating
point (``Mlx``, ``Torch`` below): Apple's graphics chips through MLX, and whatever PyTorch computes on (an
NVIDIA card, a processor).

    uv run --group torch --group mlx python reference/integer_engine_typed.py --model FILE [--check] [--on mlx|cuda|cpu]
"""
import argparse
import gc
import hashlib
import math
import pathlib
import platform
import sys
import time

import numpy as np

TOP, STREAM, LIMIT = 2**15 - 1, 2**23 - 1, 2**24
SCORE, LOGIT, NARROW = 10, 12, 127


class Mlx:
    """The operations the steps are written against, on Apple's graphics chips."""

    name = "mlx, graphics chip"

    def __init__(self):
        import mlx.core as mx

        self.mx = mx

    def whole(self, v):
        return v.astype(self.mx.int64) if isinstance(v, self.mx.array) else self.mx.array(np.asarray(v).astype(np.int64))

    def real(self, v):
        return v.astype(self.mx.float32) if isinstance(v, self.mx.array) else self.mx.array(np.asarray(v).astype(np.float32))

    def truth(self, v):
        return self.mx.array(np.asarray(v).astype(bool))

    def shr(self, n, by):
        return self.mx.right_shift(n, by)

    def shl(self, n, by):
        return self.mx.left_shift(n, by)

    def low_bits(self, n, mask):
        return self.mx.bitwise_and(n, mask)

    def most(self, a, b):
        return self.mx.maximum(a, b)

    def least(self, a, b):
        return self.mx.minimum(a, b)

    def where(self, condition, a, b):
        return self.mx.where(condition, a, b)

    def within(self, n, limit):
        return self.mx.clip(n, -limit, limit)

    def size(self, n):
        return self.mx.abs(n)

    def largest(self, v):
        return self.mx.max(v, axis=-1, keepdims=True)

    def total(self, v, axis, keep=False):
        return v.sum(axis=axis, keepdims=keep)

    def floor(self, v):
        return self.mx.floor(v)

    def root(self, v):
        return self.mx.sqrt(v)

    def times(self, a, b):
        return self.mx.matmul(a, b)

    def join(self, parts, axis):
        return self.mx.concatenate(parts, axis=axis)

    def nothing(self, shape):
        return self.mx.zeros(shape, dtype=self.mx.float32)

    def each(self, v, times):
        return self.mx.repeat(v, times, axis=0)

    def done(self, *values):
        self.mx.eval(*values)

    def numpy(self, v):
        return np.array(v)

    def reader(self, steps):
        """How a reading is carried out here: (tokens, positions wanted) -> their scores."""
        return lambda tokens, at: steps(self.whole(tokens), self.whole(at))


class Torch:
    """The same on whatever PyTorch computes on."""

    def __init__(self, device):
        import torch

        self.t, self.device = torch, torch.device(device)
        self.name = f"torch, {device}"
        if self.device.type == "cuda" and torch.backends.cuda.matmul.allow_tf32:
            raise SystemExit("products on this card are set to round to fewer bits than 32-bit floating point holds (allow_tf32): the sums would not be exact")

    def whole(self, v):
        return v.to(self.t.int64) if isinstance(v, self.t.Tensor) else self.t.from_numpy(np.asarray(v).astype(np.int64)).to(self.device)

    def real(self, v):
        return v.to(self.t.float32) if isinstance(v, self.t.Tensor) else self.t.from_numpy(np.asarray(v).astype(np.float32)).to(self.device)

    def truth(self, v):
        return self.t.from_numpy(np.asarray(v).astype(bool)).to(self.device)

    def shr(self, n, by):
        return n >> by

    def shl(self, n, by):
        return n << by

    def low_bits(self, n, mask):
        return n & mask

    def most(self, a, b):
        return self.t.clamp(a, min=b)

    def least(self, a, b):
        return self.t.clamp(a, max=b)

    def where(self, condition, a, b):
        return self.t.where(condition, a, b)

    def within(self, n, limit):
        return self.t.clamp(n, -limit, limit)

    def size(self, n):
        return n.abs()

    def largest(self, v):
        return v.amax(dim=-1, keepdim=True)

    def total(self, v, axis, keep=False):
        return v.sum(dim=axis, keepdim=keep)

    def floor(self, v):
        return self.t.floor(v)

    def root(self, v):
        return self.t.sqrt(v)

    def times(self, a, b):
        return self.t.matmul(a, b)

    def join(self, parts, axis):
        return self.t.cat(parts, dim=axis)

    def nothing(self, shape):
        return self.t.zeros(shape, dtype=self.t.float32, device=self.device)

    def each(self, v, times):
        return self.t.repeat_interleave(v, times, dim=0)

    def done(self, *values):
        if self.device.type == "cuda":
            self.t.cuda.synchronize()

    def numpy(self, v):
        return v.cpu().numpy()

    def reader(self, steps):
        """How a reading is carried out here: (tokens, positions wanted) -> their scores. On a graphics card,
        recorded and played back."""
        if self.device.type == "cuda":
            return _PlayedBack(self, steps)
        return lambda tokens, at: steps(self.whole(tokens), self.whole(at))


ROOM = 64  # a reading on a card that plays back is filled out to a whole number of these
KEPT = 2  # recordings kept, the latest used: each holds the card's memory for a reading of its size


class _PlayedBack:
    """A reading recorded once for each size and played back. A card started from Python spends its time
    starting the steps (some ten thousand of them a reading; measured on one: 165 to 261 ms started one by one,
    52 played back, for 300 tokens). A recording is of one size, so the text is filled out to a whole number of
    ``ROOM`` tokens: a position looks only at those before it, and everything is whole numbers, so what is
    filled in after the text changes nothing of the text's own scores (measured: bit for bit). The first
    reading of a size is the recording, and costs a few plain readings. Only the ``KEPT`` sizes used last are
    kept: kept for ever, they filled a 12 GB card (a 1.5B model's reading went from 169 ms to 4.3 s when
    several were held)."""

    def __init__(self, x: Torch, steps):
        self.x, self.steps, self.kept = x, steps, {}

    def __call__(self, tokens, at):
        t, device = self.x.t, self.x.device
        count = len(tokens)
        key = (-(-count // ROOM) * ROOM, len(at))
        if key in self.kept:
            self.kept[key] = self.kept.pop(key)  # the one used last is the last to go
        else:
            while len(self.kept) >= KEPT:
                del self.kept[next(iter(self.kept))]
            given, wanted = t.zeros(key[0], dtype=t.int64, device=device), t.zeros(key[1], dtype=t.int64, device=device)
            for _ in range(2):  # whatever the first runs set up is not part of the recording
                self.steps(given, wanted)
            # Nothing else may be given back to the card while it records: an older recording that is collected
            # in the middle spoils this one (seen: it failed in a process that had recorded another model before,
            # and not in a fresh one). So what can be collected is collected first, and nothing is while it records.
            gc.collect()
            t.cuda.empty_cache()  # what the recordings let go of goes back to the card, for this one to take
            t.cuda.synchronize()
            graph = t.cuda.CUDAGraph()
            collecting = gc.isenabled()
            gc.disable()
            try:
                with t.cuda.graph(graph):
                    scores = self.steps(given, wanted)
            finally:
                if collecting:
                    gc.enable()
            self.kept[key] = (graph, given, wanted, scores)
        graph, given, wanted, scores = self.kept[key]
        given.zero_()
        given[:count] = t.tensor(list(tokens), dtype=t.int64, device=device)
        wanted.copy_(t.tensor(list(at), dtype=t.int64, device=device))
        graph.replay()
        return scores.clone()  # the recording's own memory is written over by the next reading


class Typed:
    def __init__(self, arrays, x):
        """``x``: what computes (``Mlx``, ``Torch``)."""
        self.x = x
        if "values.run" not in arrays:
            raise SystemExit("this engine does models whose sums take 8-bit values (integer_spec.py --run N)")
        self.run = int(arrays["values.run"][0])
        self.mix = int(arrays["values.mix"][0]) if "values.mix" in arrays else 0  # the values are mixed in blocks of this many columns first
        self.head_key = "head" if "head.w" in arrays else "embed"
        if self.mix:
            if self.mix * TOP >= LIMIT:
                raise SystemExit(f"a block of {self.mix} 16-bit values can add up past 2^24")
            h = np.ones((1, 1), dtype=np.float32)
            while h.shape[0] < self.mix:
                h = np.block([[h, h], [h, -h]])
            self.h, self.signs = x.real(h), x.real(arrays["mix.signs"])
        if self.run * NARROW * NARROW >= LIMIT:
            raise SystemExit(f"a run of {self.run} columns of 8-bit values against 8-bit weights can pass 2^24")
        self.layers, self.width, self.heads, self.kv_heads = (int(n) for n in arrays["shape"])
        self.head = self.width // self.heads
        if 2 * self.head * 255 * 255 >= LIMIT:  # the two cross sums of a score are added before they leave floating point
            raise SystemExit(f"a head of {self.head} columns is too wide for attention's scores to be summed in halves below 2^24")
        if any(key.endswith(".runs") for key in arrays):
            raise ValueError("its weights are kept in runs of small whole numbers: this engine computes 8-bit weights a row only (the processor's core computes those)")
        self.a = {key: x.whole(value) for key, value in arrays.items() if not key.endswith(".w")}
        self.f = {key: np.asarray(value).astype(np.int64) for key, value in arrays.items() if key.endswith(".f")}
        self.shifts = {}
        self.fine = [int(n) for n in arrays["score.f"]] if "score.f" in arrays else [SCORE] * self.layers
        self.embed = x.whole(arrays["embed.w"])
        # "how many of these limits is it at or past": one comparison against all of them, not one each
        self.rows_fit = x.whole([2 ** (14 + 2 * i) for i in range(5)])
        self.sum_fits = x.whole([2 ** (20 - 2 * i) for i in range(7)])
        self.totals = x.whole([2 ** (12 + i) for i in range(30)])
        self.by_run = {key[:-2]: self.per_run(value) for key, value in arrays.items() if key.endswith(".w") and not (self.mix and key == "embed.w")}
        self.hidden = {}  # count -> which positions each one may not look at
        self.read = x.reader(self.steps)
        x.done(*self.a.values(), self.embed, *self.by_run.values())

    def shift(self, n, by):
        """n / 2^by to the nearest whole number, halves upward; ``by`` may be negative and may differ per element."""
        x = self.x
        if isinstance(by, int):
            return x.shr(n + (1 << (by - 1)), by) if by > 0 else n * (1 << -by)
        down, up = x.most(by, 0), x.most(-by, 0)
        half = x.where(by > 0, x.shl(by * 0 + 1, x.most(down - 1, 0)), by * 0)
        return x.shl(x.shr(n + half, down), up)

    def halves(self, n):
        """A 16-bit number as 256 * high + low, low from 0 to 255, both as floating point."""
        high = self.x.shr(n, 8)
        return self.x.real(high), self.x.real(n - high * 256)

    def per_run(self, w):
        """The weights as one small matrix per run of columns (a short last run filled out with nothing): runs x run x rows."""
        outs, cols = w.shape
        w = np.concatenate([w, np.zeros((outs, -cols % self.run), dtype=w.dtype)], 1)
        return self.x.real(np.ascontiguousarray(w.reshape(outs, -1, self.run).transpose(1, 2, 0)))

    def narrowed(self, v):
        """The values as 8-bit ones per run of columns, and each run's step (integer_spec.narrowed). The two divisions
        are of whole numbers below 2^18 by ones below 2^10, done in floating point: moved half a step off the places
        where the result is whole, rounding down cannot land on the wrong side. Runs x positions x run, floating point."""
        x = self.x
        count, cols = v.shape
        if self.mix:  # sums and differences of a block's values, each with its column's sign: whole numbers below 2^24, exact
            v = x.times((x.real(v) * self.signs[:cols]).reshape(count, cols // self.mix, self.mix), self.h).reshape(count, cols)
        else:
            v = x.real(v)
        short = -cols % self.run
        if short:
            v = x.join([v, x.nothing((count, short))], 1)
        runs = v.reshape(count, -1, self.run).swapaxes(0, 1)
        largest = x.largest(x.size(runs))
        step = x.most(x.floor((largest + 126.5) / 127.0), 1.0)
        if not self.mix:
            return x.floor((2.0 * runs + step + 0.5) / (2.0 * step)), x.whole(step)
        # Mixed values and their steps are too large for the half-step to be enough room: the division's result is
        # set right in whole numbers by what is left over.
        over = x.whole(largest) + 126 - x.whole(step) * 127  # the step is right when this is from 0 to 126
        step = step + x.real(over >= 127) - x.real(over < 0)
        twice, top = x.whole(2.0 * step), x.whole(2.0 * runs + step)
        narrow = x.whole(x.floor((2.0 * runs + step) / (2.0 * step)))
        left = top - narrow * twice
        narrow = narrow + x.whole(left >= twice) - x.whole(left < 0)
        return x.real(narrow), x.whole(step)

    def sums(self, narrowed, key):
        """Every row's sum of the weights against the values: each run's sum is one exact product, below 2^24."""
        narrow, step = narrowed
        return self.x.total(self.x.whole(self.x.times(narrow, self.by_run[key])) * step, 0)

    def product(self, narrowed, layer, short, f_in, f_out, limit=TOP):
        key = f"{layer}.{short}"
        total = self.sums(narrowed, key)
        if key + ".b" in self.a:
            total = total + self.a[key + ".b"]
        down, half = self.shifts[key, f_in - f_out] if (key, f_in - f_out) in self.shifts else self.shift_of(key, f_in - f_out)
        out = self.x.shr(total + half, down) if down is not None else self.shift(total, self.a[key + ".f"] + (f_in - f_out))
        return out if limit is None else self.x.within(out, limit)

    def shift_of(self, key, more):
        """A product's shift per row is known beforehand; where every row's is downward, half of it is too."""
        by = self.f[key + ".f"] + more
        found = (self.x.whole(by), self.x.whole(1 << (by - 1))) if (by > 0).all() else (None, None)
        self.shifts[key, more] = found
        return found

    def norm(self, h, which, layer):
        a, x = self.a, self.x
        bare, f_out = int(self.f[f"x_{which}.f"][layer]), int(self.f[f"g_{which}.f"][layer])
        largest = x.largest(x.size(h))
        lift = 2 * x.total(x.whole(largest >= self.rows_fit), -1, keep=True)  # so that the row fits 14 bits
        m = x.shr(h, lift)
        t = x.total(m * m, -1, keep=True)
        top, low = x.shr(t, 14), x.low_bits(t, 2**14 - 1)
        j = x.total(x.whole(top < self.sum_fits), -1, keep=True)  # so that 22 bits of the sum are used (top * 4^i < 2^20 for this many i)
        u = x.shl(top, 2 * j) + x.shr(low, 2 * (7 - j))
        root = x.whole(x.floor(x.root(x.real(u))))  # u is below 2^22: the root is within one, and is set right
        root = x.where(root * root > u, root - 1, root)
        root = x.most(x.where((root + 1) * (root + 1) <= u, root + 1, root), 1)
        q = x.least(2**22 // root, 4096)
        z = x.shr(h * q, 12)
        unit = x.within(self.shift(z, 17 - j + lift - bare), TOP)
        return x.within(self.shift(unit * a[f"G_{which}"][layer], bare + int(self.f[f"G_{which}.f"][layer]) - f_out), TOP)

    def turn(self, v, count):
        x, half = self.x, self.head // 2
        cos, sin = self.a["cos"][:count], self.a["sin"][:count]
        cos, sin = x.join([cos, cos], -1), x.join([sin, sin], -1)
        return x.within(self.shift(v * cos + x.join([-v[..., half:], v[..., :half]], -1) * sin, 14), TOP)

    def attend(self, q, k, v, layer, hidden):
        a, x, fine = self.a, self.x, self.fine[layer]
        (qh, ql), (kh, kl) = self.halves(q), tuple(part.swapaxes(1, 2) for part in self.halves(k))
        sums = x.whole(x.times(qh, kh)) * 65536 + x.whole(x.times(qh, kl) + x.times(ql, kh)) * 256 + x.whole(x.times(ql, kl))
        scores = x.within(self.shift(sums, int(self.f["q.f"][layer] + self.f["k.f"][layer]) + 3 - fine), STREAM)
        scores = x.where(hidden, -(2**40), scores)
        index = x.least(self.shift(x.largest(scores) - scores, fine - 7), 2560)  # how far under the best, in 128ths
        e = x.where(hidden, 0, a["exp"][index])
        total = x.total(e, -1, keep=True)
        k_ = x.total(x.whole(total >= self.totals), -1, keep=True)
        weights = x.shr(e * (2**23 // x.shr(total, k_)), k_ + 7)  # e / total to 16 bits, by a 12-bit reciprocal
        # A row's weights add up to no more than 2^16 / (1 - 2^-11): the reciprocal is of the row's sum cut to 12 bits,
        # so it is at most that much too large. No weight is negative, and a value is within 16 bits (it was limited
        # to that), so half of one is at most 255. The sum then stays below 2^24 (at most 16,719,840), whatever the
        # number of positions: no pieces are needed.
        vh, vl = self.halves(v)
        spread = x.real(weights)
        mixed = x.whole(x.times(spread, vh)) * 256 + x.whole(x.times(spread, vl))
        return x.within(self.shift(mixed, 16 + int(self.f["v.f"][layer] - self.f["o_in.f"][layer])), TOP)

    def forward(self, tokens, at=None):
        """The scores after the positions ``at`` (the last one, if not said) of these tokens."""
        return self.read(list(tokens), list([len(tokens) - 1] if at is None else at))

    def steps(self, tokens, at):
        """The same with the tokens and the positions already arrays: nothing here is made on the processor, so
        that a chip that records its steps and plays them back can record these."""
        a, x, count = self.a, self.x, tokens.shape[0]
        if count not in self.hidden:
            self.hidden[count] = x.truth(np.triu(np.ones((count, count), dtype=bool), 1))
        hidden = self.hidden[count]
        h = x.within(self.shift(self.embed[tokens], (a["embed.f"][tokens] - int(self.f["resid.f"][0])).reshape(count, 1)), STREAM)
        share = self.heads // self.kv_heads
        for layer in range(self.layers):
            f = {kind: int(self.f[kind + ".f"][layer]) for kind in ("g_attn", "g_mlp", "q", "k", "v", "o_in", "gate", "up", "curve", "down_in")}
            before_f, middle_f, after_f = (int(self.f["resid.f"][2 * layer + n]) for n in range(3))
            n = self.narrowed(self.norm(h, "attn", layer))  # narrowed once for the three products that take it
            q, k, v = (self.product(n, layer, short, f["g_attn"], f[short]) for short in "qkv")
            q = self.turn(q.reshape(count, self.heads, self.head).swapaxes(0, 1), count)
            k = self.turn(k.reshape(count, self.kv_heads, self.head).swapaxes(0, 1), count)
            v = v.reshape(count, self.kv_heads, self.head).swapaxes(0, 1)
            mixed = self.attend(q, x.each(k, share), x.each(v, share), layer, hidden).swapaxes(0, 1).reshape(count, self.width)
            h = x.within(self.shift(h, before_f - middle_f) + self.product(self.narrowed(mixed), layer, "o", f["o_in"], middle_f, None), STREAM)
            n = self.narrowed(self.norm(h, "mlp", layer))
            gate, up = self.product(n, layer, "gate", f["g_mlp"], f["gate"]), self.product(n, layer, "up", f["g_mlp"], f["up"])
            inner = x.within(self.shift(a[f"{layer}.curve"][gate + TOP] * up, f["curve"] + f["up"] - f["down_in"]), TOP)
            h = x.within(self.shift(h, middle_f - after_f) + self.product(self.narrowed(inner), layer, "down", f["down_in"], after_f, None), STREAM)
        n = self.narrowed(self.norm(h[at], "last", 0))
        return x.within(self.shift(self.sums(n, self.head_key), a[self.head_key + ".f"] + (int(self.f["g_last.f"][0]) - LOGIT)), STREAM)


def backends(only=None):
    """What can compute here, by name; ``only`` picks one (mlx, cuda, mps, cpu)."""
    found = []
    if only in (None, "mlx"):
        try:
            found.append(Mlx())
        except ImportError:
            if only:
                raise SystemExit("MLX is not installed here")
    if only != "mlx":
        try:
            import torch
        except ImportError:
            torch = None
            if only:
                raise SystemExit("PyTorch is not installed here")
        if torch is not None:
            for device, there in (("cuda", torch.cuda.is_available()), ("cpu", only == "cpu")):
                if there and only in (None, device):
                    found.append(Torch(device))
    if not found:
        raise SystemExit(f"nothing here to compute on{' as ' + only if only else ''}")
    return found


def digest(whole):
    return hashlib.sha256(np.ascontiguousarray(whole.astype(np.int32)).tobytes()).hexdigest()[:12]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=pathlib.Path, required=True, help="the whole-number model integer_spec.py wrote with --run")
    parser.add_argument("--check", action="store_true", help="set the scores against the plain reference (needs torch)")
    parser.add_argument("--on", choices=["mlx", "cuda", "cpu"], help="what computes; every graphics chip found here, if not said")
    args = parser.parse_args()
    arrays = dict(np.load(args.model))
    print(f"machine: {platform.system()} {platform.machine()}; runs of {int(arrays['values.run'][0]) if 'values.run' in arrays else 0} columns"
          + (f", mixed in blocks of {int(arrays['values.mix'][0])}" if "values.mix" in arrays else ""))
    short = [151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 3838, 374, 264, 30863, 30, 151645, 198, 151644, 77091, 198]
    long = [(7919 * n + 13) % 150000 for n in range(300)]
    for x in backends(args.on):
        print(f"{x.name}")
        model = Typed(arrays, x)
        if args.check:
            import torch

            sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
            import integer_spec

            reference = integer_spec.Reference(arrays)
            with torch.no_grad():
                for name, tokens, at in (("short", short, list(range(len(short)))), ("long", long, [150, 299]), ("a prefix of the long one", long[:200], [199])):
                    same = np.array_equal(reference.forward(tokens, at=at).numpy(), x.numpy(model.forward(tokens, at=at)))
                    print(f"  against the reference, the scores of {name} ({len(tokens)} tokens, {len(at)} positions): {'the same whole numbers' if same else 'DIFFERENT'}")
        for name, tokens in (("short", short), ("long", long)):
            print(f"  {name} ({len(tokens)} tokens): scores {digest(x.numpy(model.forward(tokens, at=list(range(len(tokens))))))}")
        written = list(short)
        for _ in range(8):
            written.append(int(x.numpy(model.forward(written)).argmax()))
        print(f"  8 tokens written, always the best-scoring: {hashlib.sha256(str(written).encode()).hexdigest()[:12]}")
        for name, tokens in (("short", short), ("long", long)):
            took = []
            for _ in range(7):
                began = time.perf_counter()
                x.done(model.forward(tokens))
                took.append((time.perf_counter() - began) * 1000)
            took = sorted(took[1:])
            print(f"  one reading of {len(tokens)} tokens: {took[0]:.0f} to {took[-1]:.0f} ms (middle {took[len(took) // 2]:.0f})")
        fresh = [(31 * n + 7) % 150000 for n in range(500)]  # a size not read yet: on a card that plays back, the first is the recording
        took = []
        for _ in range(4):
            began = time.perf_counter()
            x.done(model.forward(fresh))
            took.append((time.perf_counter() - began) * 1000)
        print(f"  500 tokens, a size not read before: the first reading {took[0]:.0f} ms, then {min(took[1:]):.0f}")


if __name__ == "__main__":
    main()
