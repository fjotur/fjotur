"""The card's steps, with each run of small steps made one.

On a card a step costs about as much to start as a small one takes to do, and one position through the model
is thousands of small steps (add, shift, compare, clamp, each over a few hundred numbers). Here each run of
them that works number by number is written once as a kernel of the card's own (compiled by the card's
compiler, which PyTorch carries), so that it is one step. What the kernels compute is what ``card.OnCard``'s
separate steps compute, to the bit: every method here stands for the one of the same name there, takes and
gives the same, and is checked against it on the card before a model is served (``check``); if any differs
the model is not opened.

A kernel's tensors are all of one type, and so is what it gives; inside, it may go through others (a root
through floating point, a division through whole numbers), and sets right what that could round.

Sums of products are taken straight from weights kept as bytes, where a card keeps them so. For one position,
by a kernel of the kind above: it works on one number at a time and is given no tensor to read through, so it
is given where the weights and the values lie (their addresses, as numbers) and reads a piece of a row of each;
the pieces' sums are then added up. For more positions, by the card maker's own product of bytes
(``card_bytes``), called directly: it is faster than the library's product of floating point at
every size, and reads a quarter of the bytes. Nothing has to be kept as floating point then. It is handed in
(``products``); without it, or for a product it does not take, the sums are taken in floating point.
"""

from __future__ import annotations

import functools

from . import shifts as by_grids
from .card import PIECE, STREAM, TOP, OnCard
from .forward import ROUNDING

FREE = 2**62  # as a limit: none (``no_limit`` among the steps that round)
# The steps that round, as a kernel carries them: the text the processor's core includes, word for word, its
# functions made members of ``rounds`` (a kernel is one function, and can hold others only so).
ON_A_CARD = ROUNDING.read_text()
ROUNDS = "typedef long long whole;\n        struct rounds {\n" + ON_A_CARD.replace("ROUNDS", "static") + "        };\n"

# name -> (how many results, the numbers given by name with what they are when not given, the kernel)
KERNELS = {
    "squared": (1, {}, """template <typename T> T squared(T h, T low, T high) {
        """ + ROUNDS + """        T m = h >> (T)rounds::down_to_14_bits((whole)(high > -low ? high : -low));
        return m * m; }"""),
    "normed": (1, {"bare": 0, "after": 0}, """template <typename T> T normed(T h, T low, T high, T total, T gain, T bare, T after) {
        """ + ROUNDS + """        whole lift = rounds::down_to_14_bits((whole)(high > -low ? high : -low));
        whole j = rounds::up_to_22_bits((whole)total), q = rounds::over_root((whole)total, j);
        whole z = ((whole)h * q) >> 12;
        whole unit = rounds::clamp(rounds::shift(z, (whole)(17 - j + lift - bare)), 32767);
        return (T)rounds::clamp(rounds::shift(unit * (whole)gain, (whole)after), 32767); }"""),
    # A row over the root of the sum of its squares, where the row's largest number is given (it may be one the row
    # does not hold: a floor, or the row's own doubled) and a number may stand under the root beside the squares.
    "squared_of": (1, {"wide": 0}, """template <typename T> T squared_of(T h, T largest, T wide) {
        """ + ROUNDS + """        whole lift = wide ? rounds::down_to_14_bits_of_32((whole)largest) : rounds::down_to_14_bits((whole)largest);
        T m = h >> (T)lift;
        return m * m; }"""),
    "over": (1, {"bare": 0, "wide": 0}, """template <typename T> T over(T h, T largest, T total, T under, T bare, T wide) {
        """ + ROUNDS + """        whole lift = wide ? rounds::down_to_14_bits_of_32((whole)largest) : rounds::down_to_14_bits((whole)largest);
        whole sum = (whole)total + ((whole)under >> (2 * lift));
        whole j = rounds::up_to_22_bits(sum), q = rounds::over_root(sum, j);
        whole z = ((whole)h * q) >> 12;
        return (T)rounds::clamp(rounds::shift(z, (whole)(17 - j + lift - bare)), 32767); }"""),
    # The same with what comes before and after it in one step: a row whose largest number may be raised to a
    # least one, doubled first where it is small, a number standing under the root, and gains after it.
    "squares": (1, {"wide": 0, "doubled": 0}, """template <typename T> T squares(T h, T low, T high, T least, T wide, T doubled) {
        """ + ROUNDS + """        whole largest = (whole)(high > -low ? high : -low);
        if (largest < (whole)least) largest = (whole)least;
        whole up = doubled ? rounds::doubled_to_14_bits(largest) : 0;
        whole lift = wide ? rounds::down_to_14_bits_of_32(largest << up) : rounds::down_to_14_bits(largest << up);
        whole m = ((whole)h * ((whole)1 << up)) >> lift;
        return (T)(m * m); }"""),
    "rooted": (1, {"bare": 0, "after": 0, "wide": 0, "doubled": 0, "gained": 0},
               """template <typename T> T rooted(T h, T low, T high, T total, T gain, T floor, T least, T bare, T after, T wide, T doubled, T gained) {
        """ + ROUNDS + """        whole largest = (whole)(high > -low ? high : -low);
        if (largest < (whole)least) largest = (whole)least;
        whole up = doubled ? rounds::doubled_to_14_bits(largest) : 0;
        whole lift = wide ? rounds::down_to_14_bits_of_32(largest << up) : rounds::down_to_14_bits(largest << up);
        whole sum = (whole)total + (((whole)floor << (2 * up)) >> (2 * lift));
        whole j = rounds::up_to_22_bits(sum), q = rounds::over_root(sum, j);
        whole z = ((whole)h * ((whole)1 << up) * q) >> 12;
        whole unit = rounds::clamp(rounds::shift(z, (whole)(17 - j + lift - bare)), 32767);
        return gained ? (T)rounds::clamp(rounds::shift(unit * (whole)gain, (whole)after), 32767) : (T)unit; }"""),
    "shifted": (1, {}, """template <typename T> T shifted(T n, T by) {
        """ + ROUNDS + """        return (T)rounds::shift((whole)n, (whole)by); }"""),
    "shifted_by": (1, {"by": 0}, """template <typename T> T shifted_by(T n, T by) {
        """ + ROUNDS + """        return (T)rounds::shift((whole)n, (whole)by); }"""),
    "narrow": (1, {}, """template <typename T> T narrow(T value, T low, T high) {
        """ + ROUNDS + """        whole step = rounds::step_of((whole)(high > -low ? high : -low));
        whole top = 2 * (whole)value + step, n = top / (2 * step);
        if (top - n * 2 * step < 0) n -= 1;
        return (T)n; }"""),
    "step": (1, {}, """template <typename T> T step(T low, T high) {
        """ + ROUNDS + """        return (T)rounds::step_of((whole)(high > -low ? high : -low)); }"""),
    "summed": (1, {"top": FREE}, """template <typename T> T summed(T sum, T step, T bias, T by, T top) {
        """ + ROUNDS + """        return (T)rounds::summed((whole)(sum * step), (whole)bias, (whole)by, (whole)top); }"""),
    "turned": (1, {}, """template <typename T> T turned(T v, T other, T cos, T sin, T sign) {
        """ + ROUNDS + """        return (T)rounds::clamp(rounds::shift((whole)(v * cos + other * sign * sin), 14), 32767); }"""),
    "half": (1, {}, """template <typename T> T half(T n, T low) {
        T high = floor(n / 256);
        return low > 0 ? n - 256 * high : high; }"""),
    "scored": (1, {"by": 0}, """template <typename T> T scored(T hh, T hl, T lh, T ll, T hidden, T by) {
        """ + ROUNDS + """        whole n = (whole)(hh * 65536 + (hl + lh) * 256 + ll);
        return hidden ? -((T)1 << 40) : (T)rounds::clamp(rounds::shift(n, (whole)by), 8388607); }"""),
    "under": (1, {"by": 0}, """template <typename T> T under(T score, T best, T hidden, T by) {
        """ + ROUNDS + """        T out = (T)rounds::shift((whole)(best - score), (whole)by);
        return hidden ? 2561 : (out > 2560 ? 2560 : out); }"""),
    "weighed": (1, {}, """template <typename T> T weighed(T e, T total) {
        """ + ROUNDS + """        whole past = rounds::bits_past_12((whole)total);
        return (T)rounds::share_of((whole)e, rounds::over_total((whole)total, past), past); }"""),
    "dotted": (1, {"weights": 0, "values": 0, "rows": 0, "wide": 0, "positions": 0}, """template <typename T> T dotted(T position, T run, T row, T piece, T weights, T values, T rows, T wide, T positions) {
        // four bytes of each at a time: one instruction multiplies four pairs of bytes and adds the four products up
        const int* w = (const int*)((const signed char*)weights + ((run * rows + row) * wide + piece * %d));
        const int* x = (const int*)((const signed char*)values + ((run * positions + position) * wide + piece * %d));
        int sum = 0;
#if defined(__HIPCC_RTC__) || defined(__HIP__)
        // (AMD's compiler has no word for it: the four products written out)
        for (int i = 0; i < %d; i++) for (int j = 0; j < 4; j++) sum += (int)(signed char)(w[i] >> (8 * j)) * (int)(signed char)(x[i] >> (8 * j));
#else
        for (int i = 0; i < %d; i++) sum = __dp4a(w[i], x[i], sum);
#endif
        return (T)sum; }""" % (PIECE, PIECE, PIECE // 4, PIECE // 4)),
    "mixed": (1, {"by": 0}, """template <typename T> T mixed(T high, T low, T by) {
        """ + ROUNDS + """        return (T)rounds::clamp(rounds::shift((whole)(high * 256 + low), (whole)by), 32767); }"""),
}
_made: dict = {}


class Narrow:
    """Positions' values narrowed for the products, as the card's own kernel made them: ``values`` (positions x
    columns, 8-bit), ``steps`` (positions x runs) and ``offs`` (each run's step times the sum of its values), which
    is what a product kept in runs reads. Taken apart as the two the separate steps give (the values as floating
    point, runs x positions x run, and the steps, runs x positions x 1), it makes them of those."""

    def __init__(self, values, steps, offs, run: int) -> None:
        self.values, self.steps, self.offs, self.run = values, steps, offs, run

    def __iter__(self):
        count, runs = self.steps.shape
        yield self.values.reshape(count, runs, self.run).swapaxes(0, 1).float()
        yield self.steps.T.reshape(runs, count, 1)


def kernel(name: str, maker):
    """The kernel ``name`` of ``KERNELS``, as ``maker``'s runtime makes it from its text (once for each maker)."""
    if (maker.name, name) not in _made:
        results, named, code = KERNELS[name]
        _made[maker.name, name] = maker.kernel_from_text(code, results, named)
    return _made[maker.name, name]


class Fused(OnCard):
    in_stretches = False  # (its kernels attend, and take the places before a layer as they are handed over)

    def __init__(self, arrays, card, products=None, own=None, stored=None, tables=None) -> None:
        """``products``: what gives sums of products of bytes for several positions (``of``, as ``ByteProducts``
        has it), or None: those sums are then taken in floating point. ``own``: what gives one position's sums
        and their ending in one step (``product_of_one``, as ``card_own.OwnKernels`` has it), or None: they go by
        the kernel that sums a piece of a row, and the steps after it."""
        self.kernel = functools.partial(kernel, maker=card.maker)  # (before the steps are first taken, as making the model does)
        super().__init__(arrays, card, stored, tables)
        t, a, whole = card.t, self.always, self.whole
        half = self.turned // 2  # (of the columns a head has turned by the position)
        a["turn_sign"] = whole([-1] * half + [1] * half)
        a["exp_or_nothing"] = t.cat([a["exp"], whole([0])])  # one more place: what is hidden weighs nothing
        a["one"], a["nothing"] = whole([1]), whole([0])
        as_float = lambda which, shape: t.tensor(which, dtype=t.float32, device=card.device).reshape(shape)  # noqa: E731
        # Which half each of the four sums of a score takes of what asks and of what is remembered, and of a value.
        a["of_q"], a["of_k"], a["of_v"] = as_float([0, 0, 1, 1], (4, 1, 1, 1)), as_float([0, 1, 0, 1], (4, 1, 1, 1)), as_float([0, 1], (2, 1, 1, 1))
        self.places: dict = {}  # of a product's runs, rows and pieces: which each of a kernel's numbers is
        self.products, self.own = products, own
        # Looking back by the kernel that reads what is remembered where it lies, where there is one.
        self.looks = getattr(own, "looked_back", None)
        self.checked: set = set()
        # (a step that another is made of is checked before it: what the other is set against then rests on it)
        self.check(["_shift", "_over_root", "_norm", *(["_length_one"] if "rows_small" in a else []), *(["_read_to_length_one"] if "rows_fit_wide" in a else []),
                    "_narrowed", "_turn", "_attend"])

    def hold(self, piece) -> None:
        super().hold(piece)
        # The first products there are of each kind, a layer's and the scores': they differ in rows and columns, and
        # what is right for one size of product need not be for another.
        # What enters a layer for guessing is brought to length one in rows as wide as all the streams, with numbers
        # under the root that are its own, and goes through two products of another size again.
        kind = "the scores' products" if piece == "scores" else "what enters" if piece == "entering" else "a layer's products"
        if piece != "table" and kind not in self.checked:
            self.check(["_shift", "_norm", "_product_of"] if piece == "entering" else ["_product_of"], piece)
            self.checked.add(kind)

    # -- the steps

    def _shift(self, n, by):
        t = self.card.t
        if n.dtype != t.int64:
            return OnCard._shift(self, n, by)
        if isinstance(by, int):
            return self.kernel("shifted_by")(n, by=by)
        return self.kernel("shifted")(n, by if by.dtype == t.int64 else by.long())

    def _over_root(self, h, largest, bare, under=None, wide=False):
        t = self.card.t
        if not isinstance(bare, int) or h.dtype != t.int64 or largest.dtype != t.int64:
            return OnCard._over_root(self, h, largest, bare, under, wide)
        if under is None:  # (a model's tables are made by these steps too, before this object's own numbers are)
            under = self.always.get("nothing")
            if under is None:
                under = self.always["nothing"] = self.whole([0])
        total = self.kernel("squared_of")(h, largest, wide=int(wide)).sum(dim=-1, keepdim=True)
        return self.kernel("over")(h, largest, total, under.long(), bare=bare, wide=int(wide))

    def _number(self, n: int):
        """A whole number as a tensor of one, made once."""
        if ("number", n) not in self.always:
            self.always["number", n] = self.whole([n])
        return self.always["number", n]

    def _rooted(self, h, gain, floor, bare: int, after: int, wide: bool, doubled: bool):
        """A row over its root in three steps (its least and largest, its squares' sum, the rest): see ``rooted``."""
        t = self.card.t
        low, high = t.aminmax(h, dim=-1, keepdim=True)
        under, least = (self._number(n) for n in (floor or (0, 0)))
        total = self.kernel("squares")(h, low, high, least, wide=int(wide), doubled=int(doubled)).sum(dim=-1, keepdim=True)
        return self.kernel("rooted")(h, low, high, total, self._number(1) if gain is None else gain, under, least,
                                bare=bare, after=after, wide=int(wide), doubled=int(doubled), gained=int(gain is not None))

    def _fits(self, h, gain, *shifts) -> bool:
        t = self.card.t
        return h.dtype == t.int64 and all(isinstance(by, int) for by in shifts) and (gain is None or isinstance(gain, int) or gain.dtype == t.int64)

    def _length_one(self, h, gain, by):
        if not self._fits(h, gain, by):
            return OnCard._length_one(self, h, gain, by)
        return self._rooted(h, self._number(gain) if isinstance(gain, int) else gain, None, by_grids.UNIT, by, wide=False, doubled=True)

    def _read_to_length_one(self, h, floor):
        if not self._fits(h, None):
            return OnCard._read_to_length_one(self, h, floor)
        return self._rooted(h, None, floor, by_grids.UNIT, 0, wide=True, doubled=True)

    def _narrowed(self, v):
        t = self.card.t
        made = getattr(getattr(self, "own", None), "narrowed", None)  # (a model's tables are made by these steps too, before this object's own kernels are named)
        if made is not None and not self.mix and v.ndim == 2 and v.dtype == t.int64:
            runs, run = self._runs(v.shape[1])
            if run <= 32:  # by the card's own kernel: one step, and what a product kept in runs reads as it is
                return Narrow(*made(v, runs, run), run)
        runs = self._in_runs(v)
        low, high = t.aminmax(runs, dim=-1, keepdim=True)
        return self.kernel("narrow")(runs, low, high), self.kernel("step")(low, high).long()

    def _product_of(self, narrowed, held, limit=TOP, which=None, less=None):
        if less is not None:  # each position's sums by a shift of its own: no kernel here ends them so, the library's steps do
            return OnCard._product_of(self, tuple(narrowed), held, limit, which, less)
        if "runs" in held:  # weights kept in runs of small whole numbers
            if getattr(self.own, "runs_ended", None) is None:
                return OnCard._product_of(self, tuple(narrowed), held, limit, which)  # no kernel of the card's own: by the library's steps
            if isinstance(narrowed, Narrow):  # already as the kernel reads them
                return self.own.runs_ended(held, narrowed.values, narrowed.steps, narrowed.offs, FREE if limit is None else limit, which)
            narrow, step = narrowed
            count = narrow.shape[1]  # the weights read as they are packed, a row once for each position (its own matrix's rows, where each has one)
            steps = step.reshape(-1, count).T.contiguous()
            return self.own.runs_ended(held, narrow.to(self.card.t.int8).swapaxes(0, 1).reshape(count, -1).contiguous(), steps,
                                       (narrow.sum(dim=-1).long().T * steps).contiguous(), FREE if limit is None else limit, which)
        t, a = self.card.t, self.always
        narrow, step = narrowed
        count = narrow.shape[1]
        runs, rows, wide = held["bytes"].shape if "bytes" in held else (0, 0, 0)
        sums = None
        if which is not None and ("bytes" not in held or getattr(self.own, "product_of_each", None) is None):
            return OnCard._product_of(self, narrowed, held, limit, which)  # each position against a matrix of its own, with no kernel that reads one: by the library's steps
        if "bytes" in held:
            values = narrow.to(t.int8)
            if values.shape[-1] != wide:
                values = t.nn.functional.pad(values, (0, wide - values.shape[-1]))
            values = values.contiguous()  # runs x positions x wide, as what reads it reaches into it
            if which is not None:  # each position's own rows, read as bytes where they lie
                return self.own.product_of_each(held, values, step.reshape(runs, count).contiguous(), which, FREE if limit is None else limit)
            if count == 1 and self.own is not None:  # one position, in one step: the weights read as the card reads fastest
                return self.own.product_of_one(held, values, step.reshape(-1).contiguous(), FREE if limit is None else limit)
            if count == 1:  # one position: every weight read once, by a kernel that gives a piece's sum
                if (runs, rows, wide) not in self.places:
                    each = lambda many, shape: t.arange(many, device=self.card.device).reshape(shape)  # noqa: E731
                    self.places[runs, rows, wide] = (each(1, (1, 1, 1, 1)), each(runs, (1, runs, 1, 1)), each(rows, (1, 1, rows, 1)),
                                                     each(wide // PIECE, (1, 1, 1, wide // PIECE)))
                sums = self.kernel("dotted")(*self.places[runs, rows, wide], weights=held["bytes"].data_ptr(), values=values.data_ptr(), rows=rows, wide=wide,
                                        positions=1).sum(dim=-1).swapaxes(0, 1)  # runs x the position x rows
            elif self.products is not None:  # more: the card maker's product of bytes
                ended, as_given = getattr(self.own, "ended", None), getattr(self.products, "sums", None)
                if ended is not None and as_given is not None:  # and ended in one step of the card's own, from the 32-bit sums
                    sums = as_given(held["bytes"], values)
                    if sums is not None:
                        return ended(held, sums, step.reshape(sums.shape[0], count).contiguous(), FREE if limit is None else limit)
                sums = self.products.of(held["bytes"], values)
        if sums is None:
            sums = self._sums(held, narrow)
        sums, step = (sums[0], step[0]) if sums.shape[0] == 1 else ((sums * step).sum(dim=0), a["one"])
        return self.kernel("summed")(sums, step, held.get("b", a["nothing"]), held["by"], top=FREE if limit is None else limit)

    def _norm(self, h, gain, bare, by, floor=None):
        t = self.card.t
        if floor is not None:  # (with a number under the root, and a least for the row's largest)
            if not self._fits(h, gain, bare, by):
                return OnCard._norm(self, h, gain, bare, by, floor)
            return self._rooted(h, self._number(gain) if isinstance(gain, int) else gain, floor, bare, by, wide=False, doubled=False)
        low, high = t.aminmax(h, dim=-1, keepdim=True)
        total = self.kernel("squared")(h, low, high).sum(dim=-1, keepdim=True)
        return self.kernel("normed")(h, low, high, total, gain, bare=bare, after=by)

    def _turn(self, v, cos, sin):
        return self.kernel("turned")(v, self.card.t.roll(v, v.shape[-1] // 2, -1), cos, sin, self.always["turn_sign"])

    def _attend(self, q, keys, values, layer, hidden):
        t, a = self.card.t, self.always
        by_scores, fine, by_mixed = self._shifts(layer)
        if self.looks is not None:
            # The same kernel on what was handed over (already gathered: remembered heads x places x head): each
            # position looks at the places up to the last that is not hidden from it.
            heads, share, n, each = q.shape
            last = (~hidden.bool()).sum(dim=-1) - 1
            # hidden by position (every remembered head looks alike), or by remembered head (one position of each)
            last = last.repeat(heads) if hidden.ndim == 2 else last.reshape(-1)
            keys, values, each = keys.to(t.int16).contiguous(), values.to(t.int16).contiguous(), t.arange(heads, device=q.device)
            return self.looks(q, self.own.at(keys, each, keys.shape[1]), self.own.at(values, each, keys.shape[1]), last.contiguous(),
                              a["exp_32"], keys.shape[1], *self._shifts(layer))
        half, hidden = self.kernel("half"), hidden.long()
        heads, share, n, each = q.shape
        # The heads that share what one head remembers are laid one after another, as more positions of that
        # head: what is remembered is then read as it lies, not copied once for each of them.
        sums = t.matmul(half(q.float().reshape(1, heads, share * n, each), a["of_q"]), half(keys.float().swapaxes(1, 2)[None], a["of_k"])).long()
        sums = sums.reshape(4, heads, share, n, -1)
        scores = self.kernel("scored")(sums[0], sums[1], sums[2], sums[3], hidden, by=by_scores)
        e = a["exp_or_nothing"][self.kernel("under")(scores, scores.amax(dim=-1, keepdim=True), hidden, by=fine - 7)]
        spread = self.kernel("weighed")(e, e.sum(dim=-1, keepdim=True)).float()
        sums = t.matmul(spread.reshape(1, heads, share * n, -1), half(values.float()[None], a["of_v"])).long().reshape(2, heads, share, n, each)
        return self.kernel("mixed")(sums[0], sums[1], by=by_mixed)

    # -- that they are the separate steps

    def check(self, steps, layer=0) -> None:
        """Each step here against the separate steps, on numbers at their limits and in between; a model is not
        served by kernels that give anything else. ``layer``: whose products and tables (or "scores")."""
        t, a, device = self.card.t, self.always, self.card.device
        made = t.Generator(device="cpu").manual_seed(11)

        def drawn(shape, most):
            sizes = t.randint(0, 5, shape[:-1] + (1,), generator=made)  # rows of nothing, of little, of the most there is
            rows = t.randint(-most, most + 1, shape, generator=made)
            rows = t.where(sizes == 0, 0, t.where(sizes == 1, rows % 7 - 3, t.where(sizes == 2, t.sign(rows) * most, rows)))
            return rows.to(device)

        def alone(cols, values):  # rows of nothing but one number: where a step turns from one case to the next
            rows = t.zeros((len(values), cols), dtype=t.int64)
            rows[t.arange(len(values)), t.arange(len(values)) * 37 % cols] = t.tensor(values)
            return rows.to(device)

        def aligned(shape):  # the first place all the most there is, the second all the least: sums as large as they come
            rows = drawn(shape, TOP)
            rows[..., 0, :], rows[..., 1, :] = TOP, -TOP
            return rows

        powers = [sign * (2**k - less) for k in range(24) for less in (0, 1) for sign in (1, -1)]
        steps_of_127 = [sign * (127 * k + more) for k in (1, 2, 100, 258) for more in (-1, 0, 1) for sign in (1, -1) if 127 * k + more <= TOP]
        turns = min(self.positions, 2048)  # enough numbers that some land exactly between two whole ones
        several = self.streams > 1  # (several streams are mixed where one is normalised: each stream with gains of its own, all of them narrowed side by side)
        # (the gains of two streams at the first place, from the file: this is checked before any piece is on the card)
        gains = (lambda: self.whole(self.a["hc.G"][0]).reshape(self.streams, self.width)[[0, self.streams - 1]]) if several else (lambda: [a[table][0] for table in ("G_attn", "G_last")])
        narrowed = {self.width, self.inner} | ({self.stream_width, self.shapes["hc0.down.w"][0]} if several else set())
        rows_of = lambda cols, most: t.cat([drawn((33, cols), most), alone(cols, [n for n in powers if abs(n) <= most])])  # noqa: E731
        largest_of = lambda rows: rows.abs().amax(dim=-1, keepdim=True)  # noqa: E731
        given = {
            "_shift": lambda: [(drawn((33, self.width), STREAM) * 257, by) for by in (-3, 0, 1, 7, 20)] + [
                (drawn((33, self.width), STREAM) * 257, t.randint(-4, 24, (33, 1), generator=made).to(device)),
                (drawn((5, 33, self.width), TOP), t.randint(-2, 17, (1, 33, 1), generator=made).to(device))],
            # a row's own largest number, one above it (a floor), a number under the root; and rows of up to 32 bits
            "_over_root": lambda: [(rows, largest_of(rows), bare) for rows in (rows_of(self.width, STREAM), rows_of(self.head, TOP)) for bare in (-2, 0, 5, by_grids.UNIT)] + [
                (rows, t.clamp(largest_of(rows), min=floor), bare, t.full_like(largest_of(rows), under)) for rows in (rows_of(self.width, STREAM),)
                for bare in (0, by_grids.UNIT) for floor, under in ((1, 1), (181, 32761), (4096, 2**24))] + ([
                (rows, t.clamp(largest_of(rows), min=floor), by_grids.UNIT, t.full_like(largest_of(rows), under), True) for rows in (rows_of(self.width, 2**31 - 1),)
                for floor, under in ((1, 1), (65536, 2**32))] if "rows_fit_wide" in a else []),
            "_norm": lambda: [(t.cat([drawn((33, self.width), STREAM), alone(self.width, powers)]), gain, bare, bare + 3 - after)
                              for gain in gains() for bare in (-2, 0, 5) for after in (-1, 4, 9)] + [
                             (rows_of(self.width, STREAM), gain, bare, bare + 3, floor) for gain in gains() for bare in (0, 5) for floor in ((1, 1), (32761, 181), (2**24, 4096))],
            # rows of small numbers (doubled first) and of large; gains of the model's, and none
            "_length_one": lambda: [(rows, gain, by) for rows in (rows_of(self.head, TOP), rows_of(self.head, 7), rows_of(self.head, 300))
                                    for gain, by in ((1, 0), (gains()[0][:self.head], by_grids.UNIT - 2), (gains()[0][:self.head], by_grids.UNIT + 3))],
            "_read_to_length_one": lambda: [(rows, floor) for rows in (rows_of(self.width, 2**31 - 1), rows_of(self.width, 900), rows_of(self.width, 3))
                                            for floor in ((1, 1), (65536, 256), (2**30, 32768))],
            "_narrowed": lambda: [(t.cat([drawn((33, cols), TOP), alone(cols, steps_of_127)]),) for cols in narrowed],
            "_turn": lambda: [(drawn((self.kv_heads, turns, self.turned), TOP), *(t.cat([turn[:turns], turn[:turns]], -1) for turn in (a["cos"], a["sin"])))],
            "_attend": lambda: [(aligned((self.kv_heads, self.heads // self.kv_heads, 5, self.head)), aligned((self.kv_heads, 40, self.head)),
                                 aligned((self.kv_heads, 40, self.head)), number,
                                 t.arange(40, device=device)[None, :] > t.tensor([0, 1, 20, 38, 39], device=device)[:, None])
                                for number in {0, self.layers - 1}] + [
                                # and one position of each of three jobs: each job's remembered heads as heads of their own, each looking as far as it has read
                                (drawn((3 * self.kv_heads, self.heads // self.kv_heads, 1, self.head), TOP), aligned((3 * self.kv_heads, 40, self.head)),
                                 aligned((3 * self.kv_heads, 40, self.head)), 0,
                                 (t.arange(40, device=device)[None, :] > t.tensor([0, 20, 39], device=device)[:, None]).repeat_interleave(self.kv_heads, 0).reshape(-1, 1, 1, 40))],
            # of several positions, and of one (which reads the weights another way), each several times
            "_product_of": lambda: [(OnCard._narrowed(self, drawn((count, self.width), TOP)), self.kept["scores"]["head"], STREAM) for count in (17, 1, 1, 2, 4, 16, 64)] if layer == "scores" else
                                   [(narrowing(self, drawn((count, self.width), TOP)), self.kept[layer][name], None)  # (one position, and a few positions' streams side by side)
                                    for name in ("token", "stream") for count in (17, 1, 1, 2, 4, 16, 64) for narrowing in (OnCard._narrowed, type(self)._narrowed)] if layer == "entering" else
                                   [(narrowing(self, drawn((count, self.shapes[name + ".w"][1]), TOP)), held, limit, *which(count))
                                    for name, held, limit, which in products_of_the_layer() for count in (17, 1, 1, 2, 3, 4, 16, 64, 256)
                                    for narrowing in (OnCard._narrowed, type(self)._narrowed)],  # (the values as the separate steps give them, and as this core hands them on)
        }

        if layer == "entering":  # a token's row and all a position's streams, each with its gains and what stands under its root; every token's shift
            held, of = self.kept[layer], self.enters
            given["_shift"] = lambda: [(drawn((count, self.width), STREAM), held["by"][t.linspace(0, self.vocab - 1, count).long().to(device)][:, None]) for count in (1, 33)] + [
                (drawn((2, self.width), STREAM), t.stack([held["by"].min(), held["by"].max()])[:, None])]
            given["_norm"] = lambda: [(rows_of(self.width, STREAM), held["token.gain"], of.bare[0], of.by[0], held["floor"][0])] + [
                (rows, held["stream.gain"], of.bare[1], of.by[1], held["floor"][which]) for which in (1, 2)
                for rows in (rows_of(self.stream_width, STREAM), rows_of(self.stream_width, STREAM) // 4096, drawn((1, self.stream_width), STREAM))]

        def products_of_the_layer():
            """A product of what mixes the layer's positions and one that ends it; a feed-forward step's first and
            last, or in a mixture of experts the router and the experts' first and last, each position against
            an expert of its own. By a name its shape is kept under, the product, its limit, and what says which
            matrix of it each of so many positions takes."""
            held, all_rows = self.kept[layer], lambda count: ()  # noqa: E731
            mixing = [(f"hc{2 * layer}.{short}", held[f"first.{short}"], TOP, all_rows) for short in ("down", "up")] if several else []  # (where several streams are mixed: the narrow product and the wide one)
            if not self.experts:
                return mixing + [(f"{layer}.{short}", held[short], limit, all_rows) for short, limit in (("q", TOP), ("o", None), ("gate", TOP), ("down", None))]
            own = lambda count: (t.randint(0, self.experts, (count,), generator=made).to(device),)  # noqa: E731
            return (mixing + [(f"{layer}.{short}", held[short], limit, all_rows) for short, limit in (("q", TOP), ("o", None), ("route", TOP))]
                    + [(f"{layer}.e0.{short}", held["experts"][short], limit, own) for short, limit in (("gate", TOP), ("down", None))])

        with t.inference_mode():
            for step in steps:
                for case in given[step]():
                    want, got = getattr(OnCard, step)(self, *case), getattr(self, step)(*case)
                    pairs = zip(want, got) if isinstance(want, tuple) else [(want, got)]
                    if not all(one.dtype == other.dtype and t.equal(one, other) for one, other in pairs):
                        raise RuntimeError(f"on this card the one-step kernel for {step} does not give what the separate steps give")
                self.checked.add(step)
