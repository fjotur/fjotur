"""The whole-number model written in whole numbers (``fjotur/engines/whole/forward.c``), a token at a time or many at once, set against the reference and timed.

``integer_engine.py`` computes the same model inside 32-bit floating point and takes four to five times as
long as ordinary arithmetic, most of it splitting numbers into pieces and joining them again. Here every
step is the reference's own, in 32- and 64-bit integers, on the processor, keeping what each layer remembers
so that a token costs one token's work. Many tokens can be read in one call (a prompt, or guesses to be
checked): the same steps, with each row of weights held against several positions at a time.

    uv run --group torch python reference/integer_forward.py --model FILE [--check] [--way NAME] [--threads N] [--write N]

FILE is the model ``integer_spec.py`` wrote. ``--check`` sets every step at every position of a prompt
against the reference (needs torch). The digests at the end are for setting two machines side by side.
"""
import argparse, ctypes, hashlib, os, pathlib, platform, sys, time
import numpy as np

from fjotur.engines.whole.forward import (  # noqa: F401  (the engine itself; this file checks and times it)
    BLOCK, FINER, LONG_RUN, PLAIN, SHARE, WAYS, Layer, Model, Product, State, Way, Whole, build, preferred, run_of, threads_measured, way_names, ways_here,
)
from fjotur.engines.whole.shifts import GATED, MATRIX, NORMED_AS

TOP, LOGIT, SCORE = 2**15 - 1, 12, 10


def digest(whole):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(whole).astype(np.int32)).tobytes()).hexdigest()[:12]


SHORT = [151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 3838, 374, 264, 30863, 30, 151645, 198, 151644, 77091, 198]


NOTED = ["x_attn", "q", "q turned", "mixed", "stream after attention", "x_mlp", "inner", "stream"]
NOTED_OF_A_MIXTURE = NOTED[:6] + ["routed", "mixture", "stream"]  # a layer whose feed-forward step is a mixture of experts
# a layer whose feed-forward step is a dense step beside a mixture: the dense step's inner values, what the router reads, every
# expert's score, what the experts read, what they made added up, and what each half made once normalised
NOTED_BESIDE = NOTED[:6] + ["inner", "asked", "routed", "x_experts", "mixture", "beside, dense", "beside, experts", "stream"]
NOTED_BY_A_MATRIX = ["x_attn", "q", "k", "value", "written", "keeps", "read", "z", "mixed", "stream after attention", "x_mlp"]  # what a layer that keeps a matrix notes before its feed-forward step


def noted(mine, width, inner, experts=0, across=None, gated=False, matrices=None, stream=None, beside=False):
    """One position's notes for one layer, by the names the reference gives them. ``experts``: of a layer that is
    a mixture of so many (every expert's score, then what the chosen ones made, added up). ``across``: the
    heads' widths together (the model's width, if not said): what a position's queries and what its mixing
    gives take. ``gated``: a layer of attention with a gate notes the gate as well, last. ``matrices``: of a layer
    that keeps a matrix, its heads of keys, heads of values, a key's width and a value's. ``stream``: what a
    position's stream takes (the model's width, if not said; several streams side by side take more). ``beside``:
    the experts are beside a dense step (``NOTED_BESIDE``)."""
    across, stream = width if across is None else across, width if stream is None else stream
    names, sizes = NOTED[:6], [width, across, across, across, stream, width]
    if matrices:
        key_heads, heads, key_wide, wide = matrices
        keys, values = key_heads * key_wide, heads * wide
        names, sizes = NOTED_BY_A_MATRIX, [width, keys, keys, values, heads, heads, values, values, values, stream, width]
    starts = [sum(sizes[:n]) for n in range(len(sizes) + 1)]
    parts = dict(zip(names, (mine[starts[n]:starts[n + 1]] for n in range(len(sizes)))))
    at, end = starts[-1], len(mine) - (across if gated else 0)
    if beside:
        for name, size in zip(NOTED_BESIDE[6:-1], (inner, width, experts, width, width, width, width)):
            parts[name], at = mine[at:at + size], at + size
        parts["stream"] = mine[at:end]
    elif experts:
        parts["routed"], parts["mixture"], parts["stream"] = mine[at:at + experts], mine[at + experts:at + experts + width], mine[at + experts + width:end]
    else:
        parts["inner"], parts["stream"] = mine[at:at + inner], mine[at + inner:end]
    if gated:
        parts["let"] = mine[end:]
    return parts


def checked(model, arrays, reference, short, long, threads=(1, 6), written=8):
    """The engine set against the plain reference (``integer_spec.Reference`` of the same arrays), every way the
    engine is used: ``short`` read a token at a time and in one call, with every step of every layer; ``long``
    (300 tokens at least) for scores far in, for calls of every size, and for what is remembered; products on their
    own of the largest values there can be; what must be refused; tokens written. For each count in ``threads``.
    Gives a list of (what was compared, whether every whole number was the same)."""
    import torch
    found = []
    width, inner = model.width, model.inner
    reference.seen = []
    with torch.no_grad():
        want_scores = reference.forward(short, at=list(range(len(short)))).numpy()
    want = {what: value.numpy() for what, value in reference.seen}
    reference.seen = None
    with torch.no_grad():
        far = reference.forward(long[:300], at=[150, 299]).numpy()

    starts = [sum(model.noted[:layer]) for layer in range(model.layers + 1)]  # where each layer's notes start, of a position's
    each = starts[-1]

    mixes = [of.kind for of in model.shifts.layers]  # what mixes each layer's positions
    beside = getattr(model, "beside", False)  # the experts are beside a dense step
    matrices = model.matrices[:4]  # where layers keep a matrix: heads of keys, heads of values, a key's width and a value's

    def steps_wrong(position, layer, mine):
        """Which of a layer's notes at a position differ from the reference's."""
        gated, kept = model.shifts.layers[layer].lets, mixes[layer] == MATRIX  # (with a gate: its sums are noted last)
        parts = noted(mine, width, inner, model.experts, model.at[layer].across, gated, matrices if kept else None, model.stream_width, beside)
        after = (NOTED_BESIDE if beside else NOTED_OF_A_MIXTURE if model.experts else NOTED)[6:]

        def theirs(name):
            value = want[f"{layer} {name}"]
            if not kept:  # (it keeps some of these by head, then position)
                return value[:, position].reshape(-1) if value.ndim == 3 else value[position]
            if name in "qk":  # a head of keys serves several heads of values, and the reference notes it once for each of those
                return value[position, ::matrices[1] // matrices[0]].reshape(-1)
            return value[position].reshape(-1)

        names = (NOTED_BY_A_MATRIX if kept else NOTED[:6]) + after + (["let"] if gated else [])
        return [(position, layer, name) for name in names if not np.array_equal(parts[name], theirs(name))]

    def matrices_wrong():
        """Which layers' matrices, shares and coarseness, as the text read leaves them, differ from the reference's."""
        return [("after the text", layer, name) for layer in range(model.layers) if mixes[layer] == MATRIX
                for name, mine in zip(("kept", "share", "coarser"), model.own.layer(layer))
                if not np.array_equal(mine.transpose(0, 2, 1) if name == "kept" else mine, want[f"{layer} {name}"])]  # (the core keeps a matrix a value's column after another)

    for count in threads:  # the products are handed out differently; the whole numbers must not care
        model.use(count)
        model.rewind()
        wrong = []
        for position, token in enumerate(short):
            seen = np.zeros(each, dtype=np.int64)
            model.step(token, seen)
            for layer in range(model.layers):
                wrong += steps_wrong(position, layer, seen[starts[layer]:starts[layer + 1]])
            if not np.array_equal(model.scores, want_scores[position]):
                wrong.append((position, "scores"))
        wrong += matrices_wrong()
        found.append((f"against the reference, on {count} thread(s), every step over {len(short)} tokens read one at a time" + (f": the first DIFFERENT at {wrong[0]}" if wrong else ""), not wrong))
        model.rewind()
        same = []
        for position, token in enumerate(long[:300]):
            model.step(token)
            if position in (150, 299):
                same.append(np.array_equal(model.scores, far[len(same)]))
        found.append((f"against the reference, on {count} thread(s), the scores after 151 and after 300 tokens of another text", all(same)))
    # values no text brings: the largest there can be, of one sign and of the signs that mix to the largest, in every count of positions
    wrong = []
    generator = np.random.default_rng(5)
    after = int(arrays["made_mlp.f"][0]) if model.shifts.normed_back else int(arrays["resid.f"][2])  # (the grid a layer's last product sums onto)
    # a product of attention and the one that ends a layer; in a mixture, the last expert's, and the router
    asked = "q_sum.f" if model.shifts.layers[0].kind in (GATED, *NORMED_AS) else "q.f"  # (a query brought to length one is summed onto a grid of its own, before its gains)
    alone = [("q", None, "g_attn", int(arrays[asked][0]))]
    if beside:  # the dense step's last product and the last expert's (the router's sums are not a product of 16-bit values: ``routed_alone``)
        alone += [("down", None, "down_in", after), ("down", model.experts - 1, "down_in", after)]
    else:
        alone += [("down", model.experts - 1, "down_in", after + FINER), ("route", None, "g_mlp", int(arrays["route.f"][0]))] if model.experts else [("down", None, "down_in", after)]
    if getattr(model, "shared", False):  # the expert every position goes through, and the row it is counted by
        alone += [("down", "shared", "shared_down_in", after + FINER), ("share", None, "g_mlp", SHARE)]
    for short_name, expert, f_in, f_out in alone:
        of = "0" if expert is None else f"0.{expert}" if expert == "shared" else f"0.e{expert}"
        cols = reference.w[f"{of}.{short_name}.w"].shape[1]  # (a matrix kept in runs has no such array: the reference multiplies it out)
        signs = arrays["mix.signs"][:cols].astype(np.int64) if "mix.signs" in arrays else np.ones(cols, dtype=np.int64)
        kinds = {"the largest": np.full(cols, 32767), "the largest, signed so that they add up": 32767 * signs,
                 "the largest and the least in turn": np.where(np.arange(cols) % 2, -32767, 32767), "any": None}
        for kind, row in kinds.items():
            for positions in (1, 7, 12, 17, 64):
                x = generator.integers(-32767, 32768, size=(positions, cols)) if row is None else np.tile(row, (positions, 1))
                x[0, :: 3] = 0  # one position unlike the others
                for count in threads:
                    model.use(count)
                    with torch.no_grad():
                        if short_name == "down" and model.shifts.inner:
                            # its input is on a grid of each position's own: the sums come as they are, and are rounded
                            # once where they join the stream (every step of a text is set against that)
                            theirs = reference.sum_of(torch.from_numpy(x), f"{of}.down.w").numpy()
                        else:
                            theirs = reference.product(torch.from_numpy(x), of, short_name, int(arrays[f_in + ".f"][0]), f_out, None).numpy()
                    if not np.array_equal(model.sums_alone(0, short_name, x, expert), theirs):
                        wrong.append((of, short_name, kind, positions, count))
    found.append(("against the reference, products on their own of the largest values there can be" + (f": the first DIFFERENT at {wrong[0]}" if wrong else ""), not wrong))
    # many at once: every step against the reference, then against reading one at a time
    for count in threads:
        model.use(count)
        model.rewind()
        seen = np.zeros(len(short) * each, dtype=np.int64)
        _, rows = model.read(short, wanted=len(short), scores=True, seen=seen)
        wrong = []
        for position in range(len(short)):
            for layer in range(model.layers):
                wrong += steps_wrong(position, layer, seen[position * each + starts[layer]:position * each + starts[layer + 1]])
            if not np.array_equal(rows[position], want_scores[position]):
                wrong.append((position, "scores"))
        wrong += matrices_wrong()
        found.append((f"against the reference, on {count} thread(s), every step over {len(short)} tokens read in one call" + (f": the first DIFFERENT at {wrong[0]}" if wrong else ""), not wrong))
        model.rewind()
        _, rows = model.read(long[:300], wanted=150, scores=True)
        found.append((f"against the reference, on {count} thread(s), the scores after 151 and after 300 tokens of another text read in one call",
                      np.array_equal(rows[0], far[0]) and np.array_equal(rows[149], far[1])))
    # the same text read one at a time and in calls of every size: what is remembered, and every position's scores
    block_was = model.model.block
    for count in threads:
        model.use(count)
        model.rewind()
        one = np.stack([(model.step(token), model.scores.copy())[1] for token in long[:120]])
        remembered = model.remembered()
        wrong = []
        for way in ([1, 2, 3, 5, 7, 102], [120], [4] * 30, [10, 110], [119, 1], [64, 56]):
            for block in (0, 3, 8):
                model.model.block = block
                model.rewind()
                for token in long[:9]:
                    model.step(token)  # something left behind that the rewind must make no difference to
                model.rewind()
                got, at = [], 0
                for size in way:
                    if way == [10, 110] and at == 0:
                        got += [(model.step(token), model.scores.copy())[1] for token in long[:10]]  # some by the step, the rest at once
                    else:
                        got += list(model.read(long[at:at + size], wanted=size, scores=True)[1])
                    at += size
                if not (np.array_equal(np.stack(got), one) and all(np.array_equal(mine, kept) for mine, kept in zip(model.remembered(), remembered, strict=True))):
                    wrong.append((way, block))
        model.model.block = block_was
        found.append((f"against reading one at a time, on {count} thread(s): 120 tokens read in calls of 1, 2, 3, 5, 7 and 102, of 120, of 4, after 10 by the step, "
                      f"of 119 and 1, of 64 and 56, positions taken all at once and 3 and 8 at a time; what every layer remembers and every position's scores"
                      + (f": DIFFERENT for {wrong}" if wrong else ""), not wrong))
    model.rewind()
    refused = 0
    for bad in ([1] * (model.state.room + 1), [1, -1], [1, model.vocab]):
        try:
            model.read(bad)
        except ValueError:
            refused += model.state.read == 0
    found.append(("more tokens than there is room for, and tokens that are not tokens: refused, nothing read", refused == 3))
    # reading on: the choice at each place against the reference reading the whole text at once
    model.use(1)
    tokens, model_tokens = list(short), []
    for _ in range(written):
        with torch.no_grad():
            tokens.append(int(reference.forward(tokens).argmax()))
    model.rewind()
    for token in short:
        best = model.step(token)
    for token in tokens[len(short):]:
        model_tokens.append(best)
        best = model.step(token)
    found.append((f"{written} tokens written by the reference (which reads everything again each time), and by this", model_tokens == tokens[len(short):]))
    model.rewind()
    return found


def load_here():
    """This machine's load average, where the system tells it (Windows does not)."""
    return os.getloadavg()[0] if hasattr(os, "getloadavg") else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=pathlib.Path, required=True)
    parser.add_argument("--check", action="store_true", help="set every step against the plain reference (needs torch)")
    parser.add_argument("--threads", type=int, default=0, help="threads, for one position and for many alike; 0: as many as timing them here finds best for each")
    parser.add_argument("--write", type=int, default=24, help="tokens written after the prompt")
    parser.add_argument("--read", type=int, default=300, help="tokens of the text read many at a time")
    parser.add_argument("--way", default="preferred", help="how products are done in a call of many positions: one of the ways' names, 'own' for this program's own sums, "
                                                           "or the first that can be used here and suits the model (the library's ways cost four times the weights' room more)")
    parser.add_argument("--spin", type=int, default=200, help="the threads work is handed out to look for more for this many microseconds before sleeping")
    parser.add_argument("--queue", action="store_true", help="hand work out through the system's queue instead of threads of our own (slower: for comparing)")
    parser.add_argument("--no-pairs", action="store_true", help="with 8-bit values: do not sum two rows against two positions at a time")
    parser.add_argument("--plain", action="store_true", help="do not use the processor's sums of 8-bit numbers sixteen at a time")
    parser.add_argument("--least", type=int, nargs="*", default=[400000, 2000000], help="products of fewer weights than this stay on one thread; each value given is timed")
    args = parser.parse_args()
    arrays = dict(np.load(args.model))
    lib = build()
    run = run_of(arrays)
    here = ways_here(lib, run)
    suited = [(way, handle) for way, handle in here if way.suits(run)]
    if args.way == "preferred":
        chosen = suited[0] if suited else (None, None)
    elif args.way == "own":
        chosen = (None, None)
    else:
        chosen = next(((way, handle) for way, handle in here if way.name == args.way), None)
        if chosen is None:
            raise SystemExit(f"no way named {args.way!r} that this build, this processor and this model can use; there are: {[way.name for way, _ in here]}")
    print(f"machine: {platform.system()} {platform.machine()}, {os.cpu_count()} processors, load average {load_here():.1f}")
    most = max(os.cpu_count(), args.threads)
    pool = None
    if not args.queue:  # as many threads as any count tried below asks for; a hand-out uses as many as it has parts
        pool = lib.pool_new(most, args.spin)
    print("work is handed out to " + ("the system's queue" if pool is None else f"threads of our own, which look for more for {args.spin} microseconds before sleeping"))
    width, inner = int(arrays["shape"][1]), len(arrays["0.e0.gate.f" if "moe" in arrays else "0.gate.f"])  # a mixture's: an expert's inner size
    short = [token % len(arrays["embed.f"]) for token in SHORT]  # the prompt is one model's tokens: for a model of fewer, as many numbers within its own

    def load(way, handle, from_=None):
        model = Whole(arrays, lib, 1, way=way, handle=handle, from_=from_, pool=pool)
        model.model.dot8 = 0 if args.plain else 1
        if args.no_pairs:
            model.model.pairs = 0
        return model

    def check(model):
        import torch  # noqa: F401
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
        import integer_spec
        long = [(7919 * n + 13) % min(150000, len(arrays["embed.f"])) for n in range(300)]
        results = checked(model, arrays, integer_spec.Reference(arrays), short, long)
        for what, same in results:
            print(f"{what}: {'the same whole numbers' if same else 'DIFFERENT'}")
        return all(same for _, same in results)

    # every way from one position on, so that squares not filled and calls of every size go through it
    for way, handle in ([(None, None)] + suited) if args.check else []:
        model = load(way, handle, from_=1)
        print(f"\n-- {model.went()} --")
        model.tally()
        if not check(model):
            raise SystemExit("the engine and the reference DIFFER")
        done = model.tally()
        used = {name: count for name, count in done.items() if count}
        assert set(used) == set(model.goes.values()), f"the products did not go the ways the model was loaded with: {used} against {sorted(set(model.goes.values()))}"
        print("products done, by way: " + ", ".join(f"{name} {count}" for name, count in used.items()))
        del model

    model = load(*chosen)
    print("\n" + model.went())
    print(f"the sums take 8-bit values, scaled per run of {run} columns" + (f", mixed in blocks of {model.model.mix} first" if model.model.mix else "") +
          ("" if model.model.pairs else "; not two rows against two positions at a time"))
    print("this program's own sums: " + ("plain" if args.plain else "8-bit numbers sixteen at a time where the processor can (the plain way otherwise)"))
    if args.threads:
        one = several = args.threads
        print(f"threads: {one}, as asked")
    else:
        counts = sorted({n for n in (2, 4, 6, 8, 10, 12, os.cpu_count()) if n <= os.cpu_count()})
        one, several, timed_one, timed_several = threads_measured(model, counts)
        print(f"threads, timed here (load average {load_here():.1f}): {one} for one position, {several} for many; ms a token by count: " +
              ", ".join(f"{n}: {t * 1000:.2f}" for n, t in timed_one.items()) + "; ms for 16 guesses checked and 200 tokens read, together: " + ", ".join(f"{n}: {t * 1000:.0f}" for n, t in timed_several.items()))

    def write(threads, count, least):
        model.use(threads)
        model.model.least = least
        model.rewind()
        for token in short:
            best = model.step(token)
        tokens, took, last = [], [], None
        for _ in range(count):
            tokens.append(best)
            began = time.perf_counter()
            best = model.step(best)
            took.append((time.perf_counter() - began) * 1000)
        return tokens, took, digest(model.scores)

    for parts in (2, 6):
        began = time.perf_counter()
        lib.hand_out_nothing(ctypes.byref(model.model), parts, 1000)
        print(f"handing nothing out to {parts} threads, 1000 times: {(time.perf_counter() - began) * 1000:.1f} microseconds each")
    tried = [args.threads] if args.threads else [1, 2, 4, 6, 8, 10, os.cpu_count()]
    tried = [n for n in tried if n <= most]
    written = scores = None
    for least in args.least:
        print(f"\nwriting {args.write} tokens after a prompt of {len(short)}, ms a token (fastest, middle, slowest); products under {least} weights stay on one thread:")
        for threads in dict.fromkeys(tried):
            write(threads, 4, least)
            tokens, took, after = write(threads, args.write, least)
            took = sorted(took)
            assert written in (None, tokens) and scores in (None, after), "what was written, or the scores after it, changed with the number of threads"
            written, scores = tokens, after
            print(f"  {threads:>2} threads: {took[0]:.2f}  {took[len(took) // 2]:.2f}  {took[-1]:.2f}")
    spent = np.zeros(7)
    for threads in (1, one):
        write(threads, 4, 400000)
        spent[:] = 0
        model.model.spent = spent.ctypes.data
        write(threads, args.write, 400000)
        model.model.spent = None
        each = spent * 1000 / (len(short) + args.write)  # the prompt was read through the same steps
        rest = each[6] - each[:6].sum()
        print(f"where a token's time goes on {threads} thread(s), ms: q and o {each[0]:.2f}, k and v {each[1]:.2f}, gate and up {each[2]:.2f}, down {each[3]:.2f}, "
              f"scores {each[4]:.2f}, attention {each[5]:.2f}, the rest {rest:.2f}; the step {each[6]:.2f}")
    model.use(1)
    model.rewind()
    began = time.perf_counter()
    for token in short:
        model.step(token)
    print(f"reading the prompt's {len(short)} tokens one at a time, one thread: {(time.perf_counter() - began) * 1000 / len(short):.2f} ms a token")
    # many at once: a prompt (scores after its last token only), and guesses to be checked (the best token after each)
    text = [(7919 * n + 13) % min(150000, len(arrays["embed.f"])) for n in range(args.read)]

    def fastest(run, times=3):
        took = []
        for _ in range(times):
            model.rewind()
            began = time.perf_counter()
            run()
            took.append((time.perf_counter() - began) * 1000)
        return min(took)

    def in_calls(size):
        for at in range(0, len(text), size):
            model.read(text[at:at + size], wanted=1 if at + size >= len(text) else 0)

    def of_block(block):
        model.model.block = block
        return fastest(lambda: in_calls(len(text)))

    model.model.least = 400000
    digests = []
    for way, handle in dict.fromkeys([chosen, (None, None)] + suited):  # the chosen way first, in the model already loaded
        if (way, handle) != chosen:
            model = load(way, handle)
        print(f"\n[{model.went()}] reading {len(text)} tokens, scores after the last one only, ms for all of them (fastest of 3), by how many are read in a call:")
        sizes = [n for n in (1, 4, 16, 64) if n < len(text)] + [len(text)]
        print("  threads  " + "".join(f"{size:>9}" for size in sizes))
        for threads in dict.fromkeys([1, 6, several] if not args.threads else [1, args.threads]):
            model.use(threads)
            print(f"  {threads:>7}  " + "".join(f"{fastest(lambda: in_calls(size), 1 if size < 16 and threads == 1 else 3):>9.0f}" for size in sizes))
        model.use(one, several)
        print(f"the same in one call on {several} threads, positions taken against all the rows so many at a time:  " +
              "  ".join(f"{block or 'all'}: {of_block(block):.0f}" for block in (4, 8, 16, 64, 0)))
        model.model.block = BLOCK
        for threads in (1, several):
            model.use(threads)
            spent[:] = 0
            model.rewind()
            model.model.spent = spent.ctypes.data
            in_calls(len(text))
            model.model.spent = None
            each = spent * 1000
            print(f"where the time of one call goes on {threads} thread(s), ms: q and o {each[0]:.0f}, k and v {each[1]:.0f}, gate and up {each[2]:.0f}, down {each[3]:.0f}, "
                  f"scores {each[4]:.0f}, attention {each[5]:.0f}, the rest {each[6] - each[:6].sum():.0f}; the call {each[6]:.0f}")
        model.use(one, several)
        for guesses in (4, 8, 16):
            took = []
            for _ in range(5):
                model.rewind()
                model.read(text[:-guesses], wanted=0)
                began = time.perf_counter()
                model.read(text[-guesses:], wanted=guesses)
                took.append((time.perf_counter() - began) * 1000)
            print(f"checking {guesses} guesses after {len(text) - guesses} tokens (the best token after each), {several} threads: {min(took):.1f} ms, {min(took) / guesses:.2f} a guess")
        model.rewind()
        chosen_tokens, rows = model.read(text, wanted=len(text), scores=True)
        digests.append((hashlib.sha256(str(chosen_tokens).encode()).hexdigest()[:12], digest(rows)))
        if not digests[1:]:
            model.rewind()
            for token in short + written:
                model.step(token)
            last = digest(model.scores)
            # the same text in calls on both sides of where the way takes over: the own sums and the way in one job
            model.rewind()
            tokens, rows, at = [], [], 0
            for size in (1, 2, 3, 5, 7, 30, len(text)):
                best, some = model.read(text[at:at + size], wanted=len(text[at:at + size]), scores=True)
                tokens, rows, at = tokens + best, rows + list(some), at + size
            digests.append((hashlib.sha256(str(tokens).encode()).hexdigest()[:12], digest(np.stack(rows))))
    assert len(set(digests)) == 1, "the ways of doing products, or the sizes of the calls, gave different numbers"
    print("\n== for comparing machines ==")
    print(f"the best token after each of {len(text)} read in one call | {digests[0][0]}   every position's scores | {digests[0][1]}")
    print(f"written | {hashlib.sha256(str(short + written).encode()).hexdigest()[:12]}   scores after the last token | {last}")

if __name__ == "__main__":
    main()
