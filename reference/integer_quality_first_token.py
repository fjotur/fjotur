"""Whether the whole-number model leans, where an answer begins, toward some tokens more than floating point does.

    python reference/integer_quality_first_token.py --tasks FILE --model FILE.npz --gguf FILE [FILE ...] --config FILE --out FILE.npz
    python reference/integer_quality_first_token.py --read FILE.npz --tasks FILE [--dealings N]

The answers check (``integer_quality_answers.py``) found the two as often right, and found the whole numbers
oftener answering a multiple-choice question with its letter at once where floating point began with some words
first: in both models tried, by counts either could be chance. This asks the scores themselves. For each question
both models read the same prompt, and at its last position (where the answer's first token is chosen) each one's
scores are kept as chances: its ``KEPT`` likeliest tokens, the chance it gives each of the other's likeliest, and
the chance it gives each of the four letters, likely or not. A
count of first tokens says which side of a near tie a model fell; the chances say how far each stood from it, on
every question, tie or not.

What is said of them (``--read``): for each question, how much likelier a letter is than anything else to begin
the answer (the log of the odds, among the tokens either model thinks likely), in each model, and the difference of
the two: above 0 where the whole numbers lean to the letter more. Its mean over the questions, how many are above
0, and how often a split that uneven comes by chance; the same for the questions floating point itself is unsure
of; and, question by question, how much likelier the whole numbers make the letters than they make words, and the
marks than words (each kind's tokens weighed by floating point's chance of them: a difference within a question,
so that what making one kind likelier takes from all the others does not count).

A token is only known in both models where one of them thinks it likely, and a token that is among one model's
likeliest by a little is, for that alone, oftener lower in the other: so the letters, known on every question, are
not fairly set beside tokens known on a few. Three things are said that do not rest on such a comparison: the
chance itself that the answer begins with a letter, in each model; the four letters beside the few other tokens
that are among the likeliest on nearly every question (``OFTEN``), together and one by one; and the letters
beside the other tokens among one model's ``NEAR`` likeliest alone, taken once by floating point's and once by
the whole numbers' (among the whole numbers' likeliest are tokens that are there for having been raised, beside
which a letter that was there anyway looks the less raised: the second is the harsher of the two). The same are
said for the third of the questions where the two models' scores are closest, the third where they are furthest
apart, and the third between. How far apart they are on a question is taken over floating point's ``APART``
likeliest with the letters and those nearly-always-there tokens left out: taken over tokens that include them, a
question where the letters moved away from the rest counts as far apart for that alone, and the lean seems to
grow with a distance it is itself part of.

``--dealings N`` asks whether scores that differed as much, but no matter which token, would lean as far: on each
question what the whole numbers moved each token by is dealt out again among tokens floating point thinks about
as likely (runs of ``RUN`` in its order), N times, and the real lean is set beside the dealt ones. (The letters
and their neighbours are not quite alike, as said above: it is a second witness, not the first.)
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

KEPT = 64  # the likeliest tokens of each model kept for a question
NEAR = 10  # of them, the ones a question's odds are taken among (of either model)
OFTEN = 0.9  # a token among either model's likeliest on this share of the questions is nearly always there
APART = 30  # how far apart the two models are on a question: over so many of floating point's likeliest (some left out)
RUN = 8  # dealing out again: among so many tokens next to each other in floating point's order
LETTERS = ("A", "B", "C", "D")


def chances(row) -> np.ndarray:
    """A position's scores as the logs of chances (64-bit): each less the log of the sum of all their exponentials."""
    row = np.asarray(row, dtype=np.float64)
    high = row.max()
    return row - (high + math.log(np.exp(row - high).sum()))


def likeliest(logs, kept: int = KEPT) -> np.ndarray:
    """The ``kept`` likeliest tokens of a position, the likeliest first (of equals the lower number first)."""
    order = np.lexsort((np.arange(len(logs)), -logs))
    return order[:kept]


def kind_of(piece: str | None) -> str:
    """What an answer that begins with this token begins with: its letter, a mark of emphasis or of a heading
    (after which the letter may come), or words. (A token whose spelling was not kept, one that is not plain
    letters and marks of the first hundred and twenty-eight, is words.)"""
    said = (piece or "").strip()
    if said in LETTERS:
        return "letter"
    if said and all(mark in "*#(`[" for mark in said):
        return "mark"
    return "words"


def the_letters(pieces) -> list[int]:
    """The tokens that are the four letters by themselves."""
    return [pieces.index(letter) for letter in LETTERS]


def lean(tokens, logs, pieces) -> float:
    """How much likelier a letter is than anything else to begin the answer, among ``tokens`` (their chances'
    logs in ``logs``): the log of the odds. (No letter among them, or nothing else: minus or plus infinity.)"""
    of = {"letter": -math.inf, "other": -math.inf}
    for token, log in zip(tokens, logs):
        which = "letter" if kind_of(pieces[token]) == "letter" else "other"
        of[which] = np.logaddexp(of[which], log)
    return float(of["letter"] - of["other"])


def two_sided(above: int, below: int) -> float:
    """How often a split at least this uneven comes by chance where either side is as likely."""
    n, few = above + below, min(above, below)
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(few + 1)) / 2**n) if n else 1.0


def known(kept, q: int, letters, upto: int | None = None) -> dict:
    """token -> (floating point's log, the whole numbers' log) on question ``q``: the four letters, and the
    ``upto`` likeliest of either model (all that were kept, by default)."""
    both = {token: (float(kept["float_letters"][q][at]), float(kept["whole_letters"][q][at])) for at, token in enumerate(letters)}
    for at in range(len(kept["float_top"][q]) if upto is None else upto):
        both[int(kept["float_top"][q][at])] = (float(kept["float_logs"][q][at]), float(kept["whole_at_float_top"][q][at]))
        both[int(kept["whole_top"][q][at])] = (float(kept["float_at_whole_top"][q][at]), float(kept["whole_logs"][q][at]))
    return both


def said(pairs) -> dict:
    """Of pairs (floating point's, the whole numbers'): the second less the first, over the questions."""
    moved = [whole - floating for floating, whole in pairs if math.isfinite(floating) and math.isfinite(whole)]
    if not moved:
        return {"questions": 0}
    above, below = sum(d > 0 for d in moved), sum(d < 0 for d in moved)
    ordered, deviation = sorted(moved), float(np.std(moved, ddof=1)) if len(moved) > 1 else 0.0
    return {"questions": len(moved), "mean": float(np.mean(moved)), "its_standard_error": deviation / math.sqrt(len(moved)),
            "middle": ordered[len(ordered) // 2], "above_0": above, "below_0": below, "a_split_so_uneven_by_chance": two_sided(above, below)}


def read(kept, pieces) -> dict:
    """What the kept chances say (see the top). ``kept``: for each model its likeliest tokens of every question
    and their chances' logs, the chance it gives each of the other's likeliest, and the chance it gives each letter."""
    leans, beside_words, firsts, letters = [], {"letter": [], "mark": []}, {}, the_letters(pieces)
    questions = range(len(kept["whole_top"]))
    all_known = [known(kept, q, letters) for q in questions]
    seen = {}
    for both in all_known:
        for token in both:
            seen[token] = seen.get(token, 0) + 1
    often = sorted((token for token, times in seen.items() if times >= OFTEN * len(all_known) and kind_of(pieces[token]) != "letter"), key=lambda token: -seen[token])
    begins, beside_often, beside_each, beside_floats, beside_wholes, apart, same_letter = [], [], {token: [] for token in often}, [], [], [], 0
    for q in questions:
        near = known(kept, q, letters, NEAR)
        tokens = sorted(near)
        of_float, of_whole = lean(tokens, [near[t][0] for t in tokens], pieces), lean(tokens, [near[t][1] for t in tokens], pieces)
        leans.append((of_float, of_whole))
        by_kind = {}  # how much likelier the whole numbers make each kind's tokens here, weighed by how likely floating point thinks each
        for token in tokens:
            weight, moved = math.exp(near[token][0]), near[token][1] - near[token][0]
            total = by_kind.setdefault(kind_of(pieces[token]), [0.0, 0.0])
            total[0], total[1] = total[0] + weight, total[1] + weight * moved
        for kind, others in beside_words.items():
            if kind in by_kind and "words" in by_kind:
                others.append((by_kind["words"][1] / by_kind["words"][0], by_kind[kind][1] / by_kind[kind][0]))
        first = (kind_of(pieces[int(kept["float_top"][q][0])]), kind_of(pieces[int(kept["whole_top"][q][0])]))
        firsts[first] = firsts.get(first, 0) + 1
        # what rests on no comparison of tokens known by different rules
        both = all_known[q]
        with_a_letter = [token for token in both if kind_of(pieces[token]) == "letter"]
        begins.append((sum(math.exp(both[t][0]) for t in with_a_letter), sum(math.exp(both[t][1]) for t in with_a_letter)))
        moved = {token: whole - floating for token, (floating, whole) in both.items()}
        there = [token for token in often if token in both]
        beside_often.append((float(np.mean([moved[t] for t in there])), float(np.mean([moved[t] for t in letters]))) if there else (math.nan, math.nan))
        for token in there:
            beside_each[token].append((moved[token], float(np.mean([moved[t] for t in letters]))))
        for top, beside in ((kept["float_top"][q], beside_floats), (kept["whole_top"][q], beside_wholes)):
            among = [int(token) for token in top[:NEAR]]
            theirs, others = [moved[t] for t in among if t in letters], [moved[t] for t in among if t not in letters]
            beside.append((float(np.mean(others)), float(np.mean(theirs))) if theirs and others else (math.nan, math.nan))
        others = [at for at, token in enumerate(kept["float_top"][q][:APART]) if int(token) not in beside_each and kind_of(pieces[int(token)]) != "letter"]
        apart.append(float(np.std([float(kept["whole_at_float_top"][q][at]) - float(kept["float_logs"][q][at]) for at in others])) if len(others) > 1 else math.nan)
        same_letter += int(np.argmax(kept["float_letters"][q])) == int(np.argmax(kept["whole_letters"][q]))

    def the_three(of) -> dict:
        return {"the lean to a letter": said([leans[q] for q in of]), "the chance that a letter begins the answer": said([begins[q] for q in of]),
                "the letters less the tokens nearly always there": said([beside_often[q] for q in of])}

    by_apart = sorted((q for q in questions if math.isfinite(apart[q])), key=lambda q: apart[q])
    third = len(by_apart) // 3
    thirds = {name: {"how far apart on average": float(np.mean([apart[q] for q in of])), **the_three(of)}
              for name, of in (("closest", by_apart[:third]), ("between", by_apart[third:len(by_apart) - third]), ("furthest", by_apart[len(by_apart) - third:])) if of}
    return {"the whole numbers' lean to a letter less floating point's": said(leans),
            "the same where floating point is unsure (its own lean within 1 either way)": said([pair for pair in leans if abs(pair[0]) < 1]),
            "the same where floating point is sure of a letter (its lean above 3)": said([pair for pair in leans if pair[0] > 3]),
            "the same where floating point is sure of something else (its lean under -3)": said([pair for pair in leans if pair[0] < -3]),
            "how much likelier the whole numbers make letters than words (logs, within a question)": said(beside_words["letter"]),
            "how much likelier the whole numbers make marks than words (logs, within a question)": said(beside_words["mark"]),
            "the likeliest first token, floating point's kind then the whole numbers'": {f"{a} then {b}": n for (a, b), n in sorted(firsts.items())},
            "the chance that a letter begins the answer": {"floating point": float(np.mean([f for f, _ in begins])), "the whole numbers": float(np.mean([w for _, w in begins])), **said(begins)},
            "the tokens nearly always among the likeliest, the letters aside": [pieces[token] for token in often],
            "how much likelier the whole numbers make the four letters than those (logs, within a question)": said(beside_often),
            "the same than each of those": {pieces[token]: said(beside_each[token]) for token in often},
            "the same beside the other tokens among floating point's likeliest alone": said(beside_floats),
            "the same beside the other tokens among the whole numbers' likeliest alone": said(beside_wholes),
            "by how far apart the two models' scores are on a question (over floating point's likeliest, those and the letters left out), in thirds": thirds,
            "the likeliest of the four letters is the same in both": same_letter}


def dealt(kept, pieces, times: int, seed: int = 0) -> dict:
    """Whether scores as far apart, no matter on which token, lean as far (see the top): the real lean and the real
    difference in a letter's chance, beside those of ``times`` dealings."""
    letters, made, questions = the_letters(pieces), np.random.default_rng(seed), []
    for q in range(len(kept["whole_top"])):
        both = known(kept, q, letters)
        tokens = sorted(both, key=lambda token: (-both[token][0], token))
        floating = np.array([both[t][0] for t in tokens])
        questions.append((floating - np.logaddexp.reduce(floating), np.array([both[t][1] - both[t][0] for t in tokens]),
                          np.array([kind_of(pieces[t]) == "letter" for t in tokens]), np.array([t in letters for t in tokens])))

    def leaning(moves) -> tuple[float, float]:
        leans, begins = [], []
        for (floating, _, with_a_letter, a_letter), moved in zip(questions, moves):
            whole = floating + moved
            whole = whole - np.logaddexp.reduce(whole)
            near = a_letter.copy()
            near[np.argsort(-floating, kind="stable")[:NEAR]] = near[np.argsort(-whole, kind="stable")[:NEAR]] = True
            ins, outs = near & with_a_letter, near & ~with_a_letter
            if ins.any() and outs.any():
                leans.append(np.logaddexp.reduce(whole[ins]) - np.logaddexp.reduce(whole[outs]) - np.logaddexp.reduce(floating[ins]) + np.logaddexp.reduce(floating[outs]))
            begins.append(np.exp(whole[with_a_letter]).sum() - np.exp(floating[with_a_letter]).sum())
        return float(np.mean(leans)), float(np.mean(begins))

    real, again = leaning([moved for _, moved, _, _ in questions]), []
    for _ in range(times):
        moves = []
        for _, moved, _, _ in questions:
            moved = moved.copy()
            for start in range(0, len(moved), RUN):
                moved[start:start + RUN] = made.permutation(moved[start:start + RUN])
            moves.append(moved)
        again.append(leaning(moves))
    again = np.array(again)
    return {name: {"real": real[at], "dealt_mean": float(again[:, at].mean()), "dealt_2.5_to_97.5_in_100": [float(np.percentile(again[:, at], 2.5)), float(np.percentile(again[:, at], 97.5))],
                   "dealings_as_far_from_their_mean": int((np.abs(again[:, at] - again[:, at].mean()) >= abs(real[at] - again[:, at].mean())).sum()), "dealings": times}
            for at, name in enumerate(("the lean to a letter", "the chance that a letter begins the answer"))}


def measure(args) -> None:
    import torch

    import gguf
    import integer_model as before
    import memory_watch
    from fjotur.contract import ChunkRef
    from fjotur.engines.whole.engine import WholeEngine
    from fjotur.engines.whole.forward import Processor
    from integer_quality_answers import together

    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    prompts = tasks["questions"]["tokens"][:args.count]
    if args.stop_below_gib is not None:
        memory_watch.watch(args.stop_below_gib, str(args.out) + ".memory.trace.log")
    engine, ref = WholeEngine(lambda weights: args.model, Processor(tuple(int(n) for n in args.threads.split(","))), room=max(map(len, prompts)) + 8, guesses=None), ChunkRef("model")
    began = time.time()
    engine.load(ref)
    print(f"the whole-number model {args.model.name} ({' '.join(engine.numerics(ref))}) held after {time.time() - began:.0f} s", flush=True)
    began, whole = time.time(), []
    try:
        for prompt in prompts:
            out = engine.run(ref, "a", tokens=prompt, with_scores=True)
            engine.drop(ref, "a")
            whole.append(chances(np.frombuffer(out.scores.data, dtype=np.float32).reshape(out.scores.shape)[-1]))
    finally:
        engine.unload(ref)
    print(f"the whole numbers read {len(prompts)} prompts ({sum(map(len, prompts))} tokens) in {time.time() - began:.0f} s", flush=True)
    whole_top, letters = [likeliest(logs) for logs in whole], the_letters(tasks["pieces"])

    source = gguf.InParts(args.gguf) if len(args.gguf) > 1 else gguf.File(args.gguf[0])
    original, plain = before.Model(gguf.AsItsOriginal(source, json.loads(args.config.read_text(encoding="utf-8"))), room=int(args.room_gib * 2**30)), before.How("as the library computes it")
    kept = {name: [None] * len(prompts) for name in ("whole_top", "whole_logs", "float_top", "float_logs", "float_at_whole_top", "whole_at_float_top",
                                                     "float_letters", "whole_letters")}
    with torch.no_grad():
        for some in together(list(map(len, prompts)), args.tokens_at_once):  # what is held of every text read together grows with their tokens
            began = time.time()
            running = [original.a_layer_at_a_time(prompts[i], plain, at=[len(prompts[i]) - 1]) for i in some]
            for _ in range(original.layers + 1):  # every text through a layer before any goes on: a layer's weights are read once for all of them
                for each in running:
                    next(each)
            for i, each in zip(some, running):
                floating = chances(before.ended(each)[-1].double().numpy())
                top = likeliest(floating)
                kept["whole_top"][i], kept["whole_logs"][i] = whole_top[i], whole[i][whole_top[i]]
                kept["float_top"][i], kept["float_logs"][i] = top, floating[top]
                kept["float_at_whole_top"][i], kept["whole_at_float_top"][i] = floating[whole_top[i]], whole[i][top]
                kept["float_letters"][i], kept["whole_letters"][i] = floating[letters], whole[i][letters]
            print(f"    floating point read {len(some)} prompts ({sum(len(prompts[i]) for i in some)} tokens) in {time.time() - began:.0f} s", flush=True)
            done = [i for i in range(len(prompts)) if kept["float_top"][i] is not None]
            np.savez(args.out, questions=np.array(done), **{name: np.array([rows[i] for i in done]) for name, rows in kept.items()})
    print(json.dumps(read({name: [rows[i] for i in range(len(prompts))] for name, rows in kept.items()}, tasks["pieces"]), indent=1), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tasks", type=pathlib.Path, required=True, help="the questions as tokens, and what each token spells (integer_quality_answers.py --prepare)")
    parser.add_argument("--read", type=pathlib.Path, help="what was kept (--out of a run): say what it holds, and stop")
    parser.add_argument("--dealings", type=int, default=0, help="with --read: also deal what each token was moved by out again this many times")
    parser.add_argument("--model", type=pathlib.Path, help="the whole-number model")
    parser.add_argument("--gguf", type=pathlib.Path, nargs="+", help="the model's GGUF file (every part of it): its weights in floating point")
    parser.add_argument("--config", type=pathlib.Path, help="what the original says of itself (its config.json)")
    parser.add_argument("--out", type=pathlib.Path, help="where the chances are kept (.npz)")
    parser.add_argument("--count", type=int, default=None, help="only the first so many questions")
    parser.add_argument("--room-gib", type=float, default=8.0, help="the file's weights kept in memory at once, in floating point")
    parser.add_argument("--tokens-at-once", type=int, default=14000, help="floating point reads prompts of no more than this many tokens in all in one pass")
    parser.add_argument("--threads", default="8,16")
    parser.add_argument("--stop-below-gib", type=float, help="end the run before the machine has less memory than this free")
    args = parser.parse_args()
    if args.read:
        kept, pieces = np.load(args.read), json.loads(args.tasks.read_text(encoding="utf-8"))["pieces"]
        kept = {name: kept[name] for name in kept.files if name != "questions"}
        found = read(kept, pieces)
        if args.dealings:
            found["dealt out again among tokens floating point thinks about as likely"] = dealt(kept, pieces, args.dealings)
        print(json.dumps(found, indent=1, ensure_ascii=False))
        return
    if not (args.model and args.gguf and args.config and args.out):
        raise SystemExit("to measure: --model, --gguf, --config and --out")
    measure(args)


if __name__ == "__main__":
    main()
