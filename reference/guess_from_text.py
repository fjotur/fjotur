"""How often the next few tokens of an answer can be guessed from what is already written, without any model: the
last tokens are looked up earlier in the prompt and the answer, and what followed them there is the guess. A pass
that reads the guesses along with the last token checks them all at once; every guess that holds is a token that
cost no reading of the weights of its own.

    HF_HUB_OFFLINE=1 python reference/guess_from_text.py Qwen/Qwen2.5-1.5B-Instruct Qwen--Qwen2.5-1.5B-Instruct.npz

The answers are written once by the model itself (the best-scoring token each time, as the engine writes), then
replayed: how many passes each way of guessing would have taken. That count does not depend on the machine. What
a pass of 1 + k positions costs against a pass of one is timed here, on this machine, and is the only part that is.
"""
import json
import os
import pathlib
import sys
import time

import numpy as np

from fjotur.engines.chat import ChatCodec
from fjotur.engines.whole import forward

PASSAGE = ("The harbour town of Velmark was founded in 1284 by salt traders who needed a sheltered quay. For two centuries the "
           "town lived on salt and herring, and its council kept careful ledgers of every barrel that left the quay. In 1497 a "
           "fire destroyed the lower town, including the council house and most of the ledgers. The rebuilt lower town was laid "
           "out on a grid, with a wide street running from the quay to the new council house. In the eighteenth century the "
           "herring moved north and the town declined; by 1790 fewer than nine hundred people lived there. The railway arrived "
           "in 1871 and brought summer visitors, and the old salt warehouses were turned into boarding houses. Today the town "
           "has about four thousand inhabitants, a small museum in the last surviving salt warehouse, and a ferry to the islands.")
CODE = '''def invoice_total(items, tax_rate, discount=0.0):
    total = 0.0
    for item in items:
        price = item["price"] * item["quantity"]
        if item.get("taxable", True):
            price = price * (1 + tax_rate)
        total = total + price
    if discount:
        total = total * (1 - discount)
    if total < 0:
        raise ValueError("total cannot be negative")
    return round(total, 2)
'''
TYPOS = ("Their are three reasons the bridge was closed. First, the inspecters found rust on the main cables. Second, the "
         "city did not have the mony to repair them this year. Third, a new bridge is allready planned a little further "
         "up the river, and the council prefered to wait for it.")
PROMPTS = {
    "short questions": ["Explain in two sentences why the sky is blue.", "List three differences between a stack and a queue.",
                        "What does a mutex do? Answer in three sentences.", "Describe how a binary search works."],
    "summary of a text": [PASSAGE + "\n\nSummarize the text above in three sentences."],
    "sentences picked out of a text": [PASSAGE + "\n\nCopy out, word for word, every sentence above that mentions a year."],
    "code changed a little": ["Rename the variable `total` to `subtotal` in this function and give the whole function back:\n\n" + CODE],
    "typos corrected": ["Correct the spelling mistakes in this text and give the whole text back:\n\n" + TYPOS],
    "translation": ["Translate into French:\n\n" + " ".join(PASSAGE.split(". ")[:3]) + "."],
}
MOST = 200  # tokens an answer is written to


def guess(history, least, many):
    """What followed the longest run of the last tokens (3 down to ``least``) where it last stood earlier: ``many`` tokens, or fewer, or none."""
    for size in range(3, least - 1, -1):
        if len(history) <= size:
            continue
        last = history[-size:]
        for start in range(len(history) - size - 1, -1, -1):
            if history[start:start + size] == last:
                return history[start + size:start + size + many]
    return []


def passes(prompt, written, least, many):
    """Passes it takes to write ``written`` after ``prompt`` when up to ``many`` guessed tokens are read with each: (positions read in each pass).
    ``many`` 0: as many as the guesses before it earned: twice as many after a pass whose guesses all held (16 at most), one more than held otherwise."""
    at, read, now = 0, [], 2
    while at < len(written):
        guessed = guess(prompt + written[:at], least, many or now)
        held = 0
        while held < len(guessed) and at + held < len(written) and guessed[held] == written[at + held]:
            held += 1
        if guessed:
            now = min(2 * now, 16) if held == len(guessed) else held + 1
        read.append(1 + len(guessed))
        at += 1 + held  # the token this pass was for, and one more for every guess that held
    return read


if __name__ == "__main__":
    weights, file = sys.argv[1], sys.argv[2]
    kept = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else None
    tokenizer = ChatCodec(weights)
    core = forward.Processor((6, 8))
    whole = core.open(np.load(pathlib.Path(os.environ.get("WHOLE_MODELS") or pathlib.Path.home() / "fjotur/models/whole") / file))
    for piece in [*range(whole.layers), "table", "scores"]:
        whole.hold(piece)
    texts = {}
    if kept and kept.exists():
        texts = json.loads(kept.read_text())
    else:
        for kind, prompts in PROMPTS.items():
            texts[kind] = []
            for prompt in prompts:
                tokens = list(tokenizer.encode(prompt))
                job = whole.job(len(tokens) + MOST + 8)
                token, written = whole.part(job, tokens=tokens)[0], []
                while token not in tokenizer.end_tokens and len(written) < MOST:
                    written.append(token)
                    token = whole.part(job, tokens=[token])[0]
                texts[kind].append((tokens, written))
            print(f"written: {kind}: {[len(written) for _, written in texts[kind]]} tokens after prompts of {[len(prompt) for prompt, _ in texts[kind]]}", flush=True)
        if kept:
            kept.write_text(json.dumps(texts))
    # what a pass of so many positions costs here, against a pass of one (one job that has read 300 tokens)
    job = whole.job(340)
    whole.part(job, tokens=[(104729 * n + 7) % 150000 for n in range(300)])
    feed, cost = [(7919 * n + 13) % 150000 for n in range(16)], {}
    for count in (1, 2, 3, 4, 5, 6, 8, 12, 16):
        best = 1e9
        for _ in range(9):
            began = time.perf_counter()
            whole.part(job, tokens=feed[:count])
            best = min(best, time.perf_counter() - began)
            job.take_back(count)
        cost[count] = best
    print(f"{file} | load {os.getloadavg()[0]:.1f} | a pass of n positions against a pass of one: " + ", ".join(f"{n}: {t / cost[1]:.2f}" for n, t in cost.items()))
    ways = [(2, 1), (2, 3), (2, 7), (2, 15), (2, 0), (3, 0), (1, 0)]
    print("tokens a pass (and, with this machine's cost of a pass, how much sooner the answer is written); least: the fewest last tokens that have to match")
    print(f"{'':32s}" + "".join(f"  least {least}, {many:2d} guessed" if many else f"  least {least}, as earned " for least, many in ways))
    for kind, pairs in texts.items():
        row = ""
        for least, many in ways:
            tokens = took = 0.0
            for prompt, written in pairs:
                read = passes(list(prompt), list(written), least, many)
                tokens += len(written)
                took += sum(cost[n] if n in cost else np.interp(n, sorted(cost), [cost[k] for k in sorted(cost)]) for n in read)
                passes_ = len(read) if (least, many) == ways[0] else None
            row += f"   {tokens / sum(len(passes(list(p), list(w), least, many)) for p, w in pairs):4.2f} ({tokens * cost[1] / took:4.2f}x)   "
        print(f"{kind:32s}{row}")
    core.close()
