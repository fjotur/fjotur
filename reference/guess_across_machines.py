"""Guessing ahead from another machine: does it pay, and what does each
round trip cost?

A large model on this machine writes; a small model guesses ahead for it,
either on this machine too or on another one reached at the address given.
Every token written is the large model's own choice, so the guesser can be
anything; a wrong guess costs time only.

Compared, over the same prompts, on time per token after the first:

- the large model writing alone;
- guesses from the small model on this machine, asked for one at a time;
- guesses from the other machine, asked for one at a time (a round trip per
  guess);
- guesses from the other machine, a whole round asked for in one request
  (a round trip per round);
- the small model, here or there, writing on without pause while the large
  one checks whatever has arrived and never waits (``guess_ahead``).

Also reported: the share of guesses kept, and whether the text is the one
the large model writes alone.

    uv run --group mlx python reference/guess_across_machines.py --remote HOST:PORT --secret-file PATH
"""

import argparse
import os
import pathlib
import statistics
import time

from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef, Slot
from fjotur.coordinate import generate, guess_ahead, guess_and_check, one_pass
from fjotur.engines.chat import ChatCodec
from fjotur.engines.mlx import MlxEngine
from fjotur.lookup import repeats
from fjotur.transport import RemoteAgent

QUESTIONS = [
    "Explain in two sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "List three differences between a stack and a queue.",
    "用三句話說明雜湊表怎麼處理碰撞。",
    "Summarise the plot of Romeo and Juliet in four sentences.",
    "Write a SQL query that returns the ten customers with the highest total order value.",
    "Explain the difference between TCP and UDP to a ten-year-old.",
    "Give a step-by-step proof that the square root of 2 is irrational.",
]
# Requests whose answers repeat much of what they were given.
COPYING = [
    "Rewrite this in the past tense, changing nothing else: The harbour freezes in the ninth month, and the ferries "
    "stop until the thaw. A pilot who grounds a ferry in the strait loses the helm for a year. The customs tower "
    "announces the thaw with three bells, and the salt is weighed on the quay before it goes north.",
    "Add type hints to this function and change nothing else:\n\ndef merge(left, right):\n    out = []\n    i = j = 0\n"
    "    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            out.append(left[i])\n"
    "            i += 1\n        else:\n            out.append(right[j])\n            j += 1\n    out.extend(left[i:])\n"
    "    out.extend(right[j:])\n    return out",
    "Fix the spelling mistakes and return the corrected text only: The comittee recieved the report on Wendesday and "
    "decided to seperate the budget into three catagories, wich will be reviewed by the begining of next month.",
    "Here is a list: apples, pears, quinces, plums, cherries, apricots. Write one short sentence about each, "
    "each sentence starting with the name of the fruit.",
]
TOKENS = 96


def main(remote, secret_file, large, small, rounds, reverse=False, stay_warm=0.0):
    host, _, port = remote.rpartition(":")
    there = RemoteAgent("there", host, int(port), pathlib.Path(secret_file).read_text().strip().encode())
    big, little = ChunkRef(large), ChunkRef(small)
    here = DeviceAgent("here", MlxEngine(stay_warm=stay_warm), 2**40)
    here.assign([Slot("large", 1, None, frozenset({big})), Slot("small", 1, None, frozenset({little}))])
    there.assign([Slot("small", 1, None, frozenset({little}))])
    codec = ChatCodec(large)
    prompts = [list(codec.encode([{"role": "user", "content": question}])) for question in QUESTIONS + COPYING]
    line, counter = [(here, big)], iter(range(10**9))

    def timed(make, guesser=None):
        job = f"j{next(counter)}"
        began, first, out = time.perf_counter(), None, []
        for item in make(job):
            first = first or time.perf_counter()
            out.append(item)
        ended = time.perf_counter()
        here.drop(job, stop=True)
        if guesser is there:
            there.drop(job, stop=True)
        return out, (ended - first) * 1000 / max(len(out) - 1, 1)

    def alone(job, prompt):
        return ((token, False) for token in generate(line, job, prompt, TOKENS, stop=codec.end_tokens))

    ways = {"alone": (None, 0, False)}
    for k in rounds:
        ways[f"small model here, {k} guesses a round"] = (here, k, False)
        ways[f"small model there, {k} guesses, one request per guess"] = (there, k, False)
        ways[f"small model there, {k} guesses, one request per round"] = (there, k, True)
    ways["small model here, never waited for"] = (here, -1, False)
    ways["small model there, never waited for"] = (there, -1, False)
    ways["no small model: guesses from repeated text only"] = ("nobody", -1, True)
    ways["small model there, never waited for, repeated text in the gaps"] = (there, -1, True)
    if reverse:  # the same ways in the opposite order, the one alone still first: it is what the others are held against
        ways = dict([("alone", ways.pop("alone")), *reversed(list(ways.items()))])
    timed(lambda job: alone(job, prompts[0]))  # warm
    for agent in (here, there):
        list(guess_and_check(line, (agent, little), "warm", prompts[0], 8, 2))
        here.drop("warm")
        agent.drop("warm")
    # What a pass of the large model costs with k guesses to check, here and now.
    costs = {}
    one_pass(line, "cost", prompts[0])
    for k in (0, 1, 2, 3, 4, 6, 8):
        times = []
        for i in range(9):
            began = time.perf_counter()
            one_pass(line, "cost", [7] * (k + 1), rewind=(k + 1) if i else 0, last=k + 1)
            times.append((time.perf_counter() - began) * 1000)
        costs[k] = statistics.median(times[2:])
    here.drop("cost")
    print("a pass of the large model over one token and k guesses:", ", ".join(f"{k}: {ms:.1f} ms" for k, ms in costs.items()))
    results = {way: [] for way in ways}
    texts = {}
    for number, prompt in enumerate(prompts):
        for way, (agent, k, at_once) in ways.items():
            if agent is None:
                out, per = timed(lambda job: alone(job, prompt))
                texts[number] = [token for token, _ in out]
            elif k < 0:
                guesser = None if agent == "nobody" else (agent, little)
                out, per = timed(lambda job: guess_ahead(line, guesser, job, prompt, TOKENS, stop=codec.end_tokens,
                                                         otherwise=repeats if at_once else None, pass_ms=costs), agent)
            else:
                out, per = timed(
                    lambda job: guess_and_check(line, (agent, little), job, prompt, TOKENS, k, stop=codec.end_tokens,
                                                one_request=at_once), agent)
            kept = sum(1 for _, was_guess in out if was_guess) / max(len(out), 1)
            results[way].append((per, kept, [token for token, _ in out] == texts[number]))
    print(f"large {large}; small {small}; up to {TOKENS} tokens each; ms per token after the first")
    for label, part in (("questions", slice(0, len(QUESTIONS))), ("requests that repeat what they were given", slice(len(QUESTIONS), None))):
        base = statistics.median(per for per, _, _ in results["alone"][part])
        print(f" {label} ({len(results['alone'][part])} prompts):")
        for way, every in results.items():
            rows = every[part]
            per = [row[0] for row in rows]
            print(f"  {way}: median {statistics.median(per):.1f} ms ({statistics.median(per) / base - 1:+.0%}), "
                  f"best {min(per):.1f}, worst {max(per):.1f}; guesses kept {statistics.mean(row[1] for row in rows):.0%} "
                  f"of the tokens; same text as alone {sum(row[2] for row in rows)}/{len(rows)}; "
                  f"faster than alone on {sum(p < a[0] for p, a in zip(per, results['alone'][part]))}/{len(rows)} prompts")
    there.assign([])
    print("load average here", round(os.getloadavg()[0], 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--remote", required=True, metavar="HOST:PORT")
    parser.add_argument("--secret-file", required=True)
    parser.add_argument("--large", default="mlx-community/Qwen2.5-14B-Instruct-4bit")
    parser.add_argument("--small", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    parser.add_argument("--rounds", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--reverse", action="store_true", help="run the ways in the opposite order")
    parser.add_argument("--stay-warm", type=float, default=0.0, help="keep this machine's chip from idling for so many seconds")
    args = parser.parse_args()
    main(args.remote, args.secret_file, args.large, args.small, args.rounds, args.reverse, args.stay_warm)
