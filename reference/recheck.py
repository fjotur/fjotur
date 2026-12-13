"""Can one device's writing be checked by another, and what does a disagreement mean?

A device writes an answer token by token. A checker then reads the prompt
and that answer in one pass and says what it would have chosen at every
written position (the same seed, so the same draw at each position). Where
the two differ, the checker's scores at that position say how close the
written token was to its own choice.

Before a disagreement can mean "one of them is wrong", it has to be known
how often two devices that are both right disagree. So, first:

- a device against itself, and one machine against another, greedy and
  sampled, over a few thousand positions;

and then the same check on writing that is wrong in a known way:

- written by another model under the same name (a smaller one);
- written by the same model at another precision;
- one token in every so many replaced by the checker's own second choice
  (the hardest to see) or by an arbitrary token;
- the wrong model on the checker's side.

Also what the check costs beside the writing.

    uv run --group mlx python reference/recheck.py [--remote HOST:PORT --secret-file PATH]
"""

import argparse
import math
import pathlib
import statistics
import time
from array import array

from guess_across_machines import COPYING, QUESTIONS

from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef, Sampling, Slot
from fjotur.coordinate import generate, one_pass
from fjotur.engines.chat import ChatCodec
from fjotur.engines.mlx import MlxEngine
from fjotur.transport import RemoteAgent

TOKENS = 160


def scores_of(out):
    values = array("f")
    values.frombytes(out.scores.data)
    return values[-out.scores.shape[-1]:]


class Device:
    def __init__(self, agent, ref, label):
        self.agent, self.ref, self.label, self._jobs = agent, ref, label, iter(range(10**9))

    def _job(self):
        return f"{self.label}-{next(self._jobs)}"

    def write(self, prompt, sampling, stop):
        job, began = self._job(), time.perf_counter()
        try:
            tokens = list(generate([(self.agent, self.ref)], job, prompt, TOKENS, sampling, stop))
        finally:
            self.agent.drop(job, stop=True)
        return tokens, time.perf_counter() - began

    def would_choose(self, prompt, written, sampling):
        """What this device would have chosen at every position of ``written``, reading it in one pass."""
        job, began = self._job(), time.perf_counter()
        try:
            out = one_pass([(self.agent, self.ref)], job, [*prompt, *written[:-1]], last=len(written), sampling=sampling)
        finally:
            self.agent.drop(job, stop=True)
        return list(out.tokens), time.perf_counter() - began

    def scores_at(self, prompt, written, position):
        job = self._job()
        try:
            return scores_of(one_pass([(self.agent, self.ref)], job, [*prompt, *written[:position]], with_scores=True))
        finally:
            self.agent.drop(job, stop=True)


def closeness(scores, written, chosen, temperature):
    """How far the written token is from the checker's choice: in score, and in the chance each had of being drawn."""
    gap = scores[chosen] - scores[written]
    heat = temperature or 1.0
    top = max(scores)
    total = math.fsum(math.exp((s - top) / heat) for s in scores)
    chance = math.exp((scores[written] - top) / heat) / total
    return gap, chance


def compare(label, writer, checker, prompts, sampling, stop, texts=None, look_at=12):
    """One writer, one checker, every prompt; ``texts`` replaces the writer's own writing."""
    positions = differ = looked = 0
    wrote = checked = 0.0
    gaps, chances, per_answer = [], [], []
    for number, prompt in enumerate(prompts):
        if texts is None:
            written, seconds = writer.write(prompt, sampling, stop)
            wrote += seconds
        else:
            written = texts[number]
        if not written:
            continue
        would, seconds = checker.would_choose(prompt, written, sampling)
        checked += seconds
        wrong = [i for i, (a, b) in enumerate(zip(written, would)) if a != b]
        positions, differ = positions + len(written), differ + len(wrong)
        per_answer.append(len(wrong))
        for i in wrong[:max(0, look_at - looked)]:
            gap, chance = closeness(checker.scores_at(prompt, written, i), written[i], would[i], sampling.temperature)
            gaps.append(gap)
            chances.append(chance)
            looked += 1
    line = f"{label}: {differ} of {positions} positions differ ({differ / max(positions, 1):.2%}); answers with any: {sum(1 for n in per_answer if n)}/{len(per_answer)}"
    if gaps:
        line += (f"; at the first {len(gaps)}: the written token scored {min(gaps):.3f} to {max(gaps):.3f} under the checker's choice (median "
                 f"{statistics.median(gaps):.3f}), and had a chance of {min(chances):.4f} to {max(chances):.4f} of being drawn")
    if wrote:
        line += f"; writing {wrote:.1f} s, checking {checked:.1f} s ({checked / wrote:.0%})"
    print("  " + line, flush=True)
    return differ, positions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    parser.add_argument("--smaller", default="mlx-community/Qwen2.5-0.5B-Instruct-4bit", help="another model, to pass off as the first")
    parser.add_argument("--other-precision", default="", help="the same model in another precision, if it is here")
    parser.add_argument("--remote", help="HOST:PORT of a device on another machine that allows the model")
    parser.add_argument("--secret-file", type=pathlib.Path)
    parser.add_argument("--prompts", type=int, default=12)
    args = parser.parse_args()
    codec = ChatCodec(args.model)
    prompts = [list(codec.encode([{"role": "user", "content": question}])) for question in (QUESTIONS + COPYING)[:args.prompts]]
    engine = MlxEngine()
    agent = DeviceAgent("here", engine, 2**40)
    refs = {"model": ChunkRef(args.model), "smaller": ChunkRef(args.smaller)}
    if args.other_precision:
        refs["precision"] = ChunkRef(args.other_precision)
    agent.assign([Slot(name, 1, None, frozenset({ref})) for name, ref in refs.items()])
    here = Device(agent, refs["model"], "here")
    smaller = Device(agent, refs["smaller"], "smaller")
    there = None
    if args.remote:
        host, _, port = args.remote.rpartition(":")
        remote = RemoteAgent("there", host, int(port), args.secret_file.read_text().strip().encode())
        remote.assign([Slot("model", 1, None, frozenset({refs["model"]}))])
        there = Device(remote, refs["model"], "there")
    stop = codec.end_tokens
    ways = {"greedy": Sampling(), "sampled at temperature 1": Sampling(1.0, seed=7), "sampled at temperature 0.7": Sampling(0.7, seed=7)}

    print(f"{args.model}; {len(prompts)} prompts, up to {TOKENS} tokens each")
    print("== two that are both right ==")
    for name, sampling in ways.items():
        compare(f"this machine checks itself, {name}", here, here, prompts, sampling, stop)
        if there:
            compare(f"the other machine checks this one, {name}", here, there, prompts, sampling, stop)
            compare(f"this machine checks the other, {name}", there, here, prompts, sampling, stop)

    print("== writing that is wrong in a known way, checked by this machine (or the other, where it is there) ==")
    checker = there or here
    for name, sampling in list(ways.items())[:2]:
        compare(f"written by {args.smaller.split('/')[-1]}, {name}", smaller, checker, prompts, sampling, stop)
        if args.other_precision:
            compare(f"written in another precision ({args.other_precision.split('/')[-1]}), {name}",
                    Device(agent, refs["precision"], "precision"), checker, prompts, sampling, stop)
        compare(f"the wrong model on the checker's side, {name}", here, smaller, prompts, sampling, stop)
        right = [here.write(prompt, sampling, stop)[0] for prompt in prompts]
        for every in (20, 100):
            second, anything = [], []
            for prompt, written in zip(prompts, right):
                near, far = list(written), list(written)
                for i in range(every - 1, len(written), every):
                    scores = here.scores_at(prompt, written, i)
                    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:3]
                    near[i] = next(token for token in order if token != written[i])  # the nearest other token
                    far[i] = (written[i] * 7919 + 13) % len(scores)  # an arbitrary one
                second.append(near)
                anything.append(far)
            planted = sum(len(range(every - 1, len(written), every)) for written in right)
            compare(f"one token in {every} replaced by the nearest other ({planted} planted), {name}", here, checker, prompts, sampling, stop, texts=second)
            compare(f"one token in {every} replaced by an arbitrary one ({planted} planted), {name}", here, checker, prompts, sampling, stop, texts=anything)


if __name__ == "__main__":
    main()
