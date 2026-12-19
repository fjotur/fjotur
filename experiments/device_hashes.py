"""What a model's file of whole numbers gives on this device, a few characters a line: for setting kinds of device,
and ways of cutting the model between them, against each other to the bit. Run it on each; the lines that begin
with ``=`` are to be the same everywhere, whatever computed which layers.

    python experiments/device_hashes.py MODEL.npz --texts FILE [--read short] [--long long] [--cuts 2,11,20,29]
        [--card 29:40 [--card-device cuda] [--card-untried] [--card-without-kernels]] [--threads 8,8] [--write 48] [--drawn 0.7,5] [--pieces 512] [--kept FILE.json]

``--texts``: texts as tokens (name -> tokens, or under a key "texts"). ``--cuts``: the layers the model is cut
before; each part is a job of its own and hands the stream to the next, as parts on different machines do, and the
stream at every cut is one of the lines. ``--card A:B``: the layers from A up to B (two of the cuts, or the model's
ends) are a card's (``--card-device``: the device of PyTorch's it is), the rest the processor's. What is said: what the file holds; the scores after reading
``--read``; the stream at each cut; the tokens then written, best first, and each one's scores; what every layer
remembers after that; the tokens written when they are drawn (``--drawn``: a temperature and a seed); and of
``--long``, read at once and read ``--pieces`` tokens at a time, the scores at its last 16 positions.

``--kept FILE.json``: where the lines are kept the first time, and what they are held to after that: run again
anywhere, with any cut, it says which lines are as kept and ends with 1 if one is not. (The stream at a cut is
only compared where both runs cut there.)
"""
import argparse
import hashlib
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from fjotur.engines.whole import chance, holds, stored  # noqa: E402
from fjotur.engines.whole.forward import Processor  # noqa: E402


def here(numbers):
    """Numbers as numpy's, wherever a core left them."""
    return np.asarray(numbers.cpu() if hasattr(numbers, "cpu") else numbers)


def said(*several) -> str:
    """Some arrays of whole numbers in a few characters: by their values in order, not by how wide a core keeps them."""
    seen = hashlib.sha256()
    for numbers in several:
        seen.update(np.ascontiguousarray(here(numbers), dtype=np.int64).tobytes())
    return seen.hexdigest()[:16]


def against(kept: dict, found: dict) -> tuple[list[str], list[str], list[str]]:
    """What a run found beside what was kept before, by the lines' names: the names that are the same, those
    that differ, and those only one of the two has."""
    both = [name for name in found if name in kept]
    return ([name for name in both if found[name] == kept[name]], [name for name in both if found[name] != kept[name]],
            [name for name in [*kept, *found] if (name in kept) != (name in found)])


def parts_of(layers: int, cuts: list[int], card: tuple[int, int] | None) -> list[tuple[int, int, bool]]:
    """The model's parts in order, each (first layer, the layer after its last, whether a card's)."""
    ends = [0, *cuts, layers]
    if ends != sorted(set(ends)):
        raise ValueError(f"the cuts are layers inside the model, each once and in order: {cuts} of {layers} layers")
    if card and not {card[0], card[1]} <= set(ends):
        raise ValueError(f"the card's layers {card[0]}:{card[1]} begin and end at a cut or an end of the model: {ends}")
    return [(first, last, bool(card) and card[0] <= first and last <= card[1]) for first, last in zip(ends, ends[1:])]


class Line:
    """One job through every part in turn, each part a job of its own on the core that has its layers."""

    def __init__(self, models, parts, room):
        self.layers = parts[-1][1]
        self.jobs = [(models[on_card], models[on_card].job(room, first=first, last=last), first, last) for first, last, on_card in parts]

    def read(self, tokens, wanted=1, how=None):
        """Read ``tokens``: the token after each of the last ``wanted`` positions, their scores, and the stream at each cut."""
        given, streams = dict(tokens=[int(token) for token in tokens]), []
        for model, job, _, _ in self.jobs[:-1]:
            streams.append(here(model.part(job, **given)))
            given = dict(hidden=streams[-1])
        model, job, _, _ = self.jobs[-1]
        chosen, scores = model.part(job, wanted=wanted, scores=True, chance=how, **given)
        return [int(token) for token in chosen], here(scores), streams

    def written(self, first, count, how=None):
        """``count`` tokens one after another, ``first`` being the first of them; with every one's scores."""
        tokens, scores = [first], []
        while len(tokens) < count:
            chosen, row, _ = self.read(tokens[-1:], how=how)
            tokens.append(chosen[0])
            scores.append(row)
        return tokens, scores

    def remembered(self):
        """What every layer remembers, layer after layer."""
        return [numbers for _, job, first, last in self.jobs for layer in range(first, last) for numbers in job.layer(layer)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=pathlib.Path)
    parser.add_argument("--texts", type=pathlib.Path, required=True)
    parser.add_argument("--read", default="short")
    parser.add_argument("--long", default=None)
    parser.add_argument("--cuts", default="")
    parser.add_argument("--card", default=None)
    parser.add_argument("--card-device", default="cuda")
    parser.add_argument("--card-untried", action="store_true", help="compute on a maker's cards that have not been checked yet (``makers.TRIED``): what this is for")
    parser.add_argument("--card-without-kernels", action="store_true", help="what the card's own kernels compute (layers that keep a matrix, the places attention "
                        "chooses) is computed by the library's operations (``Card.matrix_without_kernels``, ``Card.choosing_without_kernels``): a maker with no kernels")
    parser.add_argument("--threads", default="8,8")
    parser.add_argument("--write", type=int, default=48)
    parser.add_argument("--drawn", default="0.7,5")
    parser.add_argument("--pieces", type=int, default=512)
    parser.add_argument("--no-file-line", action="store_true", help="do not read the whole file through to say what it holds")
    parser.add_argument("--kept", type=pathlib.Path, help="the lines kept here the first time, and held to after that")
    args = parser.parse_args()
    texts = json.loads(args.texts.read_text(encoding="utf-8"))
    texts = {name: (text["tokens"] if isinstance(text, dict) else text) for name, text in texts.get("texts", texts).items()}
    read, long = texts[args.read], texts[args.long] if args.long else []
    card = tuple(int(n) for n in args.card.split(":")) if args.card else None
    temperature, seed = args.drawn.split(",")
    how = (chance.temperature_of(float(temperature)), int(seed))

    found = {}

    def say(name, value, after=""):
        found[name] = value
        print(f"= {name} {value}{after}", flush=True)

    arrays = np.load(args.model)
    if not args.no_file_line:
        began = time.time()
        lies = stored.where_they_lie(args.model)
        through = lies.read_through() if lies is not None else None  # (read from the file a piece at a time: neither brought into memory nor mapped)
        try:
            say("the file holds", holds.of(arrays, through), f"   ({time.time() - began:.0f} s to read it through)")
        finally:
            if through is not None:
                through.file.close()
    began = time.time()
    processor = Processor(tuple(int(n) for n in args.threads.split(",")))
    models = {False: processor.open(arrays, mapped_from=args.model)}
    parts = parts_of(models[False].layers, [int(n) for n in args.cuts.split(",") if n], card)
    cores = [processor]
    if card:
        import torch

        from fjotur.engines import makers
        from fjotur.engines.whole.card import Card  # (PyTorch, only where a card is asked for)
        on_card = Card(args.card_device, maker=makers.for_device(args.card_device, torch, untried=args.card_untried, system=makers.this_system()))
        if args.card_without_kernels:
            on_card.matrix_without_kernels = on_card.choosing_without_kernels = True  # (this card's alone)
        cores.append(on_card)
        models[True] = cores[-1].open(arrays, mapped_from=args.model)
    for first, last, on_card in parts:
        for piece in [*(["table"] if first == 0 else []), *range(first, last), *(["scores"] if last == models[False].layers else [])]:
            models[on_card].hold(piece)
    print("  parts: " + ", ".join(f"layers {first}..{last - 1} on {'the card' if on_card else 'the processor'}" for first, last, on_card in parts)
          + f"   ({time.time() - began:.0f} s to hold them)", flush=True)
    room = max(len(read) + args.write, len(long)) + 8

    say(f"{len(read)} tokens to read", said(read))
    began, line = time.time(), Line(models, parts, room)
    chosen, scores, streams = line.read(read)
    say("after reading them, the scores", said(scores), f"   ({time.time() - began:.2f} s)")
    for (_, _, _, last), stream in zip(line.jobs, streams):
        say(f"the stream before layer {last}", said(stream))
    began = time.time()
    tokens, rows = line.written(chosen[0], args.write)
    say(f"the {args.write} tokens written", said(tokens), f"   ({(time.time() - began) / max(args.write - 1, 1) * 1000:.1f} ms a token)   {tokens[:8]}")
    say("the written tokens' scores", said(*rows))
    say("what the layers remember", said(*line.remembered()))

    line = Line(models, parts, room)
    chosen, _, _ = line.read(read, how=how)
    tokens, rows = line.written(chosen[0], args.write, how=how)
    say(f"the {args.write} tokens drawn at {temperature}, seed {seed}", said(tokens), f"   {tokens[:8]}")
    say("the drawn tokens' scores", said(*rows))

    if long:
        say(f"{len(long)} tokens of a long text", said(long))
        began, line = time.time(), Line(models, parts, room)
        _, scores, _ = line.read(long, wanted=16)
        say("read at once, the scores at its last 16 positions", said(scores), f"   ({time.time() - began:.1f} s)")
        began, line = time.time(), Line(models, parts, room)
        for at in range(0, len(long), args.pieces):
            piece = long[at:at + args.pieces]
            _, scores, _ = line.read(piece, wanted=min(16, len(piece)))
        say(f"read {args.pieces} at a time, the same", said(scores), f"   ({time.time() - began:.1f} s)")
        say("what the layers remember of it", said(*line.remembered()))
    on_the_card = models.get(True)
    if on_the_card is not None and getattr(on_the_card, "took", None):
        # What each pass the card made took of it: what it holds, what making it took, and the core's own sum for
        # it before it was made (by which room is kept for passes still to come). Not lines that are kept: they
        # are the card's, and differ from one card to another.
        mib = 1 << 20
        for name, (holds_bytes, making) in sorted(on_the_card.took.items(), key=lambda each: str(each[0])):
            print(f"  a pass {name}: holds {holds_bytes / mib:.0f} MiB, took {making / mib:.0f} MiB to make; the core's sum for it {on_the_card._said(name) / mib:.0f} MiB", flush=True)
        print("  the most a pass has held and taken over the core's sum, by kind: "
              + ", ".join(f"{kind} {held:.2f} and {made:.2f}" for kind, (held, made) in sorted(on_the_card.over.items())), flush=True)
        print("  what jobs remember is " + ("gathered for each pass" if getattr(on_the_card, "lies", None) is None else "read where it lies"), flush=True)
    for core in cores:
        core.close()
    if args.kept and not args.kept.exists():
        args.kept.write_text(json.dumps(found, indent=1), encoding="utf-8")
        print(f"  kept in {args.kept.name}: {len(found)} lines")
    elif args.kept:
        same, different, apart = against(json.loads(args.kept.read_text(encoding="utf-8")), found)
        print(f"  as kept in {args.kept.name}: {len(same)} lines the same" + (f"; DIFFERENT: {', '.join(different)}" if different else "")
              + (f"; in one of the two only: {', '.join(apart)}" if apart else ""))
        if different:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
