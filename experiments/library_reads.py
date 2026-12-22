"""What a model's original weights make of given texts, position by position, computed by the transformers library:
kept small enough to be fetched from a rented machine, and whole enough to say how far another reading is from it.

    uv run --group torch --extra front python experiments/library_reads.py MODEL TEXTS.json OUT.npz
        [--device cpu|mps|cuda] [--dtype float32|bfloat16|float16] [--best 256] [--whole 2000] [--piece 2048]
        [--by library|reference] [--room-gib 8] [--groups 1] [--config CONFIG.json]

TEXTS.json is what ``texts_to_read.py`` writes. ``--by reference``: MODEL is a folder, read by this repository's own
steps in 64 bits (``reference/integer_model.py``) in place of the library; or a GGUF file, with ``--config`` (the original's config.json): its weights as the file
rounds them, read the same way. Every text is read from its start, ``--piece``
tokens at a time. For each position OUT holds its ``--best`` likeliest tokens with their log-probabilities over every
token (``tokens``, ``logp``) and the log of what all the others have together (``rest``); for ``--whole`` positions
spread evenly over all of them, every token's score as computed (``full``, at the positions ``full_at``). How far
apart two distributions are, reckoned with the others as one, is never more than it is: what that leaves out is
measured on the positions kept whole. ``starts`` says where each text begins; ``about`` what read them.

``--groups``: the texts are read in so many groups, one after another, and what each gave is kept beside OUT until all
are there: run again after an end, it goes on with the first group that is not. What OUT holds is the same.
"""
import argparse
import hashlib
import json
import pathlib
import time

import numpy as np


def tokens_digest(texts) -> str:
    """Which tokens were read, whatever else is said of them."""
    return hashlib.sha256(json.dumps([text["tokens"] for text in texts]).encode()).hexdigest()


def kept(scores, best: int):
    """Of rows of scores: each row's likeliest tokens (the best first, of equals the lowest number), their log-probabilities, and the log of what the rest have."""
    import torch

    parts = []
    for rows in scores.split(256):  # (a piece's scores in 32 bits at once would be gigabytes)
        said = torch.log_softmax(rows if rows.dtype == torch.float64 else rows.float(), -1)
        most = said.topk(best, -1)
        parts.append((most.indices.int().cpu().numpy(), most.values.float().cpu().numpy(),
                      torch.logsumexp(said.scatter(-1, most.indices, -torch.inf), -1).float().cpu().numpy()))
    tokens, logp, rest = (np.concatenate(each) for each in zip(*parts))
    # Scores in 16 bits are often equal, and which of equals comes first here is left open: the lowest number is put
    # first, as the whole-number engine takes it.
    first = np.where(logp == logp[:, :1], tokens, np.iinfo(np.int32).max).argmin(-1)
    rows = np.arange(len(tokens))
    tokens[rows, first], tokens[:, 0] = tokens[:, 0].copy(), tokens[rows, first].copy()
    return tokens, logp, rest


def revision_of(model: str) -> str | None:
    """The commit of its repository that a model's name stands for on this machine; None for a folder."""
    from huggingface_hub import try_to_load_from_cache

    found = None if pathlib.Path(model).is_dir() else try_to_load_from_cache(model, "config.json")
    return pathlib.Path(found).parent.name if isinstance(found, str) else None


def by_library(args, texts):
    """The model read by the library: each text's scores a piece at a time, as (text, position of its first row, rows)."""
    import torch
    import transformers

    config = transformers.AutoConfig.from_pretrained(args.model, local_files_only=True)
    net = getattr(transformers, config.architectures[0]).from_pretrained(args.model, dtype=getattr(torch, args.dtype), local_files_only=True).to(args.device).eval()
    args.about = {"revision": revision_of(args.model), "device": args.device, "dtype": args.dtype, "piece": args.piece, "transformers": transformers.__version__}
    for number, text in enumerate(texts):
        memory = None
        for at in range(0, len(text["tokens"]), args.piece):
            got = net(input_ids=torch.tensor([text["tokens"][at:at + args.piece]], device=args.device), cache=memory, use_cache=True)
            memory = got.cache
            yield number, at, got.logits[0]


def by_reference(args, texts):
    """The same by this repository's own steps in 64 bits, all texts through a layer at a time."""
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "reference"))
    import integer_model

    if args.config is None:
        model = integer_model.Model(pathlib.Path(args.model), room=int(args.room_gib * 2**30))
        args.about = {"by": "reference/integer_model.py", "dtype": "float64"}
    else:
        import gguf

        source = gguf.AsItsOriginal(gguf.opened(pathlib.Path(args.model)), json.loads(args.config.read_text(encoding="utf-8")))
        model = integer_model.Model(source, room=int(args.room_gib * 2**30))
        with open(args.model, "rb") as file:
            args.about = {"by": "reference/integer_model.py", "dtype": "float64", "gguf_sha256": hashlib.file_digest(file, "sha256").hexdigest()}
    reading = model.each_read([text["tokens"] for text in texts], integer_model.How("as the library computes it"), [list(range(len(text["tokens"]))) for text in texts], piece=128)
    done = [0] * len(texts)
    for number, scores in reading:
        yield number, done[number], scores
        done[number] += len(scores)


def read(args, texts, full_at) -> dict:
    """What OUT holds of some texts, ``full_at`` being the positions kept whole, counted from the first of them."""
    import torch

    starts = np.cumsum([0, *(len(text["tokens"]) for text in texts)])
    count = int(starts[-1])
    parts, full, done, counted_from, began = [], None, 0, 0, time.monotonic()  # (the reference goes through every layer before its first scores: all its time is counted)
    with torch.inference_mode():
        for number, at, scores in (by_library if args.by == "library" else by_reference)(args, texts):
            first = int(starts[number]) + at
            if first != done:
                raise SystemExit(f"the rows of position {done} were due, and those of {first} came")
            if not done and args.by == "library":
                began = time.monotonic()  # (loading, and the first piece, which makes things ready, are not counted as reading)
                counted_from = len(scores)
            if not bool(torch.isfinite(scores).all()):
                raise SystemExit(f"scores that are no numbers in {args.about['dtype']}, among the {len(scores)} positions from {first}: this reading is not kept")
            done = first + len(scores)
            if full is None:  # (gigabytes: made once, at its whole size)
                full = np.empty((len(full_at), scores.shape[-1]), np.float16 if scores.dtype in (torch.bfloat16, torch.float16) else np.float32)
            some = (full_at >= first) & (full_at < done)
            full[some] = scores[torch.from_numpy(full_at[some] - first).to(scores.device)].float().cpu().numpy()
            parts.append(kept(scores, args.best))
    print(f"{count} positions of {len(texts)} texts, {(count - counted_from) / (time.monotonic() - began):.0f} tokens/s", flush=True)
    tokens, logp, rest = (np.concatenate(each) for each in zip(*parts))
    about = {"model": pathlib.Path(args.model).name if args.by == "reference" else args.model, "tokens_digest": tokens_digest(texts), "torch": torch.__version__, **args.about}
    return {"tokens": tokens, "logp": logp, "rest": rest, "full": full, "about": np.array(json.dumps(about))}


def in_groups(starts, groups: int):
    """Texts one after another in ``groups`` runs of about as many tokens each: (first, after the last) of each run."""
    ends = [int(np.searchsorted(starts, starts[-1] * number / groups)) for number in range(1, groups)] + [len(starts) - 1]
    return [(first, end) for first, end in zip([0, *ends], ends) if end > first]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("texts", type=pathlib.Path)
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--best", type=int, default=256)
    parser.add_argument("--whole", type=int, default=2000)
    parser.add_argument("--piece", type=int, default=2048)
    parser.add_argument("--by", choices=("library", "reference"), default="library")
    parser.add_argument("--room-gib", type=float, default=8.0)
    parser.add_argument("--groups", type=int, default=1)
    parser.add_argument("--config", type=pathlib.Path, help="with --by reference and MODEL a GGUF file: the original's config.json")
    args = parser.parse_args()
    if args.config is not None and args.by != "reference":
        parser.error("--config goes with --by reference: a GGUF file is read by the reference")
    texts = json.loads(args.texts.read_text(encoding="utf-8"))
    starts = np.cumsum([0, *(len(text["tokens"]) for text in texts)])
    count = int(starts[-1])
    full_at = np.unique(np.linspace(0, count - 1, min(args.whole, count)).round().astype(np.int64))
    asked = json.dumps([tokens_digest(texts), args.model, args.by, args.dtype, args.best, len(full_at), args.groups])
    runs, beside = in_groups(starts, args.groups), []
    for number, (first, end) in enumerate(runs):
        mine = full_at[(full_at >= starts[first]) & (full_at < starts[end])] - starts[first]
        if len(runs) == 1:
            got = read(args, texts, mine)
            break
        part = args.out.with_name(f"{args.out.stem}.group-{number + 1}-of-{len(runs)}.npz")
        beside.append(part)
        if part.exists():
            with np.load(part) as there:
                if str(there["asked"]) != asked:
                    raise SystemExit(f"{part.name} is of another reading than this one: move it away first")
            print(f"group {number + 1} of {len(runs)} is there already", flush=True)
            continue
        half = part.with_name(part.name.removesuffix(".npz") + ".half.npz")  # (only a whole group has the name that is looked for)
        np.savez(half, asked=np.array(asked), **read(args, texts[first:end], mine))
        half.replace(part)
        print(f"group {number + 1} of {len(runs)} is kept", flush=True)
    if beside:
        there = [np.load(part) for part in beside]
        got = {name: np.concatenate([each[name] for each in there]) for name in ("tokens", "logp", "rest", "full")}
        abouts = [json.loads(str(each["about"])) for each in there]
        if any({**about, "tokens_digest": ""} != {**abouts[0], "tokens_digest": ""} for about in abouts):
            raise SystemExit(f"the groups were not read by the same: {abouts}")
        got["about"] = np.array(json.dumps({**abouts[0], "tokens_digest": tokens_digest(texts)}))
    np.savez(args.out, full_at=full_at, starts=starts, **got)
    print(f"{count} positions of {len(texts)} texts; {args.out.name} is {args.out.stat().st_size / 2**20:.0f} MiB; {got['about']}")
    for part in beside:
        part.unlink()


if __name__ == "__main__":
    main()
