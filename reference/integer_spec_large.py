"""The whole-number model of a model too large to hold whole: gone through a layer at a time.

    python reference/integer_spec_large.py --weights DIR --texts FILE --out FILE.npz --run 1024 --mix 64

``--texts``: the calibration text as tokens, a JSON list of lists (``--tokens-of DIR`` writes it, where the
tokenizer is: any machine, since it only needs the tokenizer's files). What ``integer_spec.py`` computes, with
the original weights read from their files as each is needed and the reference keeping only some of its
weights at a time; the checks that need the whole model twice over are left out.

    python reference/integer_spec_large.py --weights DIR --longer FILE.npz --positions N --out OTHER.npz

    python reference/integer_spec_large.py --gguf PART.gguf [PART.gguf ...] --config CONFIG.json --texts FILE --out FILE.npz \
        --run 32 --mix 0 --positions 8192 --a-layer-at-a-time --samples-most 100000 --samples FILE.pt --stop-below-gib 1.5

The same of a model kept in a GGUF file (every part of it, where it is given out in several; ``--config``: the
original's ``config.json``, which says what the model is). Such a file's weights are slow to read (each matrix is
made of its runs when asked for), so the texts are read a layer at a time; a model of many experts draws more
samples than a machine holds, so only so many of each site's are kept (``--samples-most``); and reading the texts
is hours of the run, so what it leaves is kept in a file (``--samples``) and a run after an ended one starts from
there. Each of these changes which file is written, or does not, as its own line below says: a model written again
is written with the ones that do unchanged. ``--stop-below-gib``: the run looks at the machine's memory as it works
and ends itself, having said where it was, before less than that is free (``memory_watch.py``).

A model already written, with a table of turnings for texts of N positions: every other number of it does not
depend on how long that table is, so they are copied as they lie (a part of the file at a time, never the whole
model in memory) and the table is made again. It is the file ``--positions N`` would have written.
"""
import argparse
import gc
import json
import pathlib
import shutil
import sys
import time
import zipfile

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import integer_model as before  # noqa: E402
import integer_spec as spec  # noqa: E402
import memory_watch  # noqa: E402
import written_as_they_come  # noqa: E402


def original(args, room):
    """The model the whole numbers are made of: its own files (``--weights``), or a GGUF file's weights under the
    names the original gives them (``--gguf`` with ``--config``)."""
    if args.gguf is None:
        return before.Model(args.weights, room=room)
    import gguf

    if args.config is None:
        raise SystemExit("--gguf goes with --config: a GGUF file's own account of its model is not what is read")
    said = json.loads(args.config.read_text(encoding="utf-8"))
    source = gguf.InParts(args.gguf) if len(args.gguf) > 1 else gguf.File(args.gguf[0])
    return before.Model(gguf.AsItsOriginal(source, said), room=room)


def holding(model):
    """A few words on what a run is holding of ``model``, for the lines the watch prints."""
    samples = sum(part.numel() * part.element_size() for parts in list(model.samples.values()) for part in list(parts))
    read = sum(value.numel() * value.element_size() for value in list(model.raw.held.values())) if isinstance(model.raw, before.Kept) else 0
    return f"samples {samples / 2**30:.2f} GiB in {len(model.samples)} sites, weights read {read / 2**30:.2f} GiB"


def read_for_samples(model, texts, a_layer_at_a_time, kept, ends_everywhere=False):
    """The original reads the calibration texts for the grids' samples; with ``kept`` (a path), once: what the
    reading left is written there, and read from there where the file is. What it read of the weights is let go
    after (the arrays are made of the files again, a matrix at a time). ``ends_everywhere``: as
    ``integer_spec.whole_numbers`` says; samples kept from a reading that sampled the last reading otherwise are
    refused (they would write the other file under this one's name)."""
    if kept is not None and kept.exists():
        left = torch.load(kept, weights_only=False)
        if bool(left.get("ends_everywhere", False)) != ends_everywhere:
            raise SystemExit(f"{kept.name} holds samples read with the last reading sampled " + ("at every position" if not ends_everywhere else "at each text's last position only")
                             + ", and this run is asked for the other: read the texts again (another --samples), or ask as that reading was made")
        model.take_recorded(left)
        print(f"the samples read from {kept.name}: {len(model.samples)} sites", flush=True)
    else:
        spec.record(model, texts, a_layer_at_a_time, ends_everywhere)
        if kept is not None:
            torch.save({**model.recorded(), "ends_everywhere": ends_everywhere}, kept)
    if isinstance(model.raw, before.Kept):
        model.raw.held.clear()
        gc.collect()


def longer(model, written, out, positions):
    """``written`` (a model's file) as ``out`` with a table of turnings for ``positions`` positions. The table there
    is has to be the start of the one made here: it is the same model's."""
    tables = spec.turnings_of(model, positions)[0]
    with zipfile.ZipFile(written) as theirs, zipfile.ZipFile(out, "w", zipfile.ZIP_STORED, allowZip64=True) as mine:
        for member in theirs.infolist():
            name = member.filename.removesuffix(".npy")
            with mine.open(member.filename, "w", force_zip64=True) as to:
                if name in tables:
                    with theirs.open(member) as there:
                        had = np.lib.format.read_array(there)
                    shared = min(len(had), positions)
                    if had.shape[1:] != tables[name].shape[1:] or not np.array_equal(had[:shared], tables[name][:shared]):
                        raise SystemExit(f"{written}: its table of turnings ({name}) is not this model's")
                    np.lib.format.write_array(to, tables[name], allow_pickle=False)
                else:
                    with theirs.open(member) as there:
                        shutil.copyfileobj(there, to, 64 << 20)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=pathlib.Path, help="the original model's folder (config.json and safetensors)")
    parser.add_argument("--gguf", type=pathlib.Path, nargs="+", help="the model's GGUF file (every part of it), in place of --weights; with --config")
    parser.add_argument("--config", type=pathlib.Path, help="what the original says of itself (its config.json), with --gguf")
    parser.add_argument("--texts", type=pathlib.Path, help="the calibration text as tokens (JSON)")
    parser.add_argument("--tokens-of", type=pathlib.Path, help="write --texts from this folder's tokenizer, and stop")
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--run", type=int, default=1024)
    parser.add_argument("--mix", type=int, default=64)
    parser.add_argument("--room-gib", type=float, default=12.0, help="original weights kept in memory at once (eight bytes a weight)")
    parser.add_argument("--positions", type=int, default=spec.POSITIONS, help="how long a text the model's table of turnings is for")
    parser.add_argument("--a-layer-at-a-time", action="store_true", help="the original reads every text through a layer before the next (changes which samples are drawn, so which file is written)")
    parser.add_argument("--samples-most", type=int, help="of each site's samples, so many are kept at most (changes which file is written)")
    parser.add_argument("--last-reading-everywhere", action="store_true", help="the last reading of the stream, before the scores, is sampled at every position of the texts and not at each text's "
                        "last only: for a model that gives scores at positions unlike a text's last (changes which file is written)")
    parser.add_argument("--samples", type=pathlib.Path, help="what reading the texts leaves is kept here the first time and read from here after (the file written is the same)")
    parser.add_argument("--kept-gib", type=float, default=spec.WEIGHTS_KEPT / 2**30, help="weights the reference keeps in the form its sums take; for a model of experts, more than a layer's experts (the file written is the same)")
    parser.add_argument("--written-from-kib", type=int, default=written_as_they_come.LARGE >> 10,
                        help="an array of this many KiB or more goes into the file when it is made and is read back from there; a smaller one stays in memory until the end. Below the size of an "
                        "expert's matrix for a model of many experts, whose matrices are each under the default and together the size of the model (the same arrays are written, in another order)")
    parser.add_argument("--stop-below-gib", type=float, help="end the run before the machine has less memory than this free")
    parser.add_argument("--longer", type=pathlib.Path, help="a model already written: --out is it with a table of turnings for --positions positions (with --config alone, from what the model says of itself: its weights are not needed)")
    parser.add_argument("--step", choices=("both", "write", "short"), default="both",
                        help="write: the model's file, and no more; short: --out is written already, and the short text is read with it and with the original (a machine with no room for both in one run)")
    args = parser.parse_args()
    if args.tokens_of:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokens_of, local_files_only=True)

        def encode(text):
            worded = tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
            return list(tokenizer.encode(worded, add_special_tokens=False))

        args.texts.write_text(json.dumps({"calibration": [encode(text) for text in before.CALIBRATION], "short": encode("What is a mutex?")}), encoding="utf-8")
        return
    if args.longer:
        began = time.time()
        # (The tables follow from what the model says of itself: with --config alone, none of its weights are opened.)
        alone = args.config is not None and args.gguf is None and args.weights is None
        longer(before.Said(json.loads(args.config.read_text(encoding="utf-8"))) if alone else original(args, 1 << 30), args.longer, args.out, args.positions)
        opened = np.load(args.out)
        print(f"{args.out.name}: a table for {opened['cos'].shape[0]} positions, {len(opened.files)} arrays, digest {spec.digest_of(opened)}; {time.time() - began:.0f} s")
        return
    texts = json.loads(args.texts.read_text(encoding="utf-8"))
    torch.manual_seed(0)
    began = time.time()
    spec.WEIGHTS_KEPT = int(args.kept_gib * 2**30)
    model = original(args, int(args.room_gib * 2**30))
    model.samples_most = args.samples_most
    if args.stop_below_gib is not None:
        memory_watch.watch(args.stop_below_gib, str(args.out) + ".trace.log", holds=lambda: holding(model))
    if args.step == "short":
        arrays = written_as_they_come.AsTheyLie(args.out, large=args.written_from_kib << 10)
    else:
        arrays = written(args, model, texts, began)
    print(f"the whole-number model: {sum(value.nbytes for value in arrays.values()) / 2**30:.2f} GiB, digest {spec.digest_of(arrays)}", flush=True)
    if args.step != "write":
        short(args, model, arrays, texts)


def written(args, model, texts, began):
    """The model's file made of the original: its arrays, as they lie in it."""

    def let_go():  # the original is not asked anything while the arrays are read back: neither its samples nor its weights are kept beside what reads them
        model.samples.clear()
        if isinstance(model.raw, before.Kept):
            model.raw.held.clear()
        gc.collect()

    with torch.no_grad():
        read_for_samples(model, texts["calibration"], args.a_layer_at_a_time, args.samples, args.last_reading_everywhere)
        print(f"the texts read for the samples after {time.time() - began:.0f} s ({memory_watch.held()}): {len(model.samples)} sites", flush=True)
        # (the large arrays go into the file as each is made, and are read back from there: never the whole model in memory)
        coming = written_as_they_come.AsTheyCome(args.out, large=args.written_from_kib << 10)
        try:
            arrays, reach, fine = spec.whole_numbers(model, texts["calibration"], run=args.run, mix=args.mix, positions=args.positions, a_layer_at_a_time=args.a_layer_at_a_time,
                                                     recorded=True, out=coming, once_made=let_go, ends_everywhere=args.last_reading_everywhere)
        except BaseException:
            coming.abandon()
            raise
    gc.collect()
    print(f"made in {time.time() - began:.0f} s ({memory_watch.held()}); attention scores are kept to this many bits after the point: " + " ".join(str(f) for f in fine), flush=True)
    arrays.close()
    return arrays


def short(args, model, arrays, texts):
    """One text through both: do the whole numbers choose what the original chooses? What the whole numbers give
    is kept beside the file."""
    with torch.no_grad():
        reference = spec.Reference(arrays)
        reference.cut = {}
        whole = reference.forward(texts["short"])[0]
        np.save(str(args.out) + ".short_scores.npy", whole.numpy())  # (what a core's scores for the same text are set against)
        reference.w.held.clear()  # (its weights, eight bytes each, are not kept beside the original's: a table of scores is as large in both)
        gc.collect()
        theirs = model.forward(texts["short"], before.How("as the library computes it"))[0]
    print(f"after a short question the original's best token is {int(theirs.argmax())}, the whole numbers' {int(whole.argmax())}; "
          f"its five best are {theirs.topk(5).indices.tolist()} and {whole.topk(5).indices.tolist()}")
    print("cut off at a limit: " + (", ".join(f"{kind} {cut} of {of}" for kind, (cut, of) in reference.cut.items() if cut) or "nothing"))


if __name__ == "__main__":
    main()
