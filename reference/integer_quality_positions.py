"""How far a whole-number model is from the floating-point model it was made of, position by position, on texts
in the model's own chat format.

    python reference/integer_quality_positions.py --prepare TOKENIZER_DIR --format qwen4 --texts FILE          (where the tokenizer is)
    python reference/integer_quality_positions.py --texts FILE --original DIR --gguf PART.gguf [PART.gguf ...] --config CONFIG.json
    python reference/integer_quality_positions.py --texts FILE --original DIR --weights MODEL_DIR                (the original's own files)
    python reference/integer_quality_positions.py --texts FILE --original DIR --model FILE.npz [--out FILE.json] [--threads 8,16] [--parts 3]
    python reference/integer_quality_positions.py --texts FILE --original DIR --reading DIR [--out FILE.json]       (another floating-point reading)

Three steps, each on the machine that has what it needs. The first writes the texts as tokens: a handful of
conversations kept here (two languages; explaining, code, steps of reasoning, a list, several turns), each worded
as the model's own chat format words it (``FORMATS``). The second reads them with the floating-point model, the
weights its GGUF file keeps or the ones in the original's own files, under the original's own steps
(``integer_model.Model``): the scores at every position of every text, kept in DIR with which weights read them.
The third reads them with the whole-number model through the pool's engine and sets the two side by side at every
position (``--parts``: the engine holds the model a part of its layers at a time, as the devices of a pool each
hold a part, where the machine has no room for all of it at once; what is found is the same):

- whether both give the same best next token;
- how many of floating point's five best are among the whole numbers' five;
- how far the scores of floating point's ten best are off;
- how far the two distributions are apart (floating point's against the whole numbers', in nats).

Each is said over all positions and over the last answer's alone (where the model would be writing), a text at a
time and over all texts. What the original gave is kept, so several whole-number models of one original are each
set against the same numbers; reading with the original is most of the time.

The texts are read, not written by the model: what is measured is how alike the two compute a given text, not
what either would have written.
"""
import argparse
import gc
import hashlib
import json
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import integer_model as before  # noqa: E402
import memory_watch  # noqa: E402

# The conversations. A turn of the model's may have ``reasoning`` (what it thinks before it answers).
TEXTS = {
    "a lock, explained": [
        {"role": "user", "content": "What is a mutex, and when would I use a read-write lock instead?"},
        {"role": "assistant", "reasoning": "The user wants the difference in practice. Say what each one guarantees, then the case where the second pays off, then the cost.",
         "content": "A mutex lets one thread at a time into a section of code. Whoever holds it has the data to itself; everyone else waits, whether they want to change the data or only look at it.\n\n"
                    "A read-write lock makes that distinction. Any number of readers may hold it together, because readers cannot disturb one another; a writer needs it alone. "
                    "So it pays off when the data is read far more often than it is written and each read takes long enough that readers would otherwise queue: a routing table, a configuration that changes once an hour, a cache.\n\n"
                    "It is not free. The lock itself costs more to take than a mutex, and a steady stream of readers can keep a writer waiting for a long time unless the implementation gives writers priority. "
                    "For a short critical section, a plain mutex is usually faster even when most of the callers are readers."},
    ],
    "一段程式的說明": [
        {"role": "user", "content": "請用繁體中文解釋二分搜尋法,並說明為什麼它比一個一個找快。"},
        {"role": "assistant", "reasoning": "先講前提:資料要排好。再講每一步做什麼,最後用數字比較。",
         "content": "二分搜尋法用在已經排好順序的資料上。做法是每次都看正中間那一筆:如果它就是要找的,就結束;如果要找的比它小,答案只可能在左半邊,右半邊整個不用看;比它大,就只看右半邊。接著在剩下的那一半重複同樣的事,直到找到,或是範圍縮到沒有東西為止。\n\n"
                    "它快的原因是每比較一次,要找的範圍就少一半。一千筆資料最多比十次,一百萬筆最多二十次。一個一個找的話,運氣不好要把每一筆都看過,一百萬筆就是一百萬次。\n\n"
                    "代價是資料必須先排好,而且要能直接跳到中間那一筆;如果資料常常新增或刪除,維持順序本身也要花時間。"},
    ],
    "a function, written": [
        {"role": "user", "content": "Write a Python function that merges two sorted lists into one sorted list without using sort()."},
        {"role": "assistant", "reasoning": "Two indices, take the smaller head each time, then append what is left of either list.",
         "content": "```python\ndef merge(left, right):\n    merged = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            merged.append(left[i])\n            i += 1\n        else:\n            merged.append(right[j])\n            j += 1\n"
                    "    merged.extend(left[i:])\n    merged.extend(right[j:])\n    return merged\n```\n\n"
                    "Each step moves the smaller of the two front elements into the result, so the result stays sorted. When one list runs out, whatever remains of the other is already in order and is appended as it is. "
                    "Using `<=` rather than `<` keeps equal elements in their original order. The function looks at every element once, so it takes time proportional to the total length."},
    ],
    "steps of arithmetic": [
        {"role": "user", "content": "A train leaves at 9:40 and arrives at 13:05. It stops for 12 minutes on the way. How long was it actually moving, and what was its average moving speed if the route is 259 km?"},
        {"role": "assistant", "reasoning": "From 9:40 to 13:05 is 3 hours 25 minutes, which is 205 minutes. Minus 12 minutes of stopping leaves 193 minutes. 259 km over 193 minutes is 259 / 193 km per minute, about 1.342, times 60 is about 80.5 km/h.",
         "content": "From 9:40 to 13:05 is 3 hours and 25 minutes, or 205 minutes. Taking away the 12-minute stop leaves 193 minutes of movement, which is 3 hours and 13 minutes.\n\n"
                    "Average moving speed = 259 km ÷ 193 min × 60 ≈ 80.5 km/h.\n\nIf you count the stop as well, the average over the whole journey is 259 km ÷ 205 min × 60 ≈ 75.8 km/h."},
    ],
    "清單與格式": [
        {"role": "system", "content": "你是一個協助整理資料的助理。回答時只輸出 JSON,不要加任何說明。"},
        {"role": "user", "content": "把下面三項整理成 JSON 陣列,每一項有 name、quantity、unit 三個欄位:白米兩公斤、雞蛋十二顆、牛奶一點五公升。"},
        {"role": "assistant", "reasoning": "",
         "content": "[\n  {\"name\": \"白米\", \"quantity\": 2, \"unit\": \"公斤\"},\n  {\"name\": \"雞蛋\", \"quantity\": 12, \"unit\": \"顆\"},\n  {\"name\": \"牛奶\", \"quantity\": 1.5, \"unit\": \"公升\"}\n]"},
    ],
    "several turns": [
        {"role": "user", "content": "I keep seeing the word 'idempotent' in API documentation. What does it mean?"},
        {"role": "assistant", "reasoning": "",
         "content": "An operation is idempotent if doing it several times leaves things exactly as doing it once would. Setting a user's email to a given address is idempotent; adding ten dollars to a balance is not."},
        {"role": "user", "content": "So why does that matter for an API?"},
        {"role": "assistant", "reasoning": "Networks fail in the middle. The client cannot tell whether the request arrived. Retrying is only safe if a repeat does no harm.",
         "content": "Because networks fail in the middle of things. When a request times out, the client cannot tell whether the server never received it or handled it and lost the reply. The only sensible move is to send it again, and that is safe only if a repeat does no extra harm.\n\n"
                    "That is why PUT and DELETE are defined as idempotent, and why payment APIs ask for an idempotency key with each POST: the server remembers the key and, on a retry, returns the first result instead of charging the card twice."},
    ],
    "兩種語言的摘要": [
        {"role": "user", "content": "請先用英文寫一句話說明什麼是快取(cache),再用繁體中文寫三點注意事項。"},
        {"role": "assistant", "reasoning": "",
         "content": "A cache keeps the results of expensive work close at hand so that the same request can be answered again without repeating the work.\n\n"
                    "1. 資料會過期:來源改了,快取裡的還是舊的,所以要決定多久更新一次,或在來源變動時主動清掉。\n"
                    "2. 空間有限:放不下時要決定丟掉哪一筆,最常見的做法是丟掉最久沒被用到的。\n"
                    "3. 第一次一定慢:快取是空的時候每個請求都要真的去算,剛啟動或剛清空時要留意負載。"},
    ],
    "a plan, in steps": [
        {"role": "system", "content": "You are an agent that plans before acting. Number the steps; keep each to one sentence."},
        {"role": "user", "content": "The nightly backup job failed with 'no space left on device'. Plan how you would investigate and fix it."},
        {"role": "assistant", "reasoning": "Find what filled the disk before deleting anything. Then free space safely, rerun, and prevent a repeat.",
         "content": "1. Check which filesystem is full and how full with `df -h`.\n2. Find the largest directories on it with `du -sh` at the top level, then one level down.\n3. Look at whether old backups, logs or temporary files account for the growth.\n"
                    "4. Confirm that the newest complete backup is intact before removing anything.\n5. Remove or move the oldest backups beyond the retention period, and rotate or compress the logs.\n"
                    "6. Rerun the backup job by hand and check that it finishes and that its size is plausible.\n7. Add an alert at 80% usage and a retention rule to the job so that it cleans up after itself."},
    ],
}

MARKERS = ("<|", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")  # (the last six are no special tokens to the tokenizer the texts are made tokens with, which would make them the marks all the same)


def _in_parts(tokenizer, parts):
    """Pieces of a text made tokens each by itself (the chat format's own pieces, then what a turn says, ...), as
    the format's own program makes them. What a turn says must not hold one of the format's marks."""
    tokens = []
    for text, of_the_format in parts:
        if not text:
            continue
        if not of_the_format and any(mark in text for mark in MARKERS):
            raise ValueError(f"a turn holds one of the chat format's own marks: {text[:40]!r}")
        tokens += tokenizer.encode(text, add_special_tokens=False)
    return tokens


def as_qwen4(tokenizer, turns):
    """A conversation as Qwen4's chat encoding words it: a first system turn that says how much to reason, every
    turn between its start and end marks, and each of the model's turns as its thinking between think marks (none:
    the marks alone), then what it says, both without the blanks around them. Gives the tokens, and where the last
    of the model's turns begins."""
    parts = [("<|im_start|>system\n", True), ("Reasoning effort is set to high.", False), ("<|im_end|>\n", True)]
    answer = None
    for turn in turns:
        if turn["role"] != "assistant":
            parts += [(f"<|im_start|>{turn['role']}\n", True), (turn["content"], False), ("<|im_end|>\n", True)]
            continue
        parts += [("<|im_start|>assistant\n", True), ("<think>", True)]
        answer = len(_in_parts(tokenizer, parts))  # (after the mark thinking begins with: the model is asked to go on from there, it does not write it)
        parts += [(turn.get("reasoning", "").strip(), False), ("</think>", True), (turn["content"].strip(), False), ("<|im_end|>", True), ("\n", True)]
    return _in_parts(tokenizer, parts), answer


def as_the_template(tokenizer, turns):
    """A conversation as the tokenizer's own chat template words it (the models that are given out with one). Gives
    the tokens, and where the last of the model's turns begins."""
    said = [{"role": turn["role"], "content": turn["content"], **({"reasoning_content": turn["reasoning"]} if turn.get("reasoning") else {})} for turn in turns]
    tokens = tokenizer.encode(tokenizer.apply_chat_template(said, tokenize=False), add_special_tokens=False)
    before_it = tokenizer.encode(tokenizer.apply_chat_template(said[:-1], add_generation_prompt=True, tokenize=False), add_special_tokens=False)
    shared = next((at for at, (a, b) in enumerate(zip(tokens, before_it)) if a != b), min(len(tokens), len(before_it)))  # (a template may begin the turn it asks for otherwise than one already written)
    return tokens, shared


# How a model's own chat format words a conversation, by the format's name: (tokenizer, turns) -> (tokens, where
# the last answer begins).
FORMATS = {"qwen4": as_qwen4, "template": as_the_template}


def compared(whole, theirs):
    """Two readings of one text set side by side, per position (both positions x tokens, scores): whether the best
    token is the same; how many of ``theirs``' five best are among ``whole``'s five; how far off ``whole`` is on
    ``theirs``' ten best scores, on average; how far the distributions are apart (``theirs`` against ``whole``, in
    nats); by how much ``theirs``' best led its second; and the best token of each."""
    whole, theirs = whole.double(), theirs.double()
    best = theirs.topk(10, -1)
    p, q = torch.log_softmax(theirs, -1), torch.log_softmax(whole, -1)
    five = (whole.topk(5, -1).indices[:, :, None] == best.indices[:, None, :5]).any(1).sum(-1)
    return {"same": whole.argmax(-1) == theirs.argmax(-1), "in_five": five.double(), "off": (whole.gather(-1, best.indices) - best.values).abs().mean(-1),
            "apart": (p.exp() * (p - q)).sum(-1), "led": best.values[:, 0] - best.values[:, 1], "theirs": theirs.argmax(-1), "whole": whole.argmax(-1)}


def said_of(found):
    """A line on what ``compared`` found (or several findings joined), and the same as numbers."""
    same, apart, off = found["same"].double(), found["apart"], found["off"]
    numbers = {"positions": len(same), "same": int(same.sum()), "in_five": float(found["in_five"].mean()), "off_mean": float(off.mean()), "off_most": float(off.max()),
               "apart_mean": float(apart.mean()), "apart_middle": float(apart.median()), "apart_most": float(apart.max()),
               "led_where_not": [round(float(lead), 2) for lead in found["led"][~found["same"]].sort(descending=True).values[:8]]}
    line = (f"the same best token at {numbers['same']} of {numbers['positions']} ({numbers['same'] / max(numbers['positions'], 1):.3f}); of floating point's five best, {numbers['in_five']:.2f} are among the whole numbers' five; "
            f"its ten best scores off by {numbers['off_mean']:.3f} (at most {numbers['off_most']:.3f}); apart {numbers['apart_mean']:.4f} nats (middle {numbers['apart_middle']:.4f}, most {numbers['apart_most']:.3f})")
    return line, numbers


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while piece := file.read(1 << 24):
            digest.update(piece)
    return digest.hexdigest()


def joined(found):
    return {key: torch.cat([each[key] for each in found]) for key in found[0]}


def prepare(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.prepare, local_files_only=True)
    texts = {}
    for name, turns in TEXTS.items():
        tokens, answer = FORMATS[args.format](tokenizer, turns)
        texts[name] = {"tokens": [int(token) for token in tokens], "answer": int(answer)}
        print(f"  {name}: {len(tokens)} tokens, the last answer from {answer}")
    args.texts.write_text(json.dumps({"format": args.format, "texts": texts}, ensure_ascii=False), encoding="utf-8")


def its_own_files(args):
    """The original's weights as its own files keep them, and those files by name and size."""
    files = sorted(args.weights.glob("*.safetensors"))
    return before.Model(args.weights, room=int(args.room_gib * 2**30)), {"weights": "the original's own files", "files": {file.name: file.stat().st_size for file in files}}


def a_gguf_files(args):
    """The weights a GGUF file keeps (rounded as that file rounds them), under the original's own steps."""
    import gguf

    said = json.loads(args.config.read_text(encoding="utf-8"))
    source = gguf.InParts(args.gguf) if len(args.gguf) > 1 else gguf.File(args.gguf[0])
    return before.Model(gguf.AsItsOriginal(source, said), room=int(args.room_gib * 2**30)), {"weights": "a GGUF file's", "files": {file.name: file.stat().st_size for file in args.gguf}}


def original(args, texts, read=a_gguf_files):
    """The floating-point model reads every text; its scores at every position are kept in ``--original``, with
    which weights read them (``read``: what gives the model and says so)."""
    args.original.mkdir(parents=True, exist_ok=True)
    (model, by), plain = read(args), before.How("as the library computes it")
    (args.original / "texts.json").write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    (args.original / "read.json").write_text(json.dumps(by, ensure_ascii=False), encoding="utf-8")
    # The texts not read yet go through the model together, a layer at a time: a layer's weights are read once for
    # all of them (a large model's are read from its files as they are asked for, each text over again otherwise).
    left = [(args.original / f"{number}.npy", name, text["tokens"]) for number, (name, text) in enumerate(texts["texts"].items()) if not (args.original / f"{number}.npy").exists()]
    began = time.time()
    reading = model.each_read([tokens for _, _, tokens in left], plain, [list(range(len(tokens))) for _, _, tokens in left])
    for (kept, name, tokens), scores in zip(left, reading):
        np.save(kept, scores.to(torch.float32).numpy())
        print(f"  floating point read '{name}' ({len(tokens)} tokens), {time.time() - began:.0f} s from the start", flush=True)


def in_parts(layers, count):
    """A model of ``layers`` layers as ``count`` parts one after another, as near in size as they come: the first
    reads the tokens, the last gives the scores."""
    from fjotur.contract import Part

    if not 1 <= count <= layers:
        raise SystemExit(f"a model of {layers} layers is held in 1 to {layers} parts, not {count}")
    edges = [layers * n // count for n in range(count + 1)]
    return [Part(edges[n], None if n == count - 1 else edges[n + 1], reads_tokens=n == 0, gives_scores=n == count - 1) for n in range(count)]


def whole_numbers(args, texts):
    """The whole-number model reads every text through the pool's engine, and each is set against what the
    original gave. The engine holds one part of the model at a time (``--parts``; one part: all of it): every text
    goes through a part before the next part is held, each text's stream kept for it."""
    from fjotur.contract import ChunkRef
    from fjotur.engines.whole.engine import WholeEngine
    from fjotur.engines.whole.forward import Processor

    if json.loads((args.original / "texts.json").read_text(encoding="utf-8")) != texts:
        raise SystemExit(f"{args.original} holds what the original gave for other texts than {args.texts}")
    with np.load(args.model) as arrays:
        layers = int(arrays["shape"][0])
    engine, refs = WholeEngine(lambda weights: args.model, Processor(tuple(int(n) for n in args.threads.split(",")))), [ChunkRef("model", part) for part in in_parts(layers, args.parts)]
    read_by = args.original / "read.json"  # (which weights the original read the texts with; not said by what an earlier form of this left)
    # (which file was read and which texts: what is found is of those and no others)
    everywhere, answers, report = [], [], {"model": args.model.name, "sha256": sha256_of(args.model), "texts_sha256": hashlib.sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest(),
                                           "numerics": None, "format": texts["format"], "original": json.loads(read_by.read_text(encoding="utf-8")) if read_by.exists() else None,
                                           "parts": len(refs), "texts": {}}
    streams, took, scores = {}, {name: 0.0 for name in texts["texts"]}, {}
    for ref in refs:
        began = time.time()
        engine.load(ref)
        try:
            report["numerics"] = report["numerics"] or list(engine.numerics(ref))
            print(f"the whole-number model {args.model.name} ({' '.join(report['numerics'])}), its layers from {ref.part.first_layer} to {ref.part.last_layer or layers}, "
                  f"held after {time.time() - began:.0f} s", flush=True)
            for name, text in texts["texts"].items():
                tokens, began = text["tokens"], time.time()
                out = engine.run(ref, "a", tokens=tokens if ref.part.reads_tokens else None, hidden=streams.get(name), last=len(tokens), with_scores=ref.part.gives_scores)
                engine.drop(ref, "a")
                streams[name], scores[name] = out.hidden, out.scores
                took[name] += time.time() - began
        finally:
            engine.unload(ref)
    del streams
    set_against(args, texts, report, everywhere, answers, took,
                lambda number, name, tokens: torch.frombuffer(bytearray(scores.pop(name).data), dtype=torch.float32).reshape(len(tokens), -1))


def set_against(args, texts, report, everywhere, answers, took, reading):
    """Each text as ``reading`` gives it (its scores at every position), set against what the original gave; what is
    found goes into ``report`` and, with ``--out``, is written."""
    for number, (name, text) in enumerate(texts["texts"].items()):
        tokens = text["tokens"]
        whole = reading(number, name, tokens)
        found = compared(whole, torch.from_numpy(np.load(args.original / f"{number}.npy")))
        writing = {key: value[max(text["answer"] - 1, 0):] for key, value in found.items()}  # the position before the answer's first token chooses it
        everywhere.append(found)
        answers.append(writing)
        line, numbers = said_of(found)
        report["texts"][name] = {"all": numbers, "answer": said_of(writing)[1], "same": [int(same) for same in found["same"]], "apart": [round(float(apart), 5) for apart in found["apart"]],
                                 "led": [round(float(lead), 3) for lead in found["led"]], "theirs": found["theirs"].tolist(), "whole": found["whole"].tolist()}  # (per position: where the two differ, on which tokens, and how sure floating point was)
        print(f"  '{name}' (read in {took[name]:.1f} s): {line}", flush=True)
        del whole, found
        gc.collect()
    for where, each in (("all positions", everywhere), ("the last answers", answers)):
        line, numbers = said_of(joined(each))
        report[where] = numbers
        print(f"{where}, {len(each)} texts: {line}; where the best differs, floating point's had led by {numbers['led_where_not']}", flush=True)
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")


def another_reading(args, texts):
    """Another floating-point reading of the same texts (``--reading``: what ``--gguf`` or ``--weights`` wrote into a
    folder, such as a quantized file's weights read in floating point), set against what the original gave as a
    whole-number model is: how far that reading alone is from the original."""
    for folder in (args.original, args.reading):
        if json.loads((folder / "texts.json").read_text(encoding="utf-8")) != texts:
            raise SystemExit(f"{folder} holds a reading of other texts than {args.texts}")
    read_by = [json.loads((folder / "read.json").read_text(encoding="utf-8")) if (folder / "read.json").exists() else None for folder in (args.original, args.reading)]
    report = {"model": None, "sha256": None, "reading": read_by[1], "texts_sha256": hashlib.sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest(),
              "numerics": ["floating point"], "format": texts["format"], "original": read_by[0], "parts": None, "texts": {}}
    set_against(args, texts, report, [], [], {name: 0.0 for name in texts["texts"]},
                lambda number, name, tokens: torch.from_numpy(np.load(args.reading / f"{number}.npy")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", type=pathlib.Path, help="write --texts with this folder's tokenizer, and stop")
    parser.add_argument("--format", choices=sorted(FORMATS), help="the model's chat format, with --prepare")
    parser.add_argument("--texts", type=pathlib.Path, required=True, help="the texts as tokens (JSON)")
    parser.add_argument("--original", type=pathlib.Path, help="a folder: what the floating-point model gave for the texts")
    parser.add_argument("--gguf", type=pathlib.Path, nargs="+", help="the model's GGUF file (every part of it): read the texts with its weights in floating point, into --original")
    parser.add_argument("--config", type=pathlib.Path, help="what the original says of itself (its config.json), with --gguf")
    parser.add_argument("--weights", type=pathlib.Path, help="the original's own files (a folder): read the texts with those, into --original")
    parser.add_argument("--room-gib", type=float, default=8.0, help="the file's weights kept in memory at once, in floating point")
    parser.add_argument("--model", type=pathlib.Path, help="the whole-number model: read the texts with it and set them against --original")
    parser.add_argument("--reading", type=pathlib.Path, help="a folder: another floating-point reading of the texts (as --gguf or --weights wrote it), set against --original")
    parser.add_argument("--threads", default="8,16")
    parser.add_argument("--parts", type=int, default=1, help="with --model: the engine holds the model so many parts of its layers one after another (a model larger than the memory there is)")
    parser.add_argument("--out", type=pathlib.Path, help="what was found, as numbers (JSON)")
    parser.add_argument("--stop-below-gib", type=float, help="end the run before the machine has less memory than this free")
    args = parser.parse_args()
    if args.prepare:
        if not args.format:
            raise SystemExit("--prepare goes with --format: the texts are worded as the model's own chat format words them")
        prepare(args)
        return
    if args.original is None or sum(given is not None for given in (args.gguf, args.weights, args.model, args.reading)) != 1 or (args.gguf is not None and args.config is None):
        raise SystemExit("with --original, one of: --gguf and --config, or --weights (the floating-point model reads the texts); --model (the whole-number model is set against it); --reading (another reading is)")
    if args.stop_below_gib is not None:
        memory_watch.watch(args.stop_below_gib, str(args.original) + ".trace.log")
    texts = json.loads(args.texts.read_text(encoding="utf-8"))
    with torch.no_grad():
        if args.model is not None:
            whole_numbers(args, texts)
        elif args.reading is not None:
            another_reading(args, texts)
        else:
            original(args, texts, a_gguf_files if args.gguf is not None else its_own_files)


if __name__ == "__main__":
    main()
