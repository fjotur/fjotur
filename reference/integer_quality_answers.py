"""Whether a whole-number model answers as well as the floating-point model it was made of: both write a whole
answer to each of the same tasks, taking their best token every time, and every answer is judged right or wrong.

    python reference/integer_quality_answers.py --prepare TOKENIZER_DIR --format qwen4 --tasks FILE [--data MMLU_TEST_DIR --questions 300]   (where the tokenizer is)
    python reference/integer_quality_answers.py --tasks FILE --state DIR --model FILE.npz --gguf PART.gguf [...] --config CONFIG.json           (where the models are)
    python reference/integer_quality_answers.py --judge DIR --tasks FILE --tokenizer TOKENIZER_DIR [--out FILE.json]                          (where the tokenizer is)

Two whole-number files of one model (made of two files of its weights, say) are set against each other without
floating point, which takes minutes where they take hours: each writes its own answers (``--whole-only``), and one's
are judged beside the other's (``--against``):

    python reference/integer_quality_answers.py --tasks FILE --state DIR --model FILE.npz --whole-only
    python reference/integer_quality_answers.py --judge DIR --against OTHER_DIR --tasks FILE --tokenizer TOKENIZER_DIR [--out FILE.json]

With ``--thinking`` at ``--prepare`` the tasks and the questions ask the model to think first, as it does for
whoever does not turn that off. Give ``--most`` and ``--questions-most`` room for it: what is judged is what comes after the thinking, an
answer that never gets there is wrong, and how many tokens each thought and answered, and how long it took, is said
beside what is right. For two files only (``--whole-only`` and ``--against``).

``integer_quality_positions.py`` says how alike the two compute a text that is given; this says whether what
each writes by itself is as good. Three kinds of task, each with one right answer that a program can tell
(``TASKS``): a call of a tool (its name and every argument), a reply that is JSON and nothing else, and a question
whose answer is a number or a word on a last line. With ``--data``, multiple-choice questions as well: each is
written only as far as the letter chosen can be told (``letter_of``), so there are hundreds of them where there
are dozens of the others.

The floating-point model here can only read: its weights are taken from the file as they are asked for, and a
reading costs it minutes however short the text. It never writes a token by itself. What it would write is found
by ``written_as_checked``: the whole-number model writes a stretch after what is settled so far, the
floating-point model reads every task's stretch in one pass and says what it would have chosen at each place, and
the stretch stands up to the first place where it chose otherwise; there its own choice is taken, and the rest is
written again. Every token kept is the floating-point model's best after a beginning that is all its own, so what
comes out is what it would have written alone.

The middle step keeps where it is in ``--state`` after every pass and goes on from there when run again.
"""
import argparse
import hashlib
import json
import math
import pathlib
import re
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file, or some of its lines.", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "start_line": {"type": "integer", "description": "The first line to read, counted from 1."}, "end_line": {"type": "integer", "description": "The last line to read."}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write a text file, replacing what it held.", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "search", "description": "Search files for a pattern.", "parameters": {"type": "object", "properties": {
        "pattern": {"type": "string"}, "path": {"type": "string", "description": "The folder or file to search in."}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Run a shell command and return what it prints.", "parameters": {"type": "object", "properties": {
        "command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "get_weather", "description": "The weather in a city now.", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city", "unit"]}}},
]

ONLY_JSON = "Reply with JSON only: no explanation and no code fence."
LAST_LINE = " Work it out briefly, then finish with a last line of the form `Answer: X`."
LAST_LINE_ZH = "簡短地算一下,最後一行寫成「Answer: 答案」。"


def _asked(text, system=None):
    return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]


def _call(text, name, **arguments):
    return {"kind": "call", "messages": _asked(text), "expect": {"name": name, "arguments": arguments}}


def _json(text, expect):
    return {"kind": "json", "messages": _asked(text, ONLY_JSON), "expect": expect}


def _answer(text, expect):
    return {"kind": "answer", "messages": _asked(text + (LAST_LINE_ZH if any("一" <= c <= "鿿" for c in text) else LAST_LINE)), "expect": expect}


# The tasks. Each has one right answer, said so plainly in the task that a model which understood it has no choice.
TASKS = {
    "call: lines of a file": _call("Read the file src/app.py, lines 10 to 40.", "read_file", path="src/app.py", start_line=10, end_line=40),
    "call: a whole file": _call("Show me the whole of docs/README.md.", "read_file", path="docs/README.md"),
    "call: search a folder": _call("Search for the pattern `assert_raises` in the folder `tests`.", "search", pattern="assert_raises", path="tests"),
    "call: a command": _call("Run `git status --short` and show me what it prints.", "run_command", command="git status --short"),
    "call: weather": _call("What's the weather in Taipei right now, in celsius?", "get_weather", city="Taipei", unit="celsius"),
    "call: 讀幾行": _call("請讀 config/settings.toml 的第 1 到 25 行。", "read_file", path="config/settings.toml", start_line=1, end_line=25),
    "call: 天氣": _call("查一下 Kaohsiung 現在的天氣,單位用 fahrenheit。", "get_weather", city="Kaohsiung", unit="fahrenheit"),
    "call: write a file": _call("Write the file VERSION so that its content is exactly 2.4.1", "write_file", path="VERSION", content="2.4.1"),
    "call: write a note": _call("Write a file named notes/todo.txt whose content is exactly: buy milk", "write_file", path="notes/todo.txt", content="buy milk"),
    "call: search for a name": _call("Search for the pattern `parse_header` in `src/net`.", "search", pattern="parse_header", path="src/net"),
    "call: list a folder": _call("Run the command `ls -la /var/log`.", "run_command", command="ls -la /var/log"),
    "call: lines far in": _call("Read lines 120 through 180 of server/handlers/upload.go.", "read_file", path="server/handlers/upload.go", start_line=120, end_line=180),
    "call: 跑測試": _call("執行 `pytest tests/test_api.py -q`,把結果給我。", "run_command", command="pytest tests/test_api.py -q"),
    "call: 搜尋中文": _call("在 docs 資料夾裡搜尋「安裝步驟」這四個字。", "search", pattern="安裝步驟", path="docs"),
    "call: count lines": _call("How many lines does CHANGELOG.md have? Find out with the shell command `wc -l CHANGELOG.md`.", "run_command", command="wc -l CHANGELOG.md"),
    "call: after a tool's answer": {"kind": "call", "expect": {"name": "get_weather", "arguments": {"city": "Reykjavik", "unit": "celsius"}}, "messages": [
        {"role": "user", "content": "Line 3 of data/ports.txt names a city. Read that line, then get the weather there in celsius."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "data/ports.txt", "start_line": 3, "end_line": 3}}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Reykjavik"}]},

    "json: groceries": _json("把下面三項整理成 JSON 陣列,每一項有 name、quantity、unit 三個欄位(quantity 是數字):白米兩公斤、雞蛋十二顆、牛奶一點五公升。",
                             [{"name": "白米", "quantity": 2, "unit": "公斤"}, {"name": "雞蛋", "quantity": 12, "unit": "顆"}, {"name": "牛奶", "quantity": 1.5, "unit": "公升"}]),
    "json: an order": _json("Order #48213 was placed by Mara Lindqvist on 2025-03-14 for 3 items totalling 59.90 EUR.\n\nGive a JSON object with the keys order_id (number), customer, date, items (number), total (number) and currency.",
                            {"order_id": 48213, "customer": "Mara Lindqvist", "date": "2025-03-14", "items": 3, "total": 59.9, "currency": "EUR"}),
    "json: 一個人": _json("王小明,三十二歲,住在台南,職業是工程師。\n\n整理成一個 JSON 物件,欄位是 name、age(數字)、city、job。", {"name": "王小明", "age": 32, "city": "台南", "job": "工程師"}),
    "json: colours": _json("Turn `red=3, green=7, blue=0` into a JSON object whose values are numbers.", {"red": 3, "green": 7, "blue": 0}),
    "json: sorted": _json("Sort these numbers from smallest to largest and give them as a JSON array: 42, 7, 19, 3, 88, 61", [3, 7, 19, 42, 61, 88]),
    "json: three sums": _json("For the numbers 12, 5, 30 and 8, give a JSON object with the keys min, max and sum.", {"min": 5, "max": 30, "sum": 55}),
    "json: 水果": _json("蘋果 5 個、香蕉 12 根、橘子 0 顆。\n\n整理成 JSON 陣列,每一項有 name 與 quantity(數字)兩個欄位,順序照原文。",
                        [{"name": "蘋果", "quantity": 5}, {"name": "香蕉", "quantity": 12}, {"name": "橘子", "quantity": 0}]),
    "json: a log line": _json("2025-11-02T08:15:42Z ERROR db.pool: connection timeout after 30s (attempt 3)\n\nGive a JSON object with the keys timestamp, level, component and attempt (number).",
                              {"timestamp": "2025-11-02T08:15:42Z", "level": "ERROR", "component": "db.pool", "attempt": 3}),
    "json: capitals": _json("Give a JSON array of the words in this sentence that begin with a capital letter, in order: Yesterday Anna flew from Oslo to Lima with Peter.", ["Yesterday", "Anna", "Oslo", "Lima", "Peter"]),
    "json: primes": _json("For each of 17, 21, 29 and 33, say whether it is a prime: a JSON object whose keys are the numbers as strings and whose values are true or false.", {"17": True, "21": False, "29": True, "33": False}),

    "answer: a train": _answer("A train leaves at 9:40 and arrives at 13:05. It stops for 12 minutes on the way. For how many minutes was it actually moving?", "193"),
    "answer: a product": _answer("What is 17 times 23?", "391"),
    "answer: pens": _answer("A shop sells pens at 3 for $2. How many dollars do 18 pens cost?", "12"),
    "answer: a sequence": _answer("What is the 10th number in the sequence 2, 5, 8, 11, ...?", "29"),
    "answer: letters": _answer("How many times does the letter r occur in the word strawberry?", "3"),
    "answer: reversed": _answer("Write the word gleaming backwards.", "gnimaelg"),
    "answer: a weekday": _answer("Today is Wednesday. What day of the week is it 45 days from now?", "Saturday"),
    "answer: hexadecimal": _answer("What is 0x3F in decimal?", "63"),
    "answer: a sum of squares": _answer("What does this Python print? `print(sum(x * x for x in range(1, 6)))`", "55"),
    "answer: a set": _answer("What does this Python print? `print(len(set('mississippi')))`", "4"),
    "answer: 鉛筆": _answer("一打鉛筆有 12 枝,每枝 8 元,買三打一共多少元?", "288"),
    "answer: 麵包": _answer("小華有 50 元,買了 3 個每個 12 元的麵包,還剩多少元?", "14"),
    "answer: 分鐘": _answer("3 小時 25 分鐘一共是多少分鐘?", "205"),
    "answer: the shortest": _answer("Alice is taller than Bob. Bob is taller than Carol. Dan is shorter than Carol. Who is the shortest?", "Dan"),
    "answer: two fractions": _answer("Which is larger, 7/12 or 5/8? Give the fraction as it is written here.", "5/8"),
    "answer: a capital": _answer("What is the capital of Australia?", "Canberra"),
    "answer: 最高的山": _answer("台灣最高的山是哪一座?", "玉山"),
    "answer: a perimeter": _answer("A rectangle is 14 cm by 9 cm. What is its perimeter in cm?", "46"),
    "answer: a slice": _answer("What does this Python print? `s = 'abcdef'; print(s[1:5:2])`", "bd"),
    "answer: three months": _answer("How many days are there altogether in March, April and May?", "92"),
    "answer: the third word": _answer("Put these words in alphabetical order and give the third: pear, apple, quince, banana, cherry", "cherry"),
    "answer: a share": _answer("What is 15% of 240?", "36"),
    "answer: binary": _answer("What is 45 written in binary?", "101101"),
    "answer: 車": _answer("一輛車時速 60 公里,開了 2 小時 30 分鐘,一共走了幾公里?", "150"),
}

# --- what the reading model would write --------------------------------------------------------


def written_as_checked(prompts, drafted, chosen_after, most, ends, window, first=None, begun=None, noted=None, settled=None):
    """What a model would write after each of ``prompts`` (lists of tokens), taking its best token every time, found
    with that model only ever reading: at most ``most`` tokens each, up to and with the first of ``ends``, and no
    further than the first place where ``settled(answer)`` holds (where what is written so far says all that is
    asked of it).

    ``drafted(tokens, count)``: up to ``count`` tokens another model writes after ``tokens`` (no further than an end
    token). ``chosen_after(texts, froms)``: for each text, the token the checking model would choose at every place
    from ``froms[i]`` on and at the place after the text's last: ``len(text) - from + 1`` tokens. A pass of it is what
    costs, so every text that is not done is in every pass, with ``window`` drafted tokens (``first``: a draft
    for each prompt to begin with, of any length, in place of the first pass's).

    A draft stands up to the first place the checking model chose otherwise, where its choice is taken; a draft that
    stands whole earns the token after it too. So every pass adds a token at least.

    Gives ``{"answers": ..., "open": ..., "passes": ...}``: the answers, the texts not done (none at the end), and of
    every pass, per text, where the draft began, the draft and what was chosen. ``begun``: such a state to go on
    from. ``noted(state)`` is called after every pass."""
    state = begun or {"answers": [[] for _ in prompts], "open": list(range(len(prompts))), "passes": []}
    answers, ends = state["answers"], set(ends)
    while state["open"]:
        doing = list(state["open"])
        beginning = not state["passes"] and first is not None
        drafts = [list(first[i])[:most] if beginning else list(drafted(prompts[i] + answers[i], min(window, most - len(answers[i])))) for i in doing]
        chosen = chosen_after([prompts[i] + answers[i] + draft for i, draft in zip(doing, drafts)], [len(prompts[i]) + len(answers[i]) for i in doing])
        this = {}
        for i, draft, theirs in zip(doing, drafts, chosen):
            if len(theirs) != len(draft) + 1:
                raise ValueError(f"{len(theirs)} choices for a draft of {len(draft)} tokens: one for each of its places and one after it were asked for")
            this[str(i)] = {"from": len(answers[i]), "draft": draft, "chosen": [int(token) for token in theirs]}
            for place, token in enumerate(theirs):
                answers[i].append(int(token))
                if token in ends or len(answers[i]) >= most or (settled is not None and settled(answers[i])):
                    state["open"].remove(i)
                    break
                if place >= len(draft) or token != draft[place]:
                    break
        state["passes"].append(this)
        if noted is not None:
            noted(state)
    return state


# --- judging ----------------------------------------------------------------------------------

_AFTER_A_LETTER = r"(?:[.)\]*:\n]|\s+[^A-Za-z\s]{end})"
_SAID = r"(?:(?i:answer|choice|option)\s+(?i:is)|(?i:answer)\s*:)\W*(?:(?i:option|choice)\s+)?([ABCD])(?:[^A-Za-z0-9']{end})"
_LETTER = {ended: (re.compile(r"[\s*#(\[`'\"]*([ABCD])" + _AFTER_A_LETTER.format(end=r"|\s*\Z" if ended else "")), re.compile(_SAID.format(end=r"|\Z" if ended else "")))
           for ended in (False, True)}
_LAST_LINE = re.compile(r"(?:\A|\n)[ \t*#(\[`'\"]*([ABCD])[\s*.)\]`'\"]*\Z")


def letter_of(text, ended, last_line=True):
    """The choice an answer to a multiple-choice question makes, or None where it makes none that can be told.

    A letter the answer begins with (after marks such as ``**`` or ``(``) and that stands by itself: followed by a
    mark or the end of a line, not by a word (``A star`` begins a sentence). Or the first letter said to be the
    answer: ``answer is``, ``choice is``, ``option is`` or ``Answer:``, with nothing but marks before the letter.
    ``ended``: the answer is whole, so a letter may be the last thing in it; while it is still being written, a
    letter counts only once what follows it is there (``C`` may be the beginning of ``Cassiopeia``). A whole answer
    that makes no choice in either way makes the one its last line is, where that line is a letter and marks alone
    (reasoning, then ``**B**``); an answer still being written has no last line yet. ``last_line=False`` leaves
    that way out: how the answers were read before any had been seen."""
    begins, said = _LETTER[bool(ended)]
    found = begins.match(text) or said.search(text) or (_LAST_LINE.search(text) if ended and last_line else None)
    return found.group(1) if found else None


def text_of(pieces, tokens):
    """The text of ``tokens`` as far as it is plain: ``pieces[token]`` is what a token spells where that is ASCII,
    None where it is not (a part of some other character, shown as one that is no letter)."""
    return "".join((pieces[token] if token < len(pieces) else None) or "\ufffd" for token in tokens)



def _plain(value):
    """An argument as it is compared: a string without the blanks around it."""
    return value.strip() if isinstance(value, str) else value


def judged(task, text, calls):
    """Whether ``text`` (what a model wrote, without its end mark) is the task's right answer, and whether it has the
    form asked for at all. ``calls``: what reads a model's calls of tools (``tool_calls.CallFormat``)."""
    kind, expect = task["kind"], task["expect"]
    if kind == "call":
        start = calls.start(text)
        read = calls.read(text[start:], TOOLS) if start >= 0 else None
        if not read:
            return {"right": False, "formed": False}
        function = read[0]["function"]
        arguments = json.loads(function["arguments"])
        right = len(read) == 1 and function["name"] == expect["name"] and {key: _plain(value) for key, value in arguments.items()} == expect["arguments"]
        return {"right": right, "formed": True}
    if kind == "json":
        body = text.strip()
        fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n?```", body, re.S)
        try:
            read = json.loads(fenced.group(1) if fenced else body)
        except ValueError:
            return {"right": False, "formed": False}
        return {"right": read == expect, "formed": not fenced}  # (a fence was asked not to be there: right, and not in the form asked for)
    lines = re.findall(r"Answer[::]\s*(.+)", text)
    if not lines:
        return {"right": False, "formed": False}
    said = lines[-1].strip().strip("*`'\"「」。.").strip()
    if re.fullmatch(r"-?\d+(\.\d+)?", expect):
        number = re.search(r"-?\d+(?:\.\d+)?", said.replace(",", ""))
        return {"right": number is not None and float(number.group()) == float(expect) and "/" not in said, "formed": True}
    return {"right": said.casefold() == expect.casefold(), "formed": True}


def two_sided(only_one, only_other):
    """How likely a split at least this uneven is when each of the two is as likely as the other to be the only one
    right (the exact test for two models on the same tasks)."""
    n, less = only_one + only_other, min(only_one, only_other)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(less + 1)) / 2**n)


def paired(first, second):
    """Two lists of right-or-wrong for the same tasks, set side by side."""
    both, only_first, only_second = (sum(1 for a, b in zip(first, second) if (a, b) == pair) for pair in ((True, True), (True, False), (False, True)))
    return {"tasks": len(first), "first": both + only_first, "second": both + only_second, "both": both, "only_first": only_first, "only_second": only_second,
            "chance": round(two_sided(only_first, only_second), 3)}


# --- the three steps --------------------------------------------------------------------------


def digest_of(tasks):
    """Of what is asked: not of ``pieces``, which is the tokenizer's spelling and no part of any task."""
    asked = {key: value for key, value in tasks.items() if key != "pieces"}
    return hashlib.sha256(json.dumps(asked, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def codec_of(directory, kind):
    from fjotur.engines.chat import WORDINGS, ChatCodec

    return ChatCodec(str(directory), wording=WORDINGS[kind]())


def prepare(args):
    import integer_model as before

    codec = codec_of(args.prepare, args.format)
    tasks = {"format": args.format, "ends": sorted(int(token) for token in codec.end_tokens), "tasks": {}}
    if args.thinking:
        tasks.update(marks_of(codec))
    for name, task in TASKS.items():
        tokens = codec.encode(task["messages"], thinking=args.thinking, tools=TOOLS if task["kind"] == "call" else None)
        tasks["tasks"][name] = {"tokens": [int(token) for token in tokens]}
    lengths = [len(task["tokens"]) for task in tasks["tasks"].values()]
    print(f"{len(lengths)} tasks, {min(lengths)} to {max(lengths)} tokens each, {sum(lengths)} in all; the writing ends with one of {tasks['ends']}")
    if args.data:
        rows = before.questions_from(args.data, args.questions)
        if not rows:
            raise SystemExit(f"no questions in {args.data}")
        tasks["questions"] = {"tokens": [[int(token) for token in codec.encode(before.worded(row), thinking=args.thinking)] for row in rows], "answers": [row[6] for row in rows]}
        lengths = [len(tokens) for tokens in tasks["questions"]["tokens"]]
        print(f"{len(lengths)} questions, {min(lengths)} to {max(lengths)} tokens each, {sum(lengths)} in all")
        spelled = codec.spelled()
        if spelled is None:
            raise SystemExit(f"the tokenizer in {args.prepare} is not one whose tokens' spelling is read here: where an answer to a question has said its letter could not be told")
        tasks["pieces"] = [piece.decode("ascii") if piece is not None and piece.isascii() else None for piece in spelled[0]]
    args.tasks.write_text(json.dumps(tasks, ensure_ascii=False), encoding="utf-8")


def marks_of(codec):
    """The tokens a model's thinking lies between: the one that ends it (``thinks_until``), and the one the model
    begins it with (``thinks_from``) where a prompt has not begun it already, since it may then leave it out."""
    until = codec.format.answer_after() if codec.format is not None else None
    if until is None or len(until) != 1:
        raise SystemExit("this model's thinking is not ended by one token of its own: where it ends could not be told")
    marks = {"thinks_until": int(next(iter(until)))}
    if not codec.format.thinks(codec.encode("?", thinking=True)):
        marks["thinks_from"] = int(codec.format.opens)
    return marks


def after_thinking(tasks, tokens):
    """How many of ``tokens`` are thinking (its marks with it), and those after it: all of them where the tasks did
    not ask for thinking or the model answered without beginning any, none where the thinking never ends."""
    if "thinks_until" not in tasks:
        return 0, tokens
    if tasks["thinks_until"] in tokens:
        thought = tokens.index(tasks["thinks_until"]) + 1
    else:
        left_out = "thinks_from" in tasks and tasks["thinks_from"] not in tokens and bool(tokens) and tokens[-1] in tasks["ends"]
        thought = 0 if left_out else len(tokens)
    return thought, tokens[thought:]


def one_by_one(path, prompts, write, clock=time.time):
    """What ``write`` gives for each prompt and the seconds it took, kept in ``path`` after each: a run ended on the
    way goes on after the last one kept."""
    so_far = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"answers": [], "seconds": []}
    for prompt in prompts[len(so_far["answers"]):]:
        began = clock()
        so_far["answers"].append(write(prompt))
        so_far["seconds"].append(round(clock() - began, 3))
        keep(path, so_far)
    return so_far


def together(lengths, most):
    """``range(len(lengths))`` in runs, each of no more than ``most`` in all (a length greater than that by itself)."""
    runs, held = [[]], 0
    for i, length in enumerate(lengths):
        if runs[-1] and held + length > most:
            runs.append([])
            held = 0
        runs[-1].append(i)
        held += length
    return [run for run in runs if run]


def kept_in(path, made):
    """What ``path`` holds, or what ``made()`` gives, kept there."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    found = made()
    keep(path, found)
    return found


def keep(path, found):
    aside = path.with_suffix(".part")
    aside.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
    aside.replace(path)


def measure(args):
    """Where the models are: the whole-number model writes its own answers; what the floating-point model would
    write is found a pass at a time; and both answer the questions."""
    import torch

    import gguf
    import integer_model as before
    import memory_watch
    from fjotur.contract import ChunkRef, Sampling
    from fjotur.engines.whole.engine import WholeEngine
    from fjotur.engines.whole.forward import Processor

    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    if "thinks_until" in tasks and not args.whole_only:
        raise SystemExit(f"{args.tasks} asks for thinking: that is measured with --whole-only")
    args.state.mkdir(parents=True, exist_ok=True)
    said = kept_in(args.state / "of.json", lambda: {"tasks": digest_of(tasks), "most": args.most, "window": args.window})
    if said["tasks"] != digest_of(tasks) or said["most"] != args.most:
        raise SystemExit(f"{args.state} holds what was found for other tasks, or with another most, than asked for now")
    if args.stop_below_gib is not None:
        memory_watch.watch(args.stop_below_gib, str(args.state / "memory.trace.log"))
    names = list(tasks["tasks"])[::args.every]
    prompts, ends = [tasks["tasks"][name]["tokens"] for name in names], tasks["ends"]
    questions = [] if args.no_questions else (tasks.get("questions") or {"tokens": []})["tokens"]
    if questions and not tasks.get("pieces"):
        raise SystemExit(f"{args.tasks} has questions and not what each token spells: make it with --prepare again")
    longest = max([len(prompt) + args.most for prompt in prompts] + [len(tokens) + args.questions_most for tokens in questions]) + 8

    engine, ref = WholeEngine(lambda weights: args.model, Processor(tuple(int(n) for n in args.threads.split(","))), room=longest), ChunkRef("model")
    began = time.time()
    engine.load(ref)
    print(f"the whole-number model {args.model.name} ({' '.join(engine.numerics(ref))}) held after {time.time() - began:.0f} s", flush=True)

    def drafted(tokens, count, enough=None):
        if count < 1:
            return []
        wrote = []
        for token in engine.generate(ref, "a", tokens, count, Sampling(), stop=ends):
            wrote.append(int(token))
            if enough is not None and enough(wrote):
                break
        engine.drop(ref, "a")
        return wrote

    original = plain = None
    if not args.whole_only:
        source = gguf.opened(args.gguf)
        original, plain = before.Model(gguf.AsItsOriginal(source, json.loads(args.config.read_text(encoding="utf-8"))), room=int(args.room_gib * 2**30)), before.How("as the library computes it")

    def read_together(texts, froms):
        began = time.time()
        running = [original.a_layer_at_a_time(tokens, plain, at=list(range(start - 1, len(tokens)))) for tokens, start in zip(texts, froms)]
        for _ in range(original.layers + 1):  # every text through a layer before any goes on: a layer's weights are read once for all of them
            for each in running:
                next(each)
        chosen = [before.ended(each).argmax(-1).tolist() for each in running]
        print(f"    floating point read {len(texts)} texts ({sum(map(len, texts))} tokens, {sum(map(len, chosen))} places asked for) in {time.time() - began:.0f} s", flush=True)
        return chosen

    def chosen_after(texts, froms):
        chosen = []
        for some in together(list(map(len, texts)), args.tokens_at_once):  # what is held of every text read together grows with their tokens
            chosen += read_together([texts[i] for i in some], [froms[i] for i in some])
        return chosen

    try:
        with torch.no_grad():
            def free():
                began, so_far = time.time(), one_by_one(args.state / "whole_so_far.json", prompts, lambda prompt: drafted(prompt, args.most))
                wrote = so_far["answers"]
                print(f"the whole numbers wrote {sum(map(len, wrote))} tokens after {len(prompts)} prompts ({sum(map(len, prompts))} tokens) in {time.time() - began:.0f} s", flush=True)
                return {"names": names, "answers": wrote, "seconds": so_far["seconds"]}

            whole = kept_in(args.state / "whole.json", free)
            if whole["names"] != names:
                raise SystemExit(f"{args.state} holds the whole numbers' answers to other tasks than asked for now")

            def as_floating_point(what, path, asked, first, most, settled=None):
                def noted(state):
                    keep(path, state)
                    print(f"  pass {len(state['passes'])}: {len(asked) - len(state['open'])} of {len(asked)} {what} done, {sum(map(len, state['answers']))} tokens settled", flush=True)

                began = time.time()
                state = written_as_checked(asked, drafted, chosen_after, most, ends, args.window, first=first,
                                           begun=json.loads(path.read_text(encoding="utf-8")) if path.exists() else None, noted=noted, settled=settled)
                print(f"what floating point would write, {what}: {len(state['passes'])} passes, the ones made now in {time.time() - began:.0f} s", flush=True)

            if not args.whole_only:
                as_floating_point("answers", args.state / "passes.json", prompts, whole["answers"], args.most)
            if questions:
                if kept_in(args.state / "questions_of.json", lambda: {"most": args.questions_most})["most"] != args.questions_most:
                    raise SystemExit(f"{args.state} holds answers to the questions written with another most than asked for now")

                def said(answer):  # an answer to a question is written no further than where its letter can be told
                    return letter_of(text_of(tasks["pieces"], after_thinking(tasks, answer)[1]), False) is not None

                def ours():
                    began, so_far = time.time(), one_by_one(args.state / "questions_so_far.json", questions, lambda tokens: drafted(tokens, args.questions_most, said))
                    wrote = so_far["answers"]
                    print(f"the whole numbers wrote {sum(map(len, wrote))} tokens after {len(questions)} questions ({sum(map(len, questions))} tokens) in {time.time() - began:.0f} s", flush=True)
                    return so_far

                written = kept_in(args.state / "questions_written.json", ours)
                if not args.whole_only:
                    as_floating_point("questions", args.state / "questions_passes.json", questions, written["answers"], args.questions_most, said)
    finally:
        engine.unload(ref)


def written_over(of, key):
    return {"in all": round(sum(each[key] for each in of), 1), "median": round(statistics.median(each[key] for each in of), 1)}


def of_two_files(tasks, decode, calls, first, second):
    """Two whole-number files' own answers to the same tasks, judged and set side by side. ``first``, ``second``:
    each ``{"names", "answers"}`` as ``whole.json`` keeps them, with ``"questions"`` (the answers to the questions,
    as ``questions_written.json`` keeps them) where both answered those. ``decode``: tokens to text."""
    if first["names"] != second["names"]:
        raise SystemExit("the two answered other tasks, or in another order")
    ends, report = set(tasks["ends"]), {"tasks": {}}
    for number, name in enumerate(first["names"]):
        each = {}
        for who, answers in (("first", first), ("second", second)):
            tokens = answers["answers"][number]
            thought, answer = after_thinking(tasks, tokens)
            text = decode([token for token in answer if token not in ends])
            each[who] = {"text": text, "tokens": len(tokens), "thought": thought, "ended": bool(tokens) and tokens[-1] in ends, **judged(TASKS[name], text, calls)}
            if "seconds" in answers:
                each[who]["seconds"] = answers["seconds"][number]
        one, other = first["answers"][number], second["answers"][number]
        each["same_for"], each["same"] = next((at for at, (a, b) in enumerate(zip(one, other)) if a != b), min(len(one), len(other))), one == other
        report["tasks"][name] = each
    for kind in [*sorted({TASKS[name]["kind"] for name in report["tasks"]}), "all"]:
        of = [each for name, each in report["tasks"].items() if kind in ("all", TASKS[name]["kind"])]
        report[kind] = {"right": paired([each["first"]["right"] for each in of], [each["second"]["right"] for each in of]),
                        "formed": paired([each["first"]["formed"] for each in of], [each["second"]["formed"] for each in of]),
                        "the same answer token for token": sum(each["same"] for each in of),
                        "ended": {who: sum(each[who]["ended"] for each in of) for who in ("first", "second")},
                        **{key: {who: written_over([each[who] for each in of], key) for who in ("first", "second")} for key in ("tokens", "thought", "seconds")
                           if of and all(key in each[who] for each in of for who in ("first", "second"))}}
    asked = tasks.get("questions")
    if asked and "questions" in first and "questions" in second:
        letters = {who: [letter_of(text_of(tasks["pieces"], [token for token in after_thinking(tasks, tokens)[1] if token not in ends]), bool(tokens) and tokens[-1] in ends)
                         for tokens in answers["questions"]]
                   for who, answers in (("first", first), ("second", second))}
        found = paired(*([letter == answer for letter, answer in zip(letters[who], asked["answers"])] for who in ("first", "second")))
        found["the same letter"] = sum(a is not None and a == b for a, b in zip(letters["first"], letters["second"]))
        found["a letter at all"] = {who: sum(letter is not None for letter in letters[who]) for who in ("first", "second")}
        found["the same answer token for token"] = sum(a == b for a, b in zip(first["questions"], second["questions"]))
        for key, of in (("tokens", len), ("thought", lambda tokens: after_thinking(tasks, tokens)[0])):
            found[key] = {who: written_over([{key: of(tokens)} for tokens in answers["questions"]], key) for who, answers in (("first", first), ("second", second))}
        if "thinks_until" in tasks:
            found["thinking that never ended"] = {who: sum(tasks["thinks_until"] not in tokens for tokens in answers["questions"]) for who, answers in (("first", first), ("second", second))}
        report["questions"], report["each question's letters"] = found, letters
    return report


def judge_two(args):
    """``--judge DIR --against OTHER``: the whole numbers' own answers in each, the other's named first."""
    from transformers import AutoTokenizer

    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    kept = {}
    for who, state in (("first", args.against), ("second", args.judge)):
        if json.loads((state / "of.json").read_text(encoding="utf-8"))["tasks"] != digest_of(tasks):
            raise SystemExit(f"{state} holds what was found for other tasks than {args.tasks}")
        kept[who] = json.loads((state / "whole.json").read_text(encoding="utf-8"))
        if (state / "questions_written.json").exists():
            kept[who]["questions"] = json.loads((state / "questions_written.json").read_text(encoding="utf-8"))["answers"]
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    report = of_two_files(tasks, tokenizer.decode, codec_of(args.tokenizer, tasks["format"]).calls, kept["first"], kept["second"])
    print(f"the first: {args.against}; the second: {args.judge}")
    for kind, found in report.items():
        if kind in ("tasks", "questions", "each question's letters"):
            continue
        r = found["right"]
        print(f"{kind}: {r['tasks']} tasks; right: the first {r['first']}, the second {r['second']} (both {r['both']}, only the first {r['only_first']}, only the second {r['only_second']}; "
              f"a split so uneven by chance: {r['chance']}); in the form asked for: {found['formed']['first']} and {found['formed']['second']}; the same answer token for token: "
              f"{found['the same answer token for token']}; written to an end: {found['ended']['first']} and {found['ended']['second']}")
        for key, called in (("tokens", "tokens written"), ("thought", "of them thinking"), ("seconds", "seconds")):
            if key in found:
                print(f"  {called}: " + "; ".join(f"the {who} {found[key][who]['in all']} in all, {found[key][who]['median']} the median" for who in ("first", "second")))
    for name, each in report["tasks"].items():
        if each["first"]["right"] != each["second"]["right"]:
            print(f"  '{name}': the first {'right' if each['first']['right'] else 'wrong'} {each['first']['text']!r}; the second {'right' if each['second']['right'] else 'wrong'} {each['second']['text']!r}")
    if "questions" in report:
        found = report["questions"]
        print(f"questions: {found['tasks']}; right: the first {found['first']}, the second {found['second']} (both {found['both']}, only the first {found['only_first']}, only the second {found['only_second']}; "
              f"a split so uneven by chance: {found['chance']}); the same letter on {found['the same letter']}; a letter at all: {found['a letter at all']}; "
              f"the same answer token for token: {found['the same answer token for token']}")
        print(f"  tokens written: {found['tokens']}; of them thinking: {found['thought']}; thinking that never ended: {found.get('thinking that never ended', 'not asked to think')}")
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


def judge(args):
    from transformers import AutoTokenizer

    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
    if json.loads((args.judge / "of.json").read_text(encoding="utf-8"))["tasks"] != digest_of(tasks):
        raise SystemExit(f"{args.judge} holds what was found for other tasks than {args.tasks}")
    tokenizer, ends = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True), set(tasks["ends"])
    whole, state = json.loads((args.judge / "whole.json").read_text(encoding="utf-8")), json.loads((args.judge / "passes.json").read_text(encoding="utf-8"))
    if state["open"]:
        print(f"{len(state['open'])} of floating point's answers are not written to the end yet: they are left out")
    report, calls = {"tasks": {}}, codec_of(args.tokenizer, tasks["format"]).calls
    for number, name in enumerate(whole["names"]):
        if number in state["open"]:
            continue
        each = {}
        for who, tokens in (("float", state["answers"][number]), ("whole", whole["answers"][number])):
            text = tokenizer.decode([token for token in tokens if token not in ends])
            each[who] = {"text": text, "tokens": len(tokens), "ended": bool(tokens) and tokens[-1] in ends, **judged(TASKS[name], text, calls)}
        theirs, ours = state["answers"][number], whole["answers"][number]
        each["same_for"] = next((at for at, (a, b) in enumerate(zip(theirs, ours)) if a != b), min(len(theirs), len(ours)))
        each["same"] = theirs == ours
        began = state["passes"][0][str(number)]  # (the first pass read the whole numbers' own answer whole: what floating point would have chosen at each of its places)
        each["along_the_whole_numbers_own"] = {"places": len(began["draft"]), "same": sum(a == b for a, b in zip(began["draft"], began["chosen"]))}
        report["tasks"][name] = each
    kinds = sorted({TASKS[name]["kind"] for name in report["tasks"]})
    for kind in [*kinds, "all"]:
        of = [each for name, each in report["tasks"].items() if kind in ("all", TASKS[name]["kind"])]
        found = {"right": paired([each["float"]["right"] for each in of], [each["whole"]["right"] for each in of]),
                 "formed": paired([each["float"]["formed"] for each in of], [each["whole"]["formed"] for each in of]),
                 "the same answer token for token": sum(each["same"] for each in of),
                 "ended": {who: sum(each[who]["ended"] for each in of) for who in ("float", "whole")},
                 "along the whole numbers' own answers": {key: sum(each["along_the_whole_numbers_own"][key] for each in of) for key in ("places", "same")}}
        report[kind] = found
        r, along = found["right"], found["along the whole numbers' own answers"]
        print(f"{kind}: {r['tasks']} tasks; right: floating point {r['first']}, whole numbers {r['second']} (both {r['both']}, only floating point {r['only_first']}, only whole numbers {r['only_second']}; "
              f"a split so uneven by chance: {r['chance']}); in the form asked for: {found['formed']['first']} and {found['formed']['second']}; the same answer token for token: {found['the same answer token for token']}; "
              f"written to an end: {found['ended']['float']} and {found['ended']['whole']}; along the whole numbers' own answers floating point would have chosen the same token at "
              f"{along['same']} of {along['places']} places")
    for name, each in report["tasks"].items():
        if each["float"]["right"] != each["whole"]["right"]:
            print(f"  '{name}': floating point {'right' if each['float']['right'] else 'wrong'} {each['float']['text']!r}; whole numbers {'right' if each['whole']['right'] else 'wrong'} {each['whole']['text']!r}")
    asked = tasks.get("questions")
    if asked and (args.judge / "questions_written.json").exists() and (args.judge / "questions_passes.json").exists():
        ours, state = json.loads((args.judge / "questions_written.json").read_text(encoding="utf-8"))["answers"], json.loads((args.judge / "questions_passes.json").read_text(encoding="utf-8"))
        if state["open"]:
            print(f"{len(state['open'])} of floating point's answers to the questions are not written far enough yet: they are left out")
        each = {}
        for number, answer in enumerate(asked["answers"]):
            if number in state["open"]:
                continue
            each[number] = {"answer": answer}
            for who, tokens in (("float", state["answers"][number]), ("whole", ours[number])):
                said, ended = [token for token in tokens if token not in ends], bool(tokens) and tokens[-1] in ends
                plain = text_of(tasks["pieces"], said)
                each[number][who] = {"text": tokenizer.decode(said), "letter": letter_of(plain, ended), "ended": ended}
                each[number][who]["by its last line alone"] = each[number][who]["letter"] is not None and letter_of(plain, ended, last_line=False) is None
            began = state["passes"][0][str(number)]
            each[number]["the same first token"] = began["draft"][:1] == began["chosen"][:1]
        found = paired(*([one[who]["letter"] == one["answer"] for one in each.values()] for who in ("float", "whole")))
        found["the same letter"] = sum(one["float"]["letter"] is not None and one["float"]["letter"] == one["whole"]["letter"] for one in each.values())
        found["a letter at all"] = {who: sum(one[who]["letter"] is not None for one in each.values()) for who in ("float", "whole")}
        found["no letter from either"] = sum(one["float"]["letter"] is None and one["whole"]["letter"] is None for one in each.values())
        found["the same first token"] = sum(one["the same first token"] for one in each.values())
        found["a letter by a last line alone"] = {who: sum(one[who]["by its last line alone"] for one in each.values()) for who in ("float", "whole")}
        found["without the letters of last lines"] = paired(*([one[who]["letter"] == one["answer"] and not one[who]["by its last line alone"] for one in each.values()]
                                                              for who in ("float", "whole")))
        report["questions"], report["each question"] = found, each
        print(f"questions: {found['tasks']}; right: floating point {found['first']}, whole numbers {found['second']} (both {found['both']}, only floating point {found['only_first']}, only whole numbers {found['only_second']}; "
              f"a split so uneven by chance: {found['chance']}); the same letter on {found['the same letter']}; a letter at all: {found['a letter at all']}, from neither: {found['no letter from either']}; "
              f"the same first token on {found['the same first token']}")
        fewer = found["without the letters of last lines"]
        print(f"  a letter by a last line alone: {found['a letter by a last line alone']}; without those, right: floating point {fewer['first']}, whole numbers {fewer['second']} "
              f"(both {fewer['both']}, only floating point {fewer['only_first']}, only whole numbers {fewer['only_second']}; a split so uneven by chance: {fewer['chance']})")
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", type=pathlib.Path, help="write --tasks with this folder's tokenizer, and stop")
    parser.add_argument("--format", choices=("qwen4", "template"), help="the model's chat format, with --prepare")
    parser.add_argument("--data", type=pathlib.Path, help="with --prepare: a folder of multiple-choice questions (MMLU's test csv files)")
    parser.add_argument("--questions", type=int, default=300)
    parser.add_argument("--thinking", action="store_true", help="with --prepare: the model is asked to think before it answers")
    parser.add_argument("--tasks", type=pathlib.Path, required=True, help="the tasks as tokens (JSON)")
    parser.add_argument("--state", type=pathlib.Path, help="a folder: what was found so far, gone on from when run again")
    parser.add_argument("--model", type=pathlib.Path, help="the whole-number model")
    parser.add_argument("--gguf", type=pathlib.Path, nargs="+", help="the model's GGUF file (every part of it): its weights in floating point")
    parser.add_argument("--config", type=pathlib.Path, help="what the original says of itself (its config.json)")
    parser.add_argument("--room-gib", type=float, default=8.0, help="the file's weights kept in memory at once, in floating point")
    parser.add_argument("--most", type=int, default=256, help="an answer is no longer than this many tokens")
    parser.add_argument("--window", type=int, default=32, help="tokens the whole-number model writes ahead of each of floating point's passes")
    parser.add_argument("--every", type=int, default=1, help="only every so-manieth task (for timing a pass on a few of every kind)")
    parser.add_argument("--no-questions", action="store_true", help="leave the multiple-choice questions out (for timing a pass)")
    parser.add_argument("--questions-most", type=int, default=64, help="an answer to a question is no longer than this many tokens: one with no letter told by then makes no choice")
    parser.add_argument("--tokens-at-once", type=int, default=14000, help="floating point reads texts of no more than this many tokens in all in one pass")
    parser.add_argument("--threads", default="8,16")
    parser.add_argument("--stop-below-gib", type=float, help="end the run before the machine has less memory than this free")
    parser.add_argument("--whole-only", action="store_true", help="only the whole-number model writes: floating point is left out (for setting two whole-number files against each other)")
    parser.add_argument("--judge", type=pathlib.Path, help="a --state folder: say how many answers of each model are right")
    parser.add_argument("--against", type=pathlib.Path, help="with --judge: another --state folder, whose whole-number answers are set beside this one's (floating point left out)")
    parser.add_argument("--tokenizer", type=pathlib.Path, help="with --judge")
    parser.add_argument("--out", type=pathlib.Path, help="with --judge: what was found, as numbers and texts (JSON)")
    args = parser.parse_args()
    if args.prepare:
        if not args.format:
            raise SystemExit("--prepare goes with --format: the tasks are worded as the model's own chat format words them")
        prepare(args)
    elif args.judge:
        if not args.tokenizer:
            raise SystemExit("--judge goes with --tokenizer")
        (judge_two if args.against else judge)(args)
    else:
        if None in (args.state, args.model) or (not args.whole_only and None in (args.gguf, args.config)):
            raise SystemExit("where the models are: --state, --model, --gguf and --config (or --state, --model and --whole-only)")
        measure(args)


if __name__ == "__main__":
    main()
