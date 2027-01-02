"""Text to tokens and back for a chat model, from the model's own tokenizer files."""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol

from ..thinking import FORMATS, Format, Sorting
from ..tool_calls import FORMATS as CALL_FORMATS, CallFormat, arguments_as_objects


class Wording(Protocol):
    """How a model's conversations are written as tokens: by the chat template its tokenizer ships with, or by a
    format of the model's own its template does not say (``WORDINGS``)."""

    takes_tools: bool  # whether it can write the tools a model may call into the prompt

    def render(self, tokenizer, messages: list[dict], thinking: bool | None, tools=None) -> list[int]:
        """The tokens the model reads to answer the last message: ``thinking`` False asks it to leave its thinking
        out, None takes its default. Raises ValueError for what it cannot write."""
        ...


class TemplateWording:
    """The tokenizer's own chat template. What the template itself refuses to write (it raises, in words of its own:
    a call's arguments that are not an object, turns in an order it does not take) is a ValueError here, as what any
    wording cannot write is."""

    takes_tools = True
    takes_effort = True

    def render(self, tokenizer, messages, thinking, tools=None, effort=None) -> list[int]:
        from jinja2.exceptions import TemplateError  # (where there is a chat template, there is this)

        extra = {} if thinking is None else {"enable_thinking": thinking}
        if effort is not None:
            extra["reasoning_effort"] = effort
        if tools:
            extra["tools"] = tools
        try:
            tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=True, **extra)
        except TemplateError as error:
            raise ValueError(f"its chat template does not write this conversation: {error}") from None
        except TypeError:  # (a template that goes through the arguments as an object's, given something else)
            if _calls_without_objects(messages):
                raise ValueError("its chat template writes a call's arguments only where they are a JSON object") from None
            raise
        return list(tokens if isinstance(tokens, list) else tokens["input_ids"])


def _calls_without_objects(messages) -> bool:
    return any(not isinstance((call.get("function") or {}).get("arguments"), Mapping)
               for message in messages for call in message.get("tool_calls") or ())


def answers_in_order(messages) -> list:
    """Messages with each run of tools' answers in the order of the calls they answer (``tool_call_id``): for a format
    whose answers say neither the call nor the tool, and are told apart by their order alone. A run with an answer to
    no call of the turn before stays as it came."""
    out, places, at = [], {}, 0
    while at < len(messages):
        message = messages[at]
        if message["role"] != "tool":
            places = {call.get("id"): n for n, call in enumerate(message.get("tool_calls") or ()) if call.get("id") is not None}
            out.append(message)
            at += 1
            continue
        end = next((n for n in range(at, len(messages)) if messages[n]["role"] != "tool"), len(messages))
        run = list(messages[at:end])
        if all(answer.get("tool_call_id") in places for answer in run):
            run.sort(key=lambda answer: places[answer["tool_call_id"]])
        out += run
        at = end
    return out


class Qwen4Wording:
    """Qwen4's chat encoding, as its own program writes it: each piece made tokens by itself, the format's pieces with
    its control tokens, what a message says with none (a ``<|im_end|>`` in it is text) and as it stands (no Unicode
    normalising). Tools' answers stand in the order of their calls (``answers_in_order``). A first system turn saying how much to reason, the tools after it where there are any; every turn
    between ``<|im_start|>role`` and ``<|im_end|>`` (a developer's as the system's; a tool's answer with a new line
    before the end); each of the model's turns as its thinking between think marks and then what it said, both without
    the blanks around them, then its calls; the turn asked for opened with the think mark, from which the model goes
    on, or with both marks where it is asked not to think."""

    takes_tools = True
    TOOLS_BEFORE = ("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
    TOOLS_AFTER = "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
    CALL_SHOWN = ("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n"
                  "</function>\n")

    def __init__(self, effort: str = "high", plain=None):
        """``plain(tokenizer)``: what makes a message's text tokens for that tokenizer (``plain_of`` where not given)."""
        self.effort, self._plain_of = effort, plain or plain_of
        self._plain: dict[int, object] = {}  # per tokenizer

    def _said(self, tokenizer):
        found = self._plain.get(id(tokenizer))
        if found is None:
            found = self._plain[id(tokenizer)] = self._plain_of(tokenizer)
        return found

    def render(self, tokenizer, messages, thinking, tools=None) -> list[int]:

        effort = "off" if thinking is False else self.effort
        system = f"Reasoning effort is set to {effort}."
        parts = [("<|im_start|>system\n", True), (system, False)]
        if tools:
            parts.append((self.TOOLS_BEFORE, True))
            for tool in tools:
                parts += [(json.dumps(tool, ensure_ascii=False), False), ("\n", True)]
            parts += [(self.TOOLS_AFTER, True), ("<tool_call>\n", True), (self.CALL_SHOWN, False), ("</tool_call>", True)]
        parts.append(("<|im_end|>\n", True))
        for message in answers_in_order(messages):
            role, content = message["role"], message.get("content") or ""
            if role == "assistant":
                parts += [("<|im_start|>assistant\n", True), ("<think>", True), ((message.get("reasoning_content") or "").strip(), False),
                          ("</think>", True), (content.strip(), False)]
                for call in message.get("tool_calls") or ():
                    function = call.get("function") or {}
                    arguments = function.get("arguments") or {}
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments) if arguments.strip() else {}
                    if not isinstance(arguments, Mapping):
                        raise ValueError("a call's arguments are written only where they are a JSON object")
                    body = f"<function={function.get('name')}>\n" + "".join(
                        f"<parameter={key}>\n{value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)}\n</parameter>\n"
                        for key, value in arguments.items()) + "</function>\n"
                    parts += [("<tool_call>\n", True), (body, False), ("</tool_call>", True)]
                parts += [("<|im_end|>", True), ("\n", True)]
            elif role == "tool":
                parts += [("<|im_start|>tool\n", True), (content, False), ("\n<|im_end|>\n", True)]
            else:
                parts += [(f"<|im_start|>{'system' if role == 'developer' else role}\n", True), (content, False), ("<|im_end|>\n", True)]
        parts += [("<|im_start|>assistant\n", True), ("<think></think>" if effort == "off" else "<think>", True)]
        said, tokens = self._said(tokenizer), []
        for text, of_the_format in parts:
            if text:
                tokens += tokenizer.encode(text, add_special_tokens=False) if of_the_format else said(text)
        return tokens


def plain_of(tokenizer):
    """Makes text tokens as a model's own encoder makes what a message says: none of the tokenizer's added tokens
    recognised (a mark in it is text) and nothing normalised. Asking the tokenizer not to read its special tokens is
    not enough: tokens added without being called special (``<think>``, ``<tool_call>``) are read all the same. So it
    is a copy of the tokenizer without them, which needs the fast tokenizer's backend. A word that is a token whole is
    that token, as the encoder has it (``ignore_merges``): merging alone does not reach every one."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise ValueError("a model's own chat format needs its fast tokenizer here")
    import json

    from tokenizers import Tokenizer  # (where there is a fast tokenizer, there is this)
    spec = json.loads(backend.to_str())
    spec["added_tokens"], spec["normalizer"] = [], None
    if spec["model"].get("type") == "BPE":
        spec["model"]["ignore_merges"] = True
    plain = Tokenizer.from_str(json.dumps(spec))
    return lambda text: plain.encode(text, add_special_tokens=False).ids


WORDINGS = {"template": TemplateWording, "qwen4": Qwen4Wording}


def end_tokens_of(tokenizer_end: int, generation: dict) -> frozenset[int]:
    """The tokens that end what a model writes: its tokenizer's end-of-text token, and every one its generation
    settings (the ``generation_config.json`` it ships with; ``{}`` where it ships none) name as ending it. The
    settings name one token or a list: a chat model's turn ends at its end-of-turn mark as well as at the end of
    text, and one that calls tools may stop where the tool's answer would begin."""
    named = generation.get("eos_token_id")
    named = [] if named is None else named if isinstance(named, list) else [named]
    if not all(isinstance(token, int) and not isinstance(token, bool) and token >= 0 for token in named):
        raise ValueError(f"the generation settings name end tokens that are not token numbers: {generation.get('eos_token_id')!r}")
    return frozenset({tokenizer_end, *named})


def generation_of(weights: str) -> dict:
    """The generation settings a model ships with, from its folder or its repository. Where it ships none, the end
    tokens its ``config.json`` names, its own or its text part's, as the library that runs it takes them; ``{}`` where
    that names none either."""
    settings = _shipped(weights, "generation_config.json")
    if settings is not None:
        return settings
    config = _shipped(weights, "config.json") or {}
    named = config.get("eos_token_id")
    if named is None:
        named = (config.get("text_config") or {}).get("eos_token_id")
    return {} if named is None else {"eos_token_id": named}


def _shipped(weights: str, name: str) -> dict | None:
    """What one of a model's JSON files says; None where it ships none of that name."""
    import json

    from transformers.utils import cached_file  # only needed where a real model is used
    path = cached_file(weights, name, _raise_exceptions_for_missing_entries=False)
    if path is None:
        return None
    with open(path, encoding="utf-8") as file:
        said = json.load(file)
    if not isinstance(said, dict):
        raise ValueError(f"the {'generation settings' if name.startswith('generation') else 'settings'} of {weights} are not an object")
    return said


class ChatCodec:
    """One user message, or a conversation as messages, in: the tokens the
    model should answer. Tokens out: text.

    The end tokens are read from the tokenizer and the generation settings the
    model ships with, not assumed. So is how the model marks its thinking (``format``, one of
    ``thinking.FORMATS``, or ``None``), and whether it thinks before it
    answers (``thinking``): "optional" where its chat template can turn the
    thinking off, "always" where it thinks however it is asked, and ``None``
    otherwise; and how hard it can be asked to think (``efforts``: words,
    least first; none where it cannot). So is how it calls tools (``calls``, one of
    ``tool_calls.FORMATS``, or ``None``: it is not given tools)."""

    def __init__(self, weights: str, formats=FORMATS, call_formats=CALL_FORMATS, wording: Wording | None = None) -> None:
        """``wording``: how its conversations are written as tokens; its tokenizer's chat template where none is said."""
        from transformers import AutoTokenizer  # only needed where a real model is used

        self._wording = wording if wording is not None else TemplateWording()
        self._tokenizer = AutoTokenizer.from_pretrained(weights)
        if self._tokenizer.eos_token_id is None:
            raise ValueError(f"the tokenizer of {weights} names no end-of-text token")
        self.end_tokens = end_tokens_of(self._tokenizer.eos_token_id, generation_of(weights))
        self._opens: dict[tuple, tuple[int, ...]] = {}  # by how it is asked: the marks that open an answer (``opening``)
        self._begun: dict[bytes, tuple[int, ...]] = {}  # by instructions, tools and how it is asked: what any conversation begins with (``begins``)
        self._begun_lock = threading.Lock()  # (each request is written by a thread of its own)
        template = self._tokenizer.chat_template
        template = " ".join(template.values()) if isinstance(template, dict) else (template or "")
        self._unspoken = unspoken(self._tokenizer.added_tokens_decoder, template)
        encode = lambda text: self._tokenizer.encode(text, add_special_tokens=False)  # noqa: E731
        self.format: Format | None = next((found for found in (kind.found(encode, self.decode) for kind in formats) if found), None)
        self.thinking = self._thinks()
        self.efforts = self._efforts(template)
        self.calls: CallFormat | None = next((found for found in (kind.found(encode, self.decode, template=template)
                                                                  for kind in call_formats) if found), None)
        if not self._wording.takes_tools:
            self.calls = None  # (its calls could be read, but it cannot be told what it may call)
        if self.calls is not None:  # a call ends the writing: what the tool says is the caller's to give
            self.end_tokens = self.end_tokens | {encode(mark)[0] for mark in self.calls.ends}

    def _thinks(self) -> str | None:
        """Read from the template itself: whether turning the thinking off changes what the model is given, and
        whether an answer begins with thinking anyway."""
        if self.format is None:
            return None
        asked = [{"role": "user", "content": "?"}]
        on = self._render(asked, True)
        try:
            off = self._render(asked, False)
        except ValueError:  # it cannot be asked not to think
            off = on
        if on != off:
            return "optional"
        return "always" if self.format.thinks(on) else None

    def _efforts(self, template: str) -> tuple[str, ...]:
        """How hard the model may be asked to think (``reasoning_effort``), least first: of OpenAI's words, those its
        template takes. A template that writes whatever word it is given says nothing of which the model knows: it is
        asked the three every such model has. None where the template has no such word, or they change nothing."""
        if self.thinking is None or not getattr(self._wording, "takes_effort", False) or "reasoning_effort" not in template:
            return ()
        asked, taken = [{"role": "user", "content": "?"}], {}
        for word in ("minimal", "low", "medium", "high", "xhigh", "max", "no such effort"):
            try:
                taken[word] = tuple(self._render(asked, None, effort=word))
            except ValueError:
                continue
        efforts = ("low", "medium", "high") if "no such effort" in taken else tuple(taken)
        return efforts if len({taken.get(word) for word in efforts}) > 1 else ()

    def sorting(self, prompt: Sequence[int]) -> Sorting | None:
        """How to tell thinking from answer in what is written after ``prompt``; ``None`` for a model that does not
        mark its thinking."""
        return self.format.sorting(prompt) if self.format is not None else None

    def _render(self, messages, thinking: bool | None, tools=None, effort: str | None = None) -> list[int]:
        return self._wording.render(self._tokenizer, messages, thinking, tools, **({"effort": effort} if effort is not None else {}))

    def encode(self, prompt, thinking: bool | None = None, tools=None, effort: str | None = None) -> Sequence[int]:
        """``thinking`` False asks the template to leave the thinking out; ``None`` takes the model's own default.
        ``tools``: the functions the model may call, written into the prompt by its template. ``effort``: how hard to
        think, one of ``efforts``; ``None`` takes the template's own default."""
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else arguments_as_objects([dict(m) for m in prompt])
        return self._render(messages, thinking, tools, effort)

    def plain(self, text: str) -> list[int]:
        """The tokens of ``text`` by itself, in no template: what is written for the model in its answer."""
        return self._tokenizer.encode(text, add_special_tokens=False)

    def opening(self, tokens: Sequence[int], thinking: bool | None = None, tools=None, effort: str | None = None) -> int:
        """How many of the last of ``tokens`` (as ``encode`` wrote them, asked the same way) open the answer: the marks
        that give the model its turn. The next request of the conversation may have another message in their place, so a
        prompt kept to go on from is kept as it stood before them. 0 where the format does not show it."""
        key = (thinking, bool(tools), effort)
        marks = self._opens.get(key)
        if marks is None:
            # A message, and the same with another after it: they part where the first gives the model its turn. (A mark
            # that begins any message, "<|im_start|>", is before that: it is there whatever comes next.)
            asked = {"role": "user", "content": "?"}
            try:
                one, two = (self._render(said, thinking, tools, effort) for said in ([asked], [asked, asked]))
                stays = next((n for n, (a, b) in enumerate(zip(one, two)) if a != b), min(len(one), len(two)))
                marks = tuple(one[stays:])
            except ValueError:  # (a format that takes no two messages of the user's in a row)
                marks = ()
            self._opens[key] = marks
        return len(marks) if marks and tuple(tokens[-len(marks):]) == marks else 0

    def begins(self, prompt, tokens: Sequence[int], thinking: bool | None = None, tools=None, effort: str | None = None) -> int:
        """How many of the first of ``tokens`` (``prompt`` as ``encode`` wrote it, asked the same way) another conversation
        with the same instructions and tools begins with: all that comes before its first message of the user's. 0 where
        the format does not show it."""
        said = [] if isinstance(prompt, str) else [dict(m) for m in prompt]
        before = said[:next((n for n, m in enumerate(said) if m["role"] == "user"), len(said))]
        if any(m["role"] not in ("system", "developer") for m in before):
            return 0  # (it goes on from something else than instructions: no other conversation begins so)
        # A tool asks with the same ones all along, thousands of tokens of them: the last few are not written out again.
        key = hashlib.sha256(json.dumps([before, tools, thinking, effort], sort_keys=True, default=str).encode()).digest()
        with self._begun_lock:
            any_begins = self._begun.get(key)
        if any_begins is None:
            try:  # two that part at their first word: what they begin with alike is what any does
                one, two = (self._render([*before, {"role": "user", "content": word}], thinking, tools, effort) for word in ("?", "yes"))
                any_begins = tuple(one[:next((n for n, (a, b) in enumerate(zip(one, two)) if a != b), 0)])
            except ValueError:
                any_begins = ()
        with self._begun_lock:
            self._begun.pop(key, None)  # (put in again as the latest)
            self._begun[key] = any_begins
            while len(self._begun) > 8:
                del self._begun[next(iter(self._begun))]
        return len(any_begins) if tuple(tokens[:len(any_begins)]) == any_begins else 0

    def decode(self, tokens: Sequence[int]) -> str:
        """The marks its template never writes (``unspoken``) spell nothing; every other token, a mark too, its text."""
        return self._tokenizer.decode([t for t in tokens if t not in self._unspoken])

    def spelled(self) -> tuple[list[bytes | None], frozenset[int]] | None:
        """For writing within a grammar (``call_grammar.Masks``): the bytes each token spells, and the model's own
        marks (its special tokens, which spell their text). None where its tokenizer is not one read here."""
        size = len(self._tokenizer)
        special = frozenset(self._tokenizer.all_special_ids) | frozenset(self._tokenizer.added_tokens_decoder)
        pieces = self._tokenizer.convert_ids_to_tokens(list(range(size)))
        backend = getattr(self._tokenizer, "backend_tokenizer", None)
        if backend is None:
            return byte_level(pieces, special)  # (no file to say which: the pieces themselves show whether they are these)

        spelling = spelling_of(json.loads(backend.to_str()).get("decoder"))
        return spelling(pieces, special) if spelling is not None else None


def unspoken(added: Mapping[int, object], template: str) -> frozenset[int]:
    """The tokens a tokenizer calls special whose text its chat template never writes: marks for what a conversation
    here never holds (pictures, sound, a box drawn on a picture). A model that writes one has written no text; the
    marks it is given or writes on purpose (its turns, its thinking, its calls) are in its template, or are not called
    special (Qwen's ``<think>`` and ``<tool_call>``), and are read as their text."""
    return frozenset(t for t, token in added.items() if token.special and token.content not in template)


def _gpt2_characters() -> dict[str, int]:
    """GPT-2's byte-level pieces: each byte written as one printable character (the printable ones as themselves)."""
    shown = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    characters, extra = dict(zip(map(chr, shown), shown)), 0
    for byte in range(256):
        if byte not in shown:
            characters[chr(256 + extra)] = byte
            extra += 1
    return characters


_BYTE_OF = _gpt2_characters()


def byte_level(pieces: Sequence[str | None], special: frozenset[int]) -> tuple[list[bytes | None], frozenset[int]] | None:
    """A byte-level BPE tokenizer's pieces (Qwen's, gpt-oss') as the bytes they spell; a special token spells its
    text. None where a piece that is not special has a character no byte is written as: not such a tokenizer."""
    spelled: list[bytes | None] = []
    for t, piece in enumerate(pieces):
        if piece is None:
            spelled.append(None)
        elif t in special:
            spelled.append(piece.encode())
        else:
            try:
                spelled.append(bytes(_BYTE_OF[c] for c in piece))
            except KeyError:
                return None
    return spelled, special & frozenset(range(len(pieces)))


_ONE_BYTE = re.compile(r"<0x([0-9A-Fa-f]{2})>")


def spaces_marked(pieces: Sequence[str | None], special: frozenset[int]) -> tuple[list[bytes | None], frozenset[int]]:
    """The pieces of a BPE tokenizer that writes a space as ``▁`` and falls back on bytes (Gemma's) as the bytes they
    spell: a piece is its text with every ``▁`` a space, a byte no piece holds is a piece ``<0xHH>``, and a special
    token spells its text. A piece spells the same bytes wherever it stands (nothing is taken off a text's first
    piece, as a sentencepiece decoder would)."""
    spelled: list[bytes | None] = []
    for t, piece in enumerate(pieces):
        if piece is None:
            spelled.append(None)
        elif t in special:
            spelled.append(piece.encode())
        else:
            one = _ONE_BYTE.fullmatch(piece)
            spelled.append(bytes([int(one.group(1), 16)]) if one else piece.replace("▁", " ").encode())
    return spelled, special & frozenset(range(len(pieces)))


Spelling = Callable[[Sequence[str | None], frozenset[int]], tuple[list[bytes | None], frozenset[int]] | None]


def spelling_of(decoder: Mapping | None) -> Spelling | None:
    """Which way a tokenizer's pieces spell bytes, by the decoder its file gives (the ``decoder`` of its
    ``tokenizer.json``): byte-level pieces, or pieces with ``▁`` for a space and bytes to fall back on. None for a
    decoder that is neither: its pieces are not read here."""
    if not isinstance(decoder, Mapping):
        return None
    steps = decoder.get("decoders") if decoder.get("type") == "Sequence" else [decoder]
    kinds = [step.get("type") for step in steps]
    if kinds == ["ByteLevel"]:
        return byte_level
    replaced = steps[0] if kinds == ["Replace", "ByteFallback", "Fuse"] else {}
    if replaced.get("pattern") == {"String": "▁"} and replaced.get("content") == " ":
        return spaces_marked
    return None
