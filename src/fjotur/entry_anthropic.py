"""The entry over HTTP in Anthropic's Messages format: what Claude Code and Anthropic's own libraries send.

    POST /v1/messages                one request, answered whole or as a stream of events
    POST /v1/messages/count_tokens   how many tokens a request's prompt is, nothing computed

An ``ApiFormat`` of ``entry_http``'s server, beside OpenAI's: a request is turned into a call of ``Entry.submit`` and
the reply into the format's JSON or events, deciding nothing about the work itself. What the format leaves open, or
what this one does otherwise than Anthropic's own service, is settled here:

- ``model``: a model served here, or any name where one model alone is served (Claude Code sends Claude's names,
  and a smaller one for its side requests: titles, summaries).
- ``system``: a text, or text blocks joined. A line ``x-anthropic-billing-header: ...`` is left out: it changes with
  every request, so with it a conversation's next turn would never begin as the last one did, and nothing kept of
  the last one would be taken up (``starts``). ``cache_control`` marks are passed by: what is kept is decided here.
- A ``system`` message mid-conversation (not Anthropic's, but sent by some clients) is read where it stands as the
  user's: put into the system text at the start, it would change how every earlier turn begins.
- Content blocks: text; an assistant's ``tool_use`` (a call), ``thinking`` (given back as its thinking; the signature
  is not checked) and ``redacted_thinking`` (left out); a user's ``tool_result`` (a tool's answer; an error said so
  in its text). An image or a document is not read by the models served here: it is said to have been there, in
  text, so a conversation that once held one goes on. Any other block is refused, naming it.
- ``tools``: the client's own (``input_schema`` is the parameters), given to the model in order of their names, so
  that the order a client lists them in does not change how the prompt begins (Claude Code's changes from one turn
  to the next). Tools that run on Anthropic's side (a ``type`` other than "custom": web search, code execution,
  tool search) are left out, as nothing here runs them, and named in the answer's ``tools_not_run``.
- A tool marked ``defer_loading`` is not listed for the model, but its calls are allowed and read: Claude Code lists
  only a placeholder so at first, and loads a tool with its own ToolSearch, whose answer is a ``tool_reference``
  block naming it. The tool's definition is written there, where the search answered, so the model learns of it at
  that point of the conversation and its beginning stays as it was.
- ``context_management`` and ``output_config``'s ``effort`` (Claude Code sends both with every request) change
  nothing here; ``output_config``'s ``format`` would, and is refused.
- ``tool_choice``: auto; any (a call is required); tool (that one); none (the model is not told of the tools);
  ``disable_parallel_tool_use``: only the first call is given.
- ``thinking``: "enabled" or "adaptive" asks a model that may think to; left out or "disabled", it does not (where
  it can be asked not to): side requests are answered without thinking. ``budget_tokens`` is the most the thinking may
  be: at that length it is ended for the model, which goes on with its answer. One that leaves next to nothing of
  ``max_tokens`` for the answer (``NO_ROOM``), or is more, is a tool's way of saying none, and is taken as not given
  (Claude Code's documents say it sends one less than ``max_tokens`` where the length is fixed; for the models served
  here 2.1.355 sends "adaptive", whatever is set). Anthropic's least of 1,024 is not asked for.
- ``temperature`` left out is Anthropic's 1 (the server's setting); a seed is made for every sampled request, as
  for OpenAI's. Where the model's engine does not sample, the best token is taken, as for OpenAI's.
- ``stop_sequences``: as OpenAI's ``stop`` (at most 4); ``stop_reason`` says which one.
- usage: ``input_tokens`` is the prompt but for what was not read again (``cache_read_input_tokens``, the line having
  begun from a beginning it kept), and never 0 (Claude Code takes 0 for "not said" and counts the prompt twice).
  Nothing is said to be written to a cache (``cache_creation_input_tokens`` 0). A stream says them in
  ``message_start`` as known when it begins, and in ``message_delta`` as they ended: the same, unless the stream
  began while the prompt was still awaited (below), when what was not read again may not be known yet.
- A prompt with no room left to answer is refused as Anthropic words it, "prompt is too long: N tokens > M
  maximum": Claude Code makes the conversation shorter on that, where on other words it tries again.
- No layout standing (the pool cannot take work now): 529, ``overloaded_error``, which clients try again after.
- An answer cut short when a machine left: an ``error`` event (a stream) or 529 (whole), so the client asks again.
- A caller that went away: its job is stopped, also while a long prompt is read (``entry_http._Started``). A stream
  waited on for its first piece begins after ``WATCH_EVERY`` seconds (its ``message_start`` says the usage as known
  then), and is kept alive with comments.
- A body may be up to 32 MB, as Anthropic takes: a coding tool sends every file read and every image shown again.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler

from .contract import Sampling
from .engine import NotOffered
from .entry import Calls, Entry, Refused, StopAt, Thought, TooLong
from .entry_http import MOST_STOPS, _Bad, _Started, _drawn, _interrupted, _send, begin_stream, error_event, chunked, gone, logged_failure, read_body, submitted
from .jobs import LineLost, Reading

MESSAGES, COUNT = "/v1/messages", "/v1/messages/count_tokens"
PATHS = {MESSAGES: MESSAGES, COUNT: COUNT, "/messages": MESSAGES, "/messages/count_tokens": COUNT}
BILLING = re.compile(r"^x-anthropic-billing-header:[^\n]*\n?", re.MULTILINE)
# Anthropic's own limit: a coding tool's conversation carries every file read and every image shown since it began,
# and one screenshot is more than the 4 MB a chat completions request may be.
MOST_BODY = 32 * 2**20
NO_ROOM = 1024  # a budget that leaves less than this of the answer's limit, and less than an eighth of it, is no budget
# Fields that change nothing here. Claude Code sends context_management (to clear old thinking, which nothing here
# keeps) and output_config's effort with every request; output_config's format would change the answer and is refused.
_HARMLESS = {"metadata", "service_tier", "anthropic_version", "cache_control", "context_management", "output_config"}
_KNOWN = {"model", "messages", "system", "max_tokens", "temperature", "top_p", "top_k", "stop_sequences", "stream",
          "tools", "tool_choice", "thinking"} | _HARMLESS
_COUNTED = {"model", "messages", "system", "tools", "tool_choice", "thinking"} | _HARMLESS
UNREAD = "[{kind} here, which this model does not read]"
_ERRORS = {"invalid_request_error": "invalid_request_error", "authentication_error": "authentication_error",
           "not_found_error": "not_found_error", "server_error": "api_error"}


class AnthropicMessages:
    """``ApiFormat`` for Anthropic's Messages. ``kind`` and ``equivalence``: what its requests are taken as (the
    format has no place for them); ``temperature``: the one a request that says none is drawn at."""

    api = "anthropic"

    def __init__(self, entry: Entry, models: Sequence[str], *, kind: str, equivalence: str, new_seed: Callable[[], int],
                 temperature: float = 1.0) -> None:
        self._entry, self._models, self._kind, self._equivalence = entry, list(models), kind, equivalence
        self._new_seed, self._temperature = new_seed, temperature

    def serves(self, path: str) -> bool:
        return path in PATHS

    def answers(self, path: str) -> bool:
        return PATHS.get(path) == MESSAGES

    def handle(self, http: BaseHTTPRequestHandler, path: str) -> None:
        if http.command != "POST":
            raise _Bad(404, f"nothing at {http.command} {path}", "not_found_error")
        request = read_body(http, MOST_BODY)
        if PATHS[path] == COUNT:
            return self._count(http, request)
        self._messages(http, request)

    def error(self, status: int, message: str, kind: str, code: str | None = None, why=None) -> tuple[int, dict]:
        if isinstance(why, TooLong):
            message = f"prompt is too long: {why.tokens} tokens > {why.context} maximum ({why})"
        if isinstance(why, LineLost) or (status == 503 and code != "outside"):
            status, kind = 529, "overloaded_error"
        elif status == 404:
            kind = "not_found_error"
        return status, {"type": "error", "error": {"type": _ERRORS.get(kind, kind), "message": message}}

    def refused_in_stream(self, status: int, body: dict) -> bytes:
        return error_event(body)  # as Anthropic's API ends a stream it cannot finish

    # -- a request

    def _model(self, request: dict) -> str:
        model = request.get("model")
        if not isinstance(model, str) or not model:
            raise _Bad(400, "model: the model to answer, by name")
        if model in self._models:
            return model
        if len(self._models) == 1:
            return self._models[0]
        raise _Bad(404, f"model: {model!r} is not served here; one of {self._models}", "not_found_error")

    def _asked(self, request: dict, known: set) -> tuple[str, list, list | None, str | dict, bool, bool | None, list, frozenset]:
        """What a request asks, as ``Entry.submit`` takes it: (model, messages, tools, tool_choice, one call only,
        thinking, the tools left out as Anthropic runs them, the tools not listed for the model)."""
        unknown = sorted(set(request) - known)
        if unknown:
            raise _Bad(400, f"fields not known here: {unknown}")
        output = request.get("output_config")
        if output is not None and (not isinstance(output, dict) or output.get("format") is not None):
            raise _Bad(400, "output_config: a format the answer is held to is not built here; leave format out")
        model = self._model(request)
        tools, choice, one_call, dropped, unlisted = _tools(request.get("tools"), request.get("tool_choice"))
        messages = _conversation(request.get("system"), request.get("messages"), _defined(request.get("tools")))
        thinking = request.get("thinking")
        if thinking is not None and (not isinstance(thinking, dict)
                                     or thinking.get("type") not in ("enabled", "disabled", "adaptive")):
            raise _Bad(400, "thinking is {type: enabled, budget_tokens}, {type: adaptive} or {type: disabled}")
        asks = (thinking or {}).get("type") in ("enabled", "adaptive")
        thinks = self._entry.thinks(model)
        said = True if asks and thinks is not None else False if not asks and thinks == "optional" else None
        return model, messages, tools, choice, one_call, said, dropped, unlisted

    @staticmethod
    def _budget(request: dict, limit: int) -> int | None:
        thinking = request.get("thinking") or {}
        budget = thinking.get("budget_tokens") if thinking.get("type") == "enabled" else None
        if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int) or budget < 0):
            raise _Bad(400, "thinking.budget_tokens: a whole number, 0 or more")
        return None if budget is None or limit - budget < min(NO_ROOM, limit / 8) else budget

    def _count(self, http: BaseHTTPRequestHandler, request: dict) -> None:
        model, messages, tools, _, _, thinking, _, unlisted = self._asked(request, _COUNTED)
        shown = [t for t in tools or () if t["function"]["name"] not in unlisted]
        tokens, _ = self._entry.count(model, messages, thinking, shown or None)
        _send(http, 200, {"input_tokens": tokens})

    def _messages(self, http: BaseHTTPRequestHandler, request: dict) -> None:
        model, messages, tools, choice, one_call, thinking, dropped, unlisted = self._asked(request, _KNOWN)
        limit, stream = request.get("max_tokens"), request.get("stream", False)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise _Bad(400, "max_tokens: a whole number, 1 or more")
        if not isinstance(stream, bool):
            raise _Bad(400, "stream must be true or false")
        temperature = request.get("temperature", self._temperature)
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
            raise _Bad(400, "temperature must be a number from 0 to 2")
        drawn = _drawn({k: request[k] for k in ("top_k", "top_p") if k in request}, temperature)
        stops = request.get("stop_sequences")
        if stops is not None and (not isinstance(stops, list) or len(stops) > MOST_STOPS
                                  or not all(isinstance(s, str) and s for s in stops)):
            raise _Bad(400, f"stop_sequences is a list of at most {MOST_STOPS} strings, none empty")
        seed, budget = self._new_seed() if temperature > 0 else None, self._budget(request, limit)

        def submit(sampling):
            def put():
                return self._entry.submit(
                    model, messages, kind=self._kind, equivalence=self._equivalence, max_tokens=limit, sampling=sampling,
                    thinking=thinking, via=http.via, caller=http.caller, **({"tools": tools} if tools else {}),
                    **({"tool_choice": choice} if tools and choice != "auto" else {}),
                    **({"unlisted": unlisted} if tools and unlisted else {}),
                    **({"thinking_limit": budget} if budget is not None else {}),
                )
            return _Started(submitted(put, http, lambda: self._entry.warmth(model)) if stream else put(), http)

        def about_of(reply) -> dict:
            return {"id": "msg_" + reply.job, "type": "message", "role": "assistant", "model": request["model"],
                    **({"tools_not_run": dropped} if dropped else {})}

        begun: list = []
        if stream:
            # The first piece may be long in coming (a long prompt is read first): after ``WATCH_EVERY`` seconds of
            # waiting the stream begins, so the client sees an answer has begun and the connection is kept alive.
            http.keep_alive = lambda reply: begun or begun.append(_begin(http, about_of(reply), reply))
        reply = submit(Sampling(float(temperature), seed, **drawn) if temperature > 0 else Sampling(**drawn))
        if temperature > 0 and not drawn and isinstance(reply.failed, NotOffered):
            reply.close()  # a device that does not sample: its best tokens, as for OpenAI's
            reply = submit(Sampling())
        if stops:
            reply = StopAt(reply, stops)
        about = about_of(reply)
        if stream:
            _stream(http, reply, about, one_call, begun=bool(begun))
        else:
            _whole(http, reply, about, one_call)


# -- the request, as the entry takes it

def _loaded(names: list[str], defined: Mapping[str, dict]) -> str:
    """The tools a search loaded (``tool_reference`` blocks: Claude Code's ToolSearch answers with them), written where
    the search's answer is, each with its definition, in the form ToolSearch tells the model its answers come in.
    The model sees a tool there and not where the tools are listed (``defer_loading``), so the conversation's
    beginning stays as it was."""
    return "<functions>\n" + "\n".join(
        f"<function>{json.dumps(defined.get(name, {'name': name, 'missing': 'not among the tools of this request'}), ensure_ascii=False)}</function>"
        for name in names) + "\n</functions>"


def _text_of(content, where: str, defined: Mapping[str, dict] | None = None) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise _Bad(400, f"{where}: a text, or a list of blocks")
    said, loaded = [], []
    for block in content:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind != "tool_reference" and loaded:
            said.append(_loaded(loaded, defined or {}))
            loaded = []
        if kind == "text" and isinstance(block.get("text"), str):
            said.append(block["text"])
        elif kind in ("image", "document"):
            said.append(UNREAD.format(kind="An image" if kind == "image" else "A document"))
        elif kind == "tool_reference" and defined is not None and isinstance(block.get("tool_name"), str):
            loaded.append(block["tool_name"])
        else:
            raise _Bad(400, f"{where}: a block of type {kind!r} is not read here")
    if loaded:
        said.append(_loaded(loaded, defined or {}))
    return "\n".join(said) if len(said) > 1 and where == "system" else "".join(said)


def _defined(tools) -> dict[str, dict]:
    """Each of the client's own tools by name, as a search that loads it is answered with (``_loaded``)."""
    return {t["name"]: {"description": t.get("description", ""), "name": t["name"],
                        "parameters": t.get("input_schema") or {"type": "object"}}
            for t in tools or () if isinstance(t, dict) and t.get("type", "custom") == "custom" and isinstance(t.get("name"), str)}


def _conversation(system, messages, defined: Mapping[str, dict] | None = None) -> list[dict]:
    """The messages as the entry takes them (OpenAI's roles): the system text first, without the line that changes
    with every request; each tool result a tool's message, before the user's text that came with it."""
    if not isinstance(messages, list) or not messages:
        raise _Bad(400, "messages: a list of the conversation's turns")
    said: list[dict] = []
    if system is not None:
        text = BILLING.sub("", _text_of(system, "system"))
        if text.strip():
            said.append({"role": "system", "content": text})
    for message in messages:
        role = message.get("role") if isinstance(message, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if role == "system":  # an instruction given mid-conversation: read where it stands, as the user's, so that
            role = "user"     # the system text at the start, and what began from it, stays the same
        if role not in ("user", "assistant"):
            raise _Bad(400, "each message is the user's or the assistant's")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
        if not isinstance(blocks, list):
            raise _Bad(400, "a message's content is a text or a list of blocks")
        if role == "user":
            said.extend(_user(blocks, defined or {}))
        else:
            said.append(_assistant(blocks))
    return said


def _user(blocks: list, defined: Mapping[str, dict]) -> list[dict]:
    said, text = [], []
    for block in blocks:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "tool_result":
            answered = block.get("tool_use_id")
            if not isinstance(answered, str) or not answered:
                raise _Bad(400, "a tool_result says which tool_use it answers (tool_use_id)")
            result = _text_of(block.get("content", ""), "a tool_result's content", defined)
            if block.get("is_error"):
                result = "Error: " + result
            said.append({"role": "tool", "tool_call_id": answered, "content": result})
        elif kind == "text" and isinstance(block.get("text"), str):
            text.append(block["text"])
        elif kind in ("image", "document"):
            text.append(UNREAD.format(kind="An image" if kind == "image" else "A document"))
        else:
            raise _Bad(400, f"a user's block of type {kind!r} is not read here")
    if text:
        said.append({"role": "user", "content": "".join(text)})
    return said


def _assistant(blocks: list) -> dict:
    text, thought, calls = [], [], []
    for block in blocks:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "text" and isinstance(block.get("text"), str):
            text.append(block["text"])
        elif kind == "thinking" and isinstance(block.get("thinking"), str):
            thought.append(block["thinking"])
        elif kind == "redacted_thinking":
            continue
        elif kind == "tool_use":
            name, made = block.get("name"), block.get("id")
            if not isinstance(name, str) or not isinstance(made, str):
                raise _Bad(400, "a tool_use has an id and a name")
            calls.append({"id": made, "type": "function",
                          "function": {"name": name, "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False)}})
        else:
            raise _Bad(400, f"an assistant's block of type {kind!r} is not read here")
    return {"role": "assistant", "content": "".join(text) if text or not calls else None,
            **({"reasoning_content": "".join(thought)} if thought else {}), **({"tool_calls": calls} if calls else {})}


def _tools(tools, choice) -> tuple[list | None, str | dict, bool, list[str], frozenset]:
    """The client's own tools as OpenAI's functions, in order of their names; what the model is held to; the names
    of those left out, as Anthropic runs them; the names of those marked ``defer_loading``, which are not listed for
    the model (their definitions come into the conversation when a search loads them: ``_loaded``) but may be
    called."""
    if tools is not None and not isinstance(tools, list):
        raise _Bad(400, "tools: a list")
    own, dropped, deferred = [], [], set()
    for tool in tools or ():
        if not isinstance(tool, dict) or tool.get("type", "custom") != "custom":
            dropped.append(str(tool.get("name") or tool.get("type")) if isinstance(tool, dict) else "?")
            continue  # run on Anthropic's side: not here
        name = tool.get("name")
        if not isinstance(name, str) or not name:
            raise _Bad(400, "each tool has a name")
        own.append({"type": "function", "function": {"name": name, "description": tool.get("description", ""),
                                                     "parameters": tool.get("input_schema") or {"type": "object"}}})
        if tool.get("defer_loading"):
            deferred.add(name)
    own.sort(key=lambda t: t["function"]["name"])
    unlisted = frozenset(deferred)
    choice = choice or {"type": "auto"}
    if not isinstance(choice, dict) or choice.get("type") not in ("auto", "any", "tool", "none"):
        raise _Bad(400, "tool_choice is {type: auto}, {type: any}, {type: tool, name} or {type: none}")
    one_call = bool(choice.get("disable_parallel_tool_use"))
    if choice["type"] == "none" or not own:
        if choice["type"] in ("any", "tool"):
            raise _Bad(400, "tool_choice asks for a call, and there are no tools to call")
        return None, "auto", one_call, dropped, unlisted
    if choice["type"] == "any":
        return own, "required", one_call, dropped, unlisted
    if choice["type"] == "tool":
        return own, {"type": "function", "function": {"name": choice.get("name")}}, one_call, dropped, unlisted
    return own, "auto", one_call, dropped, unlisted


# -- the reply, as the format gives it

def _usage(reply) -> dict:
    prompt = reply.prompt_tokens
    cached = max(0, min(getattr(reply, "cached_tokens", 0), prompt - 1))
    return {"input_tokens": prompt - cached, "cache_creation_input_tokens": 0, "cache_read_input_tokens": cached,
            "output_tokens": reply.tokens}


def _uses(calls: list[dict]) -> list[dict]:
    blocks = []
    for call in calls:
        try:
            given = json.loads(call["function"]["arguments"] or "{}")
        except ValueError:
            given = {}
        blocks.append({"type": "tool_use", "id": call["id"], "name": call["function"]["name"], "input": given})
    return blocks


def _stop(reply, calls: list) -> tuple[str, str | None]:
    if calls:
        return "tool_use", None
    if getattr(reply, "stopped", False):
        return "stop_sequence", reply.stopped_by
    return ("max_tokens" if reply.hit_the_limit else "end_turn"), None


def _whole(http: BaseHTTPRequestHandler, reply, about: dict, one_call: bool) -> None:
    text, thought, calls = [], [], []
    try:
        for piece in reply:
            if gone(http):  # the caller went away: the job is stopped, nothing is sent
                reply.close()
                return
            if isinstance(piece, Thought):
                thought.append(piece.text)
            elif isinstance(piece, Calls):
                calls = piece.calls[:1] if one_call else piece.calls
            elif isinstance(piece, str):
                text.append(piece)
    except LineLost as error:  # cut short: asked again, as Anthropic's clients do on an overload
        return _send(http, 529, {"type": "error", "error": {"type": "overloaded_error", "message": f"request {reply.job}: {error.brief}"},
                                 "interrupted": _interrupted(error)})
    except NotOffered as error:
        return _send(http, 400, {"type": "error", "error": {"type": "invalid_request_error", "message": f"request {reply.job}: {error}"}})
    except OSError:
        return  # the caller went away while a piece was awaited: its job was stopped
    except Exception:
        logged_failure(reply.job)
        return _send(http, 500, {"type": "error", "error": {"type": "api_error", "message": f"request {reply.job} failed"}})
    finally:
        reply.close()
    content = ([{"type": "thinking", "thinking": "".join(thought), "signature": ""}] if thought else []) + \
        ([{"type": "text", "text": "".join(text)}] if text or not calls else []) + _uses(calls)
    stop, sequence = _stop(reply, calls)
    _send(http, 200, {**about, "content": content, "stop_reason": stop, "stop_sequence": sequence, "usage": _usage(reply)})


def _event(http: BaseHTTPRequestHandler, kind: str, data: Mapping) -> None:
    chunked(http, f"event: {kind}\ndata: {json.dumps({'type': kind, **data}, ensure_ascii=False)}\n\n".encode())


def _begin(http: BaseHTTPRequestHandler, about: dict, reply) -> bool:
    """A stream's headers and its ``message_start``, before any piece of the answer: its usage is as known then."""
    begin_stream(http)
    _event(http, "message_start", {"message": {**about, "content": [], "stop_reason": None, "stop_sequence": None,
                                               "usage": {**_usage(reply), "output_tokens": 0}}})
    return True


def _stream(http: BaseHTTPRequestHandler, reply, about: dict, one_call: bool, begun: bool = False) -> None:
    """``begun``: the headers and ``message_start`` were sent already, while the first piece was awaited."""
    def send(kind: str, data: Mapping) -> None:
        _event(http, kind, data)

    open_block: list = []  # [index, kind] of the block being written

    def close() -> None:
        if open_block:
            send("content_block_stop", {"index": open_block[0]})
            open_block[1] = None

    def block(kind: str, start: dict) -> int:
        if open_block and open_block[1] == kind:
            return open_block[0]
        index = open_block[0] + 1 if open_block else 0
        close()
        open_block[:] = [index, kind]
        send("content_block_start", {"index": index, "content_block": start})
        return index

    try:
        if not begun:
            _begin(http, about, reply)
        calls: list = []
        try:
            for piece in reply:
                if isinstance(piece, Reading):
                    send("ping", {})
                elif isinstance(piece, Thought):
                    index = block("thinking", {"type": "thinking", "thinking": "", "signature": ""})
                    send("content_block_delta", {"index": index, "delta": {"type": "thinking_delta", "thinking": piece.text}})
                elif isinstance(piece, Calls):
                    calls = piece.calls[:1] if one_call else piece.calls
                    for use in _uses(calls):
                        index = block(use["id"], {**use, "input": {}})
                        send("content_block_delta", {"index": index, "delta": {
                            "type": "input_json_delta", "partial_json": json.dumps(use["input"], ensure_ascii=False)}})
                elif piece:
                    index = block("text", {"type": "text", "text": ""})
                    send("content_block_delta", {"index": index, "delta": {"type": "text_delta", "text": piece}})
        except OSError:
            raise
        except Exception as error:  # noqa: BLE001 - the stream has begun: said in it, and asked again by the client
            overloaded = isinstance(error, LineLost)
            if not overloaded:
                logged_failure(reply.job)
            send("error", {"error": {"type": "overloaded_error" if overloaded else "api_error",
                                     "message": f"request {reply.job}: {error.brief}" if overloaded else f"request {reply.job} failed"},
                           **({"interrupted": _interrupted(error)} if overloaded else {})})
            http.wfile.write(b"0\r\n\r\n")
            return
        close()
        stop, sequence = _stop(reply, calls)
        send("message_delta", {"delta": {"stop_reason": stop, "stop_sequence": sequence}, "usage": _usage(reply)})
        send("message_stop", {})
        http.wfile.write(b"0\r\n\r\n")
    except OSError:
        pass  # the caller went away
    finally:
        reply.close()  # stops the job if the answer was not read to its end
        http.close_connection = True
