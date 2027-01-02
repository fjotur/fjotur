"""The entry over HTTP in OpenAI's Responses format: what Codex CLI and OpenAI's newer libraries send.

    POST /v1/responses               one request, answered whole or as a stream of events
    POST /v1/responses/input_tokens  how many tokens a request's prompt is, nothing computed

An ``ApiFormat`` of ``entry_http``'s server, beside chat completions: a request is turned into a call of
``Entry.submit`` and the reply into the format's JSON or events, deciding nothing about the work itself. What the
format leaves open, or what this one does otherwise than OpenAI's own service, is settled here:

- Nothing is stored. ``store`` is taken and changes nothing; ``previous_response_id``, ``conversation`` and
  ``background``, which need a response kept here, are refused: a client sends the whole conversation in ``input``
  (Codex does, with ``store`` false).
- ``model``: a model served here, or any name where one model alone is served.
- ``instructions`` and the messages of the ``system`` or ``developer`` role that open ``input`` are one system text, in
  the order they come: some models' templates write one system message, at the start, and refuse any other (Codex
  sends both). One given later is read where it stands as the user's, as in the Anthropic format.
- ``input``: a text (the user's), or items: messages (``input_text`` and ``output_text`` parts; an image or a file is
  said to have been there, in text, as the models served here do not read them), ``function_call`` (with its
  ``namespace``, where it has one), ``function_call_output``, and ``reasoning`` (its text given back as the next
  answer's thinking; ``encrypted_content`` is never made here, and is passed by).
- ``tools``: functions, and ``namespace`` groups of them, each listed for the model as ``<namespace>.<name>`` (a dot
  is not allowed in a function's own name, so no two can meet) and called back with ``name`` and ``namespace``
  apart. Tools of OpenAI's own kinds (``web_search``, ``file_search``, ``code_interpreter``, ``local_shell``,
  ``apply_patch`` and the like) are left out, as nothing here gives the model them, and named in the answer's
  ``tools_not_run``. A ``custom`` (free-form) tool is
  refused: its calls are text, not arguments, and nothing here reads them yet.
- ``tool_choice``: auto, none (the model is not told of the tools), required, or one function by name;
  ``parallel_tool_calls`` false or ``max_tool_calls`` 1: only the first call is given.
- ``reasoning.effort``: low or more asks a model that may think to; left out, none or minimal, it does not (where it
  can be asked not to). Its thinking is given as a ``reasoning`` item with ``reasoning_text``, not a summary.
- ``temperature`` left out is the server's own (0: the best token); a seed is made for every sampled request.
- ``text.format`` other than text, ``top_logprobs`` and a stored ``prompt`` are refused, naming them.
- usage: ``input_tokens`` is the whole prompt, ``input_tokens_details.cached_tokens`` what was not read again (Codex
  adds input and output to know when to compact the conversation, so the prompt is never said shorter than it is).
- A prompt with no room left to answer: 400 with code ``context_length_exceeded``, which Codex reads as a full
  window. No layout standing, or an answer cut short when a machine left: 503, or in a stream ``response.failed``
  with code ``server_is_overloaded``, which clients try again after. A conversation no device had room for, once
  it was waited for (``NoRoomHere``), is said as a full window too, with the device's words in the message: asked
  again it fails again, and what Codex then says (start anew, or clear earlier history) is what helps; told the
  model is at capacity, its person would wait or change models instead.
- A caller that went away: its job is stopped. A stream waited on for its first piece begins after ``WATCH_EVERY``
  seconds and is kept alive with comments.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler

from .contract import Sampling
from .engine import NotOffered
from .entry import Calls, Entry, Thought, TooLong
from .entry_http import _Bad, _Started, _drawn, _interrupted, _send, begin_stream, chunked, ended_at, gone, logged_failure, read_body, submitted, thinking_budget
from .jobs import LineLost, NoRoomHere, Reading

RESPONSES, COUNT = "/v1/responses", "/v1/responses/input_tokens"
PATHS = {RESPONSES: RESPONSES, COUNT: COUNT, "/responses": RESPONSES, "/responses/input_tokens": COUNT}
MOST_BODY = 32 * 2**20  # a coding tool's conversation carries every file read and every output seen since it began
# Fields that change nothing here. Codex sends store, include, prompt_cache_key and client_metadata with every request.
_HARMLESS = {"store", "include", "prompt_cache_key", "prompt_cache_retention", "client_metadata", "metadata", "user",
             "safety_identifier", "service_tier", "truncation", "stream_options"}
_NOT_KEPT = {"previous_response_id": "a response is not kept here; send the whole conversation in input",
             "conversation": "a conversation is not kept here; send the whole of it in input",
             "prompt": "a stored prompt is not kept here; send its text"}
_KNOWN = {"model", "input", "instructions", "stream", "max_output_tokens", "temperature", "top_p", "tools",
          "tool_choice", "parallel_tool_calls", "max_tool_calls", "reasoning", "text", "background", "top_logprobs",
          "thinking_token_budget"} \
    | _HARMLESS | set(_NOT_KEPT)
_COUNTED = _KNOWN - {"stream"}
# Tools of OpenAI's own kinds: left out, as nothing here gives the model them.
_THEIRS = {"web_search", "web_search_preview", "file_search", "code_interpreter", "computer_use_preview", "computer_use",
           "image_generation", "mcp", "local_shell", "shell", "apply_patch", "tool_search"}
UNREAD = "[{kind} here, which this model does not read]"
_THINKS = {"low", "medium", "high", "xhigh"}
_TYPES = {"invalid_request_error": "invalid_request_error", "authentication_error": "invalid_request_error",
          "not_found_error": "invalid_request_error", "server_error": "server_error"}
_CODES = {"authentication_error": "invalid_api_key", "not_found_error": "model_not_found"}


class ResponsesApi:
    """``ApiFormat`` for OpenAI's Responses. ``kind`` and ``equivalence``: what its requests are taken as (the format
    has no place for them); ``temperature``: the one a request that says none is drawn at; ``clock``: seconds, for
    ``created_at``."""

    api = "responses"

    def __init__(self, entry: Entry, models: Sequence[str], *, kind: str, equivalence: str, new_seed: Callable[[], int],
                 clock: Callable[[], float], temperature: float = 0.0) -> None:
        self._entry, self._models, self._kind, self._equivalence = entry, list(models), kind, equivalence
        self._new_seed, self._clock, self._temperature = new_seed, clock, temperature

    def serves(self, path: str) -> bool:
        return path in PATHS or path.startswith(RESPONSES + "/")

    def answers(self, path: str) -> bool:
        return PATHS.get(path) == RESPONSES

    def handle(self, http: BaseHTTPRequestHandler, path: str) -> None:
        if path not in PATHS:
            raise _Bad(404, f"nothing at {path}: a response is not kept here", "not_found_error")
        if http.command != "POST":
            raise _Bad(404, f"nothing at {http.command} {path}", "not_found_error")
        request = read_body(http, MOST_BODY)
        if PATHS[path] == COUNT:
            return self._count(http, request)
        self._respond(http, request)

    def error(self, status: int, message: str, kind: str, code: str | None = None, why=None) -> tuple[int, dict]:
        if isinstance(why, TooLong):
            code = "context_length_exceeded"
        elif isinstance(why, NoRoomHere):
            status, kind, code = 400, "invalid_request_error", "context_length_exceeded"
        elif isinstance(why, LineLost) or (status == 503 and code != "outside"):
            code = "server_is_overloaded"
        return status, {"error": {"message": message, "type": _TYPES.get(kind, kind), "param": None,
                                  "code": code or _CODES.get(kind)}}

    def refused_in_stream(self, status: int, body: dict) -> bytes:
        """``response.failed``, the one event Codex reads a failed stream from: by its code it says the model is at
        capacity, or that the conversation outgrew the window, at once; an ``error`` event it takes for a stream
        cut off, retries five times and then says only that."""
        said = body.get("error") or {}
        failed = {"id": "resp_refused", "object": "response", "status": "failed", "output": [], "usage": None,
                  "error": {"code": said.get("code") or "server_error", "message": said.get("message", "")}}
        data = json.dumps({"type": "response.failed", "sequence_number": 0, "response": failed}, ensure_ascii=False)
        return f"event: response.failed\ndata: {data}\n\n".encode()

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

    def _asked(self, request: dict, known: set) -> tuple[str, list, list | None, str | dict, bool, bool | None, list, dict]:
        """What a request asks, as ``Entry.submit`` takes it: (model, messages, tools, tool_choice, one call only,
        thinking, the tools left out as OpenAI runs them, each listed name's (namespace, name))."""
        unknown = sorted(set(request) - known)
        if unknown:
            raise _Bad(400, f"fields not known here: {unknown}")
        for name, why in _NOT_KEPT.items():
            if request.get(name) is not None:
                raise _Bad(400, f"{name}: {why}")
        if request.get("background"):
            raise _Bad(400, "background: a response is not kept here to be fetched later; send it without background")
        if request.get("top_logprobs"):
            raise _Bad(400, "top_logprobs: not given here; leave it out")
        text = request.get("text")
        if text is not None and (not isinstance(text, dict)
                                 or (text.get("format") or {"type": "text"}).get("type") != "text"):
            raise _Bad(400, "text: a format the answer is held to is not built here; leave format out, or text")
        truncation = request.get("truncation", "disabled")
        if truncation != "disabled":
            raise _Bad(400, "truncation: nothing is left out of a conversation here; send disabled, or leave it out")
        model = self._model(request)
        tools, choice, one_call, dropped, named = _tools(request.get("tools"), request.get("tool_choice"))
        if request.get("parallel_tool_calls", True) is False or request.get("max_tool_calls") == 1:
            one_call = True
        messages = _conversation(request.get("instructions"), request.get("input"), named)
        reasoning = request.get("reasoning")
        if reasoning is not None and not isinstance(reasoning, dict):
            raise _Bad(400, "reasoning is {effort, summary}")
        asks = (reasoning or {}).get("effort") in _THINKS
        thinks = self._entry.thinks(model)
        said = True if asks and thinks is not None else False if not asks and thinks == "optional" else None
        return model, messages, tools, choice, one_call, said, dropped, named

    def _count(self, http: BaseHTTPRequestHandler, request: dict) -> None:
        model, messages, tools, _, _, thinking, _, _ = self._asked(request, _COUNTED)
        tokens, _ = self._entry.count(model, messages, thinking, tools)
        _send(http, 200, {"object": "response.input_tokens", "input_tokens": tokens})

    def _respond(self, http: BaseHTTPRequestHandler, request: dict) -> None:
        model, messages, tools, choice, one_call, thinking, dropped, named = self._asked(request, _KNOWN)
        limit, stream = request.get("max_output_tokens"), request.get("stream", False)
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
            raise _Bad(400, "max_output_tokens: a whole number, 1 or more")
        if not isinstance(stream, bool):
            raise _Bad(400, "stream must be true or false")
        temperature = request.get("temperature")
        temperature = self._temperature if temperature is None else temperature
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
            raise _Bad(400, "temperature must be a number from 0 to 2")
        drawn = _drawn({k: request[k] for k in ("top_p",) if request.get(k) is not None}, temperature)
        seed, budget = self._new_seed() if temperature > 0 else None, thinking_budget(request)

        def submit(sampling):
            def put():
                return self._entry.submit(
                    model, messages, kind=self._kind, equivalence=self._equivalence, max_tokens=limit, sampling=sampling,
                    thinking=thinking, via=http.via, caller=http.caller, **({"tools": tools} if tools else {}),
                    **({"tool_choice": choice} if tools and choice != "auto" else {}),
                    **({"thinking_limit": budget} if budget is not None else {}),
                )
            return _Started(submitted(put, http, lambda: self._entry.warmth(model)) if stream else put(), http)

        def about_of(reply) -> dict:
            return {"id": "resp_" + reply.job, "object": "response", "created_at": int(self._clock()),
                    "model": request["model"], "error": None, "incomplete_details": None,
                    "instructions": request.get("instructions"), "max_output_tokens": limit,
                    "parallel_tool_calls": not one_call, "previous_response_id": None,
                    "reasoning": request.get("reasoning") or {"effort": None, "summary": None}, "store": False,
                    "temperature": temperature, "text": {"format": {"type": "text"}},
                    "tool_choice": request.get("tool_choice", "auto"), "tools": request.get("tools") or [],
                    "top_p": request.get("top_p", 1.0), "truncation": "disabled",
                    "metadata": request.get("metadata") or {}, **({"tools_not_run": dropped} if dropped else {})}

        begun: list = []
        if stream:
            # The first piece may be long in coming (a long prompt is read first): after ``WATCH_EVERY`` seconds of
            # waiting the stream begins, so the client sees an answer has begun and the connection is kept alive.
            http.keep_alive = lambda reply: begun or begun.append(_Events(http, about_of(reply)).begin(reply))
        reply = submit(Sampling(float(temperature), seed, **drawn) if temperature > 0 else Sampling(**drawn))
        if temperature > 0 and not drawn and isinstance(reply.failed, NotOffered):
            reply.close()  # a device that does not sample: its best tokens, as for chat completions
            reply = submit(Sampling())
        about = about_of(reply)
        if stream:
            (begun[0] if begun else _Events(http, about).begin(reply)).run(reply, one_call, named)
        else:
            _whole(http, reply, about, one_call, named)


# -- the request, as the entry takes it

def _text_of(content, where: str) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise _Bad(400, f"{where}: a text, or a list of parts")
    said = []
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in ("input_text", "output_text", "text", "reasoning_text", "summary_text") and isinstance(part.get("text"), str):
            said.append(part["text"])
        elif kind == "refusal" and isinstance(part.get("refusal"), str):
            said.append(part["refusal"])
        elif kind in ("input_image", "input_file", "input_audio"):
            said.append(UNREAD.format(kind={"input_image": "An image", "input_file": "A file", "input_audio": "A sound"}[kind]))
        else:
            raise _Bad(400, f"{where}: a part of type {kind!r} is not read here")
    return "".join(said)


def _listed(call: Mapping) -> str:
    """The name a call made earlier is written with for the model: its namespace's, where it has one."""
    name, space = call.get("name"), call.get("namespace")
    if not isinstance(name, str) or not name:
        raise _Bad(400, "a function_call names its function")
    return f"{space}.{name}" if isinstance(space, str) and space else name


def _conversation(instructions, given, named: Mapping[str, tuple[str | None, str]]) -> list[dict]:
    """The items as the entry takes them (chat completions' messages): one system text at the start, each call made
    an assistant's tool call (calls one after another in one message, with any text and thinking before them), each
    output a tool's message."""
    said: list[dict] = []
    if instructions is not None:
        if not isinstance(instructions, str):
            raise _Bad(400, "instructions: a text")
        if instructions.strip():
            said.append({"role": "system", "content": instructions})
    if isinstance(given, str):
        given = [{"role": "user", "content": given}]
    if not isinstance(given, list) or not given:
        raise _Bad(400, "input: a text, or a list of the conversation's items")
    thought: list[str] = []  # reasoning given back, for the assistant's next message

    def assistant() -> dict:
        """The assistant's message calls are added to: the last one, where nothing came after it."""
        if said and said[-1]["role"] == "assistant" and not thought:
            return said[-1]
        said.append({"role": "assistant", "content": None, **({"reasoning_content": "".join(thought)} if thought else {})})
        thought.clear()
        return said[-1]

    for item in given:
        if not isinstance(item, dict):
            raise _Bad(400, "each item of input is an object")
        kind = item.get("type", "message")
        if kind == "message":
            role, content = item.get("role"), item.get("content")
            if role in ("system", "developer"):
                text = _text_of(content, "a system message's content")
                if not said and not thought:
                    said.append({"role": "system", "content": text})
                elif len(said) == 1 and said[0]["role"] == "system" and not thought:
                    said[0]["content"] += f"\n\n{text}"
                else:  # put into the text at the start, it would change how every earlier turn begins
                    said.append({"role": "user", "content": text})
            elif role == "user":
                said.append({"role": "user", "content": _text_of(content, "a user's message's content")})
            elif role == "assistant":
                text = _text_of(content, "an assistant's message's content")
                said.append({"role": "assistant", "content": text,
                             **({"reasoning_content": "".join(thought)} if thought else {})})
                thought.clear()
            else:
                raise _Bad(400, "a message is the user's, the assistant's, the system's or the developer's")
        elif kind == "function_call":
            made = item.get("call_id")
            if not isinstance(made, str) or not made:
                raise _Bad(400, "a function_call has a call_id")
            arguments = item.get("arguments", "")
            if not isinstance(arguments, str):
                raise _Bad(400, "a function_call's arguments are a text (JSON)")
            message = assistant()
            message.setdefault("tool_calls", []).append(
                {"id": made, "type": "function", "function": {"name": _listed(item), "arguments": arguments}})
        elif kind == "function_call_output":
            answered = item.get("call_id")
            if not isinstance(answered, str) or not answered:
                raise _Bad(400, "a function_call_output says which call it answers (call_id)")
            said.append({"role": "tool", "tool_call_id": answered, "content": _text_of(item.get("output", ""), "a function_call_output")})
        elif kind == "reasoning":
            parts = item.get("content") or item.get("summary") or []
            thought.append(_text_of(parts, "a reasoning item"))
        elif kind == "item_reference":
            raise _Bad(400, "item_reference: an item is not kept here; send the item itself")
        else:
            raise _Bad(400, f"an input item of type {kind!r} is not read here")
    for message in said:
        if message["role"] == "assistant" and message["content"] is None and not message.get("tool_calls"):
            message["content"] = ""
    return said


def _function(tool: Mapping, space: str | None, about: str = "") -> dict:
    name = tool.get("name")
    if not isinstance(name, str) or not name or "." in name:
        raise _Bad(400, "each function has a name, without a dot")
    description = tool.get("description") or ""
    if space and about:
        description = f"{about} {description}".strip()
    return {"type": "function", "function": {"name": f"{space}.{name}" if space else name, "description": description,
                                             "parameters": tool.get("parameters") or {"type": "object", "properties": {}}}}


def _tools(tools, choice) -> tuple[list | None, str | dict, bool, list[str], dict[str, tuple[str | None, str]]]:
    """The client's own functions as chat completions' tools, in order of their names (so that the order a client
    lists them in does not change how the prompt begins); what the model is held to; whether one call only; the names
    of those left out, as OpenAI runs them; and each listed name's (namespace, name)."""
    if tools is not None and not isinstance(tools, list):
        raise _Bad(400, "tools: a list")
    own, dropped = [], []
    for tool in tools or ():
        kind = tool.get("type") if isinstance(tool, dict) else None
        if kind == "function":
            own.append(_function(tool, None))
        elif kind == "namespace":
            space, inner = tool.get("name"), tool.get("tools")
            if not isinstance(space, str) or not space or "." in space or not isinstance(inner, list):
                raise _Bad(400, "a namespace has a name, without a dot, and a list of tools")
            for each in inner:
                if not isinstance(each, dict) or each.get("type", "function") != "function":
                    raise _Bad(400, f"namespace {space}: only functions are read here")
                own.append(_function(each, space, tool.get("description") or ""))
        elif kind == "custom":
            raise _Bad(400, f"tools: a custom tool ({tool.get('name')!r}) is called with free text, which is not read "
                            "here yet; give it as a function")
        elif kind in _THEIRS:
            dropped.append(str(tool.get("name") or kind))
        else:
            raise _Bad(400, f"tools: a tool of type {kind!r} is not read here")
    own.sort(key=lambda t: t["function"]["name"])
    named = {t["function"]["name"]: tuple(t["function"]["name"].split(".", 1)) if "." in t["function"]["name"]
             else (None, t["function"]["name"]) for t in own}
    choice = "auto" if choice is None else choice
    if choice == "none" or not own:
        if choice == "required" or isinstance(choice, dict):
            raise _Bad(400, "tool_choice asks for a call, and there are no tools to call")
        return None, "auto", False, dropped, named
    if choice in ("auto", "required"):
        return own, choice, False, dropped, named
    if isinstance(choice, dict) and choice.get("type") == "function" and isinstance(choice.get("name"), str):
        listed = choice["name"] if not choice.get("namespace") else f"{choice['namespace']}.{choice['name']}"
        return own, {"type": "function", "function": {"name": listed}}, False, dropped, named
    raise _Bad(400, "tool_choice is auto, none, required or {type: function, name}")


# -- the reply, as the format gives it

def _usage(reply) -> dict:
    prompt = reply.prompt_tokens
    cached = max(0, min(getattr(reply, "cached_tokens", 0), prompt))
    return {"input_tokens": prompt, "input_tokens_details": {"cached_tokens": cached}, "output_tokens": reply.tokens,
            "output_tokens_details": {"reasoning_tokens": 0, **ended_at(reply)}, "total_tokens": prompt + reply.tokens}


def _call_item(call: Mapping, named: Mapping[str, tuple[str | None, str]], status: str = "completed") -> dict:
    listed = call["function"]["name"]
    space, name = named.get(listed, (None, listed))
    return {"type": "function_call", "id": "fc_" + call["id"], "call_id": call["id"], "name": name,
            **({"namespace": space} if space else {}), "arguments": call["function"]["arguments"] or "{}", "status": status}


def _ended(reply, calls: list) -> tuple[str, dict | None]:
    if reply.hit_the_limit and not calls:
        return "incomplete", {"reason": "max_output_tokens"}
    return "completed", None


def _whole(http: BaseHTTPRequestHandler, reply, about: dict, one_call: bool, named: Mapping) -> None:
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
    except LineLost as error:  # cut short: asked again, as clients do on an overload (or, with no room, too long)
        status, code = _lost(error)
        kind = "server_error" if status == 503 else "invalid_request_error"
        return _send(http, status, {"error": {"message": f"request {reply.job}: {error.brief}", "type": kind, "param": None, "code": code},
                                    "interrupted": _interrupted(error)})
    except NotOffered as error:
        return _send(http, 400, {"error": {"message": f"request {reply.job}: {error}", "type": "invalid_request_error",
                                           "param": None, "code": None}})
    except OSError:
        return  # the caller went away while a piece was awaited: its job was stopped
    except Exception:
        logged_failure(reply.job)
        return _send(http, 500, {"error": {"message": f"request {reply.job} failed", "type": "server_error",
                                           "param": None, "code": None}})
    finally:
        reply.close()
    job = reply.job
    output = ([{"type": "reasoning", "id": "rs_" + job, "summary": [],
                "content": [{"type": "reasoning_text", "text": "".join(thought)}]}] if thought else []) + \
        ([{"type": "message", "id": "msg_" + job, "role": "assistant", "status": "completed",
           "content": [{"type": "output_text", "text": "".join(text), "annotations": []}]}] if text or not calls else []) + \
        [_call_item(call, named) for call in calls]
    status, incomplete = _ended(reply, calls)
    _send(http, 200, {**about, "status": status, "incomplete_details": incomplete, "output": output,
                      "output_text": "".join(text), "usage": _usage(reply)})


class _Events:
    """One stream's events, each with its ``sequence_number``; the items as they are written, each opened and closed
    as the format says (``output_item.added``, its parts, ``output_item.done``)."""

    def __init__(self, http: BaseHTTPRequestHandler, about: dict) -> None:
        self._http, self.about, self._number, self._output = http, about, 0, []
        self._open: dict | None = None  # the item being written: {"item", "index", "text"}

    def send(self, kind: str, data: Mapping) -> None:
        chunked(self._http, f"event: {kind}\ndata: {json.dumps({'type': kind, 'sequence_number': self._number, **data}, ensure_ascii=False)}\n\n".encode())
        self._number += 1

    def begin(self, reply) -> _Events:
        """The stream's headers and its ``response.created``, before any piece of the answer."""
        begin_stream(self._http)
        begun = {**self.about, "status": "in_progress", "output": [], "usage": None}
        self.send("response.created", {"response": begun})
        self.send("response.in_progress", {"response": begun})
        return self

    def _close(self) -> None:
        if self._open is None:
            return
        item, index, text = self._open["item"], self._open["index"], "".join(self._open["text"])
        if item["type"] == "message":
            part = {"type": "output_text", "text": text, "annotations": []}
            self.send("response.output_text.done", {"item_id": item["id"], "output_index": index, "content_index": 0, "text": text})
            self.send("response.content_part.done", {"item_id": item["id"], "output_index": index, "content_index": 0, "part": part})
            item = {**item, "status": "completed", "content": [part]}
        elif item["type"] == "reasoning":
            self.send("response.reasoning_text.done", {"item_id": item["id"], "output_index": index, "content_index": 0, "text": text})
            item = {**item, "content": [{"type": "reasoning_text", "text": text}]}
        self.send("response.output_item.done", {"output_index": index, "item": item})
        self._output.append(item)
        self._open = None

    def _item(self, kind: str, job: str) -> dict:
        """The item of ``kind`` being written, opened if another was."""
        if self._open is not None and self._open["item"]["type"] == kind:
            return self._open
        self._close()
        index = len(self._output)
        if kind == "message":
            item = {"type": "message", "id": f"msg_{job}_{index}", "role": "assistant", "status": "in_progress", "content": []}
        else:
            item = {"type": "reasoning", "id": f"rs_{job}_{index}", "summary": [], "content": []}
        self._open = {"item": item, "index": index, "text": []}
        self.send("response.output_item.added", {"output_index": index, "item": item})
        if kind == "message":
            self.send("response.content_part.added", {"item_id": item["id"], "output_index": index, "content_index": 0,
                                                      "part": {"type": "output_text", "text": "", "annotations": []}})
        return self._open

    def run(self, reply, one_call: bool, named: Mapping) -> None:
        http, job = self._http, reply.job
        try:
            calls: list = []
            try:
                for piece in reply:
                    if isinstance(piece, Reading):
                        continue  # the stream has begun: kept alive with comments while the prompt is read
                    if isinstance(piece, Thought):
                        open_ = self._item("reasoning", job)
                        open_["text"].append(piece.text)
                        self.send("response.reasoning_text.delta", {"item_id": open_["item"]["id"], "output_index": open_["index"],
                                                                    "content_index": 0, "delta": piece.text})
                    elif isinstance(piece, Calls):
                        calls = piece.calls[:1] if one_call else piece.calls
                        self._close()
                        for call in calls:
                            index, item = len(self._output), _call_item(call, named)
                            self.send("response.output_item.added", {"output_index": index, "item": {**item, "arguments": "", "status": "in_progress"}})
                            self.send("response.function_call_arguments.delta", {"item_id": item["id"], "output_index": index, "delta": item["arguments"]})
                            self.send("response.function_call_arguments.done", {"item_id": item["id"], "output_index": index,
                                                                                 "name": item["name"], "arguments": item["arguments"]})
                            self.send("response.output_item.done", {"output_index": index, "item": item})
                            self._output.append(item)
                    elif piece:
                        open_ = self._item("message", job)
                        open_["text"].append(piece)
                        self.send("response.output_text.delta", {"item_id": open_["item"]["id"], "output_index": open_["index"],
                                                                 "content_index": 0, "delta": piece, "logprobs": []})
            except OSError:
                raise
            except Exception as error:  # noqa: BLE001 - the stream has begun: said in it, and asked again by the client
                overloaded = isinstance(error, LineLost)
                if not overloaded:
                    logged_failure(job)
                failed = {"code": _lost(error)[1] if overloaded else "server_error",
                          "message": f"request {job}: {error.brief}" if overloaded else f"request {job} failed"}
                self.send("response.failed", {"response": {**self.about, "status": "failed", "error": failed,
                                                           "output": self._output, "usage": _usage(reply),
                                                           **({"interrupted": _interrupted(error)} if overloaded else {})}})
                http.wfile.write(b"0\r\n\r\n")
                return
            if not self._output and self._open is None and not calls:
                self._item("message", job)  # an empty answer is still a message
            self._close()
            status, incomplete = _ended(reply, calls)
            self.send("response.completed" if status == "completed" else "response.incomplete",
                      {"response": {**self.about, "status": status, "incomplete_details": incomplete,
                                    "output": self._output, "usage": _usage(reply)}})
            http.wfile.write(b"0\r\n\r\n")
        except OSError:
            pass  # the caller went away
        finally:
            reply.close()  # stops the job if the answer was not read to its end
            http.close_connection = True


def _lost(error: LineLost) -> tuple[int, str]:
    """A lost line's status and code: no room for the conversation is a full window, anything else an overload."""
    return (400, "context_length_exceeded") if isinstance(error, NoRoomHere) else (503, "server_is_overloaded")
