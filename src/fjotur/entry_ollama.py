"""The entry over HTTP in Ollama's format: what Open WebUI, n8n and other tools made for a local Ollama send.

    POST /api/chat        a conversation, answered as a stream of JSON lines (or whole, with ``stream: false``)
    POST /api/generate    one prompt, likewise
    GET  /api/tags        the models served here           GET  /api/ps      the same, as loaded
    POST /api/show        what one model is                GET  /api/version the Ollama API these answers follow

An ``ApiFormat`` of ``entry_http``'s server, beside OpenAI's and Anthropic's: a request is turned into a call of
``Entry.submit`` and the reply into Ollama's JSON, deciding nothing about the work itself. What this one does
otherwise than Ollama itself, or leaves out, is settled here:

- The key: Ollama asks for none; the entry does, as for every format (``Authorization: Bearer``). A tool with no
  place for a key cannot reach the entry this way.
- ``model``: a model served here, with or without its tag (the models are listed as ``name:latest``, as Ollama names
  one pulled with no tag); any name where one model alone is served, as for Anthropic's.
- Models are not pulled, made, copied, pushed or deleted here, and nothing is embedded: those paths answer 501.
  ``keep_alive`` changes nothing (what is kept is decided by the pool), nor do the options that say how Ollama
  itself runs a model (``num_ctx``, ``num_gpu``, ``num_thread`` …): a model is served here for the positions it is
  served for, and a prompt longer than they leave room for is refused, where Ollama would cut its beginning.
- ``format`` (an answer held to JSON or a schema), ``raw``, ``suffix``, an earlier answer's ``context`` and the
  options that draw tokens in ways not built here (``mirostat``, ``min_p``, ``typical_p``, a ``repeat_penalty``
  other than 1) are refused, not passed by.
- Sampling: ``temperature`` left out is Ollama's 0.8; ``top_k``, ``top_p``, the penalties, ``seed`` and ``stop``
  as given. Where the model's engine does not sample, the best token is taken, as for the other formats.
- ``num_predict`` left out, or below 0, lets the answer run until the positions end, as Ollama's -1 does.
- ``think``: true (or a level) asks a model that may think to; false, that it not (where it can be asked); left
  out, the model's own way. The thinking comes in the message's ``thinking``, apart from its ``content``.
- Images are not read by the models served here: a message that carried one says so in its text.
- Tool calls are given as Ollama gives them (``function``'s ``arguments`` an object); a tool's answer may name its
  tool (``tool_name``).
- A request with no messages (or an empty prompt) only asks that the model be loaded: it is answered at once, done,
  with ``done_reason`` "load", as Ollama does.
- Durations (``total_duration``, ``prompt_eval_duration``, ``eval_duration``, in nanoseconds) are as measured here,
  from the request to its first piece and to its end; ``load_duration`` is 0.
- An answer cut short (a machine left) is a 503 answered whole, and a stream's last line ``{"error": …}``, without
  the ``done`` line, so that a tool does not take half an answer for a whole one.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler

from .contract import MOST_SEED, Sampling
from .engine import NotOffered
from .entry import Calls, Entry, StopAt, Thought
from .entry_http import MOST_STOPS, _Bad, _drawn, _interrupted, _send, _Started, gone, logged_failure, read_body
from .jobs import LineLost, Reading

VERSION = "0.13.0"  # the Ollama API whose answers these follow (tools may ask for a version before they use one)
TEMPERATURE = 0.8  # Ollama's, where a request says none
UNREAD = "[An image here, which this model does not read]"
_PATHS = {"/api/chat", "/api/generate", "/api/tags", "/api/ps", "/api/show", "/api/version", "/"}
_NOT_HERE = ("/api/pull", "/api/push", "/api/create", "/api/copy", "/api/delete", "/api/blobs", "/api/embed",
             "/api/embeddings")
_HARMLESS = {"keep_alive", "metadata", "truncate", "shift", "stream", "options", "think", "model", "tools"}
_CHAT = {"messages"} | _HARMLESS
_GENERATE = {"prompt", "system", "images"} | _HARMLESS
# Options that say how Ollama runs a model, not what it writes: nothing to do here.
_RUN = {"num_ctx", "num_batch", "num_gpu", "main_gpu", "num_thread", "num_keep", "use_mmap", "use_mlock", "numa",
        "low_vram", "vocab_only", "repeat_last_n", "penalize_newline"}
# Options taken at the value that changes nothing only.
_ONLY = {"mirostat": 0, "min_p": 0, "typical_p": 1, "tfs_z": 1, "repeat_penalty": 1}
_DRAWN = {"temperature", "top_k", "top_p", "presence_penalty", "frequency_penalty", "seed", "num_predict", "stop"}


class OllamaApi:
    """``ApiFormat`` for Ollama's API. ``kind`` and ``equivalence``: what its requests are taken as; ``clock``: the
    time, in seconds (``time.time``), for ``created_at`` and the durations."""

    api = "ollama"

    def __init__(self, entry: Entry, models: Sequence[str], *, kind: str, equivalence: str, new_seed: Callable[[], int],
                 clock: Callable[[], float]) -> None:
        self._entry, self._models, self._kind, self._equivalence = entry, list(models), kind, equivalence
        self._new_seed, self._clock = new_seed, clock

    def serves(self, path: str) -> bool:
        return path in _PATHS or path.startswith(_NOT_HERE)

    def answers(self, path: str) -> bool:
        return path in ("/api/chat", "/api/generate")

    def handle(self, http: BaseHTTPRequestHandler, path: str) -> None:
        if path.startswith(_NOT_HERE):
            raise _Bad(501, f"{path}: models are not pulled, made or embedded here; the pool serves {self._listed()}")
        reads = path in ("/api/chat", "/api/generate", "/api/show")
        if http.command != ("POST" if reads else "GET"):
            raise _Bad(405, f"{http.command} {path}: this path takes {'POST' if reads else 'GET'}")
        if path == "/":
            return _send(http, 200, {"status": "Fjotur is running, with Ollama's API at /api/"})
        if path == "/api/version":
            return _send(http, 200, {"version": VERSION})
        if path in ("/api/tags", "/api/ps"):
            return _send(http, 200, {"models": [self._about(m, path == "/api/ps") for m in self._models]})
        request = read_body(http)
        if path == "/api/show":
            return self._show(http, request)
        self._answer(http, request, chat=path == "/api/chat")

    def error(self, status: int, message: str, kind: str, code: str | None = None, why=None) -> tuple[int, dict]:
        return status, {"error": message}

    def refused_in_stream(self, status: int, body: dict) -> bytes:
        return json.dumps(body).encode() + b"\n"  # a line of its own, as Ollama says an error in a stream

    # -- what is served

    def _listed(self) -> list[str]:
        return [f"{m}:latest" for m in self._models]

    def _about(self, model: str, loaded: bool) -> dict:
        about = {"name": f"{model}:latest", "model": f"{model}:latest", "size": 0, "digest": "",
                 "details": {"format": "", "family": "", "families": None, "parameter_size": "", "quantization_level": ""}}
        if loaded:
            return {**about, "size_vram": 0, "context_length": self._entry.context(model), "expires_at": "0001-01-01T00:00:00Z"}
        return {**about, "modified_at": _when(self._clock())}

    def _model(self, request: dict) -> str:
        model = request.get("model")
        if not isinstance(model, str) or not model:
            raise _Bad(400, "model is required")
        name = model[:-len(":latest")] if model.endswith(":latest") else model
        if name in self._models:
            return name
        if len(self._models) == 1:
            return self._models[0]
        raise _Bad(404, f"model {model!r} not found; one of {self._listed()}")

    def _show(self, http: BaseHTTPRequestHandler, request: dict) -> None:
        model = self._model(request)
        thinks = self._entry.thinks(model)
        _send(http, 200, {"modelfile": "", "parameters": "", "template": "", "details": self._about(model, False)["details"],
                          "model_info": {"general.architecture": "fjotur", "fjotur.context_length": self._entry.context(model)},
                          "capabilities": ["completion", "tools"] + (["thinking"] if thinks else []),
                          "modified_at": _when(self._clock())})

    # -- an answer

    def _answer(self, http: BaseHTTPRequestHandler, request: dict, chat: bool) -> None:
        unknown = sorted(set(request) - (_CHAT if chat else _GENERATE))
        if unknown:
            raise _Bad(400, f"{', '.join(unknown)}: not built here; leave {'it' if len(unknown) == 1 else 'them'} out")
        model = self._model(request)
        messages = _chat(request.get("messages")) if chat else _generate(request)
        stream = request.get("stream", True)
        if not isinstance(stream, bool):
            raise _Bad(400, "stream must be true or false")
        start = self._clock()
        about = {"model": request["model"], "created_at": _when(start)}
        if not messages:  # only asked that the model be loaded: it is
            return _send(http, 200, {**about, **({"message": {"role": "assistant", "content": ""}} if chat else {"response": ""}),
                                     "done_reason": "load", "done": True})
        options = request.get("options") or {}
        if not isinstance(options, dict):
            raise _Bad(400, "options is an object")
        unknown = sorted(set(options) - _RUN - set(_ONLY) - _DRAWN)
        if unknown:
            raise _Bad(400, f"options not known here: {unknown}")
        for name, only in _ONLY.items():
            if options.get(name, only) not in (only, None):
                raise _Bad(400, f"option {name}: only {only} (what changes nothing) is built here")
        temperature = options.get("temperature", TEMPERATURE)
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature < 0:
            raise _Bad(400, "temperature must be a number, 0 or more")
        limit = options.get("num_predict")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int)):
            raise _Bad(400, "num_predict must be a whole number")
        limit = None if limit is None or limit < 0 else limit
        if limit == 0:
            raise _Bad(400, "num_predict 0 asks for no answer")
        seed = options.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < MOST_SEED):
            raise _Bad(400, "seed must be a whole number, 0 or more and below 2**53")
        stops = options.get("stop")
        stops = [stops] if isinstance(stops, str) else stops
        if stops is not None and (not isinstance(stops, list) or len(stops) > MOST_STOPS
                                  or not all(isinstance(s, str) and s for s in stops)):
            raise _Bad(400, f"stop is a list of at most {MOST_STOPS} strings, none empty")
        drawn = _drawn({k: options[k] for k in ("top_k", "top_p", "presence_penalty", "frequency_penalty") if k in options},
                       temperature)
        tools = _tools(request.get("tools")) if chat else None
        thinking = self._thinking(model, request.get("think"))
        if temperature > 0 and seed is None:
            seed = self._new_seed()

        def submit(sampling):
            return _Started(self._entry.submit(model, messages, kind=self._kind, equivalence=self._equivalence,
                                               max_tokens=limit, sampling=sampling, thinking=thinking, via=http.via, caller=http.caller,
                                               **({"tools": tools} if tools else {})), http)

        reply = submit(Sampling(float(temperature), seed, **drawn) if temperature > 0 else Sampling(**drawn))
        if temperature > 0 and not drawn and isinstance(reply.failed, NotOffered):
            reply.close()  # a device that does not sample: its best tokens, as for the other formats
            reply = submit(Sampling())
        if stops:
            reply = StopAt(reply, stops)
        (_stream if stream else _whole)(http, reply, about, chat, start, self._clock)

    def _thinking(self, model: str, think) -> bool | None:
        if think is None:
            return None
        if not isinstance(think, bool) and think not in ("high", "medium", "low"):
            raise _Bad(400, "think is true, false, or a level: high, medium, low")
        thinks = self._entry.thinks(model)
        if think is False:
            return False if thinks == "optional" else None
        if thinks is None:
            raise _Bad(400, f"{model!r} does not support thinking")
        return True


# -- the request, as the entry takes it

def _text(content, images, where: str) -> str:
    if content is None:
        content = ""
    if not isinstance(content, str):
        raise _Bad(400, f"{where}: content is a text")
    if images:
        content = (UNREAD + "\n") * len(images) + content
    return content


def _chat(messages) -> list[dict]:
    if messages is None:
        return []
    if not isinstance(messages, list):
        raise _Bad(400, "messages is a list")
    said = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant", "tool"):
            raise _Bad(400, "each message has a role: system, user, assistant or tool")
        role = message["role"]
        text = _text(message.get("content"), message.get("images"), f"a {role} message")
        if role == "assistant":
            calls = [{"type": "function", "function": {"name": c["function"]["name"], "arguments": _arguments(c["function"])}}
                     for c in _calls(message.get("tool_calls"))]
            thought = message.get("thinking")
            said.append({"role": "assistant", "content": text if text or not calls else None,
                         **({"reasoning_content": thought} if isinstance(thought, str) and thought else {}),
                         **({"tool_calls": calls} if calls else {})})
        elif role == "tool":
            said.append({"role": "tool", "content": text,
                         **({"name": message["tool_name"]} if isinstance(message.get("tool_name"), str) else {})})
        else:
            said.append({"role": role, "content": text})
    return said


def _calls(calls) -> list[dict]:
    if calls is None:
        return []
    if not isinstance(calls, list) or not all(isinstance(c, dict) and isinstance((c.get("function") or {}).get("name"), str)
                                              for c in calls):
        raise _Bad(400, "tool_calls is a list of calls, each a function with its name")
    return calls


def _arguments(function: dict) -> str:
    given = function.get("arguments") or {}
    return given if isinstance(given, str) else json.dumps(given, ensure_ascii=False)


def _generate(request: dict) -> list[dict]:
    for name in ("raw", "suffix", "context", "template", "format"):
        if request.get(name) not in (None, False, "", []):
            raise _Bad(400, f"{name}: not built here; leave it out")
    prompt, system = request.get("prompt"), request.get("system")
    if prompt is not None and not isinstance(prompt, str) or system is not None and not isinstance(system, str):
        raise _Bad(400, "prompt and system are texts")
    if not prompt and not request.get("images"):
        return []
    return ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": _text(prompt, request.get("images"), "the prompt")}]


def _tools(tools) -> list | None:
    if not tools:
        return None
    if not isinstance(tools, list) or not all(isinstance(t, dict) and isinstance((t.get("function") or {}).get("name"), str)
                                              for t in tools):
        raise _Bad(400, "tools is a list of functions, each {type: function, function: {name, description, parameters}}")
    return [{"type": "function", "function": {"name": t["function"]["name"], "description": t["function"].get("description", ""),
                                              "parameters": t["function"].get("parameters") or {"type": "object"}}}
            for t in tools]


# -- the reply, as Ollama gives it

def _when(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _ns(seconds: float) -> int:
    return max(0, int(seconds * 1e9))


def _done(reply, start: float, first: float | None, end: float) -> dict:
    first = end if first is None else first
    return {"done_reason": "length" if reply.hit_the_limit else "stop", "done": True,
            "total_duration": _ns(end - start), "load_duration": 0,
            "prompt_eval_count": reply.prompt_tokens, "prompt_eval_duration": _ns(first - start),
            "eval_count": reply.tokens, "eval_duration": _ns(end - first)}


def _uses(calls: list[dict]) -> list[dict]:
    given = []
    for call in calls:
        try:
            arguments = json.loads(call["function"]["arguments"] or "{}")
        except ValueError:
            arguments = {}
        given.append({"function": {"name": call["function"]["name"], "arguments": arguments}})
    return given


def _piece(chat: bool, text: str = "", thought: str = "", calls: list | None = None) -> dict:
    if not chat:
        return {"response": text, **({"thinking": thought} if thought else {})}
    return {"message": {"role": "assistant", "content": text, **({"thinking": thought} if thought else {}),
                        **({"tool_calls": _uses(calls)} if calls else {})}}


def _whole(http: BaseHTTPRequestHandler, reply, about: dict, chat: bool, start: float, clock) -> None:
    text, thought, calls, first = [], [], [], None
    try:
        for piece in reply:
            if gone(http):  # the caller went away: the job is stopped, nothing is sent
                reply.close()
                return
            if isinstance(piece, Reading):
                continue
            first = clock() if first is None else first
            if isinstance(piece, Thought):
                thought.append(piece.text)
            elif isinstance(piece, Calls):
                calls = piece.calls
            else:
                text.append(piece)
    except LineLost as error:  # cut short: not an answer that ended
        return _send(http, 503, {"error": f"request {reply.job}: {error.brief}", "interrupted": _interrupted(error)})
    except NotOffered as error:
        return _send(http, 400, {"error": f"request {reply.job}: {error}"})
    except OSError:
        return  # the caller went away while a piece was awaited: its job was stopped
    except Exception:
        logged_failure(reply.job)
        return _send(http, 500, {"error": f"request {reply.job} failed"})
    finally:
        reply.close()
    _send(http, 200, {**about, **_piece(chat, "".join(text), "".join(thought), calls), **_done(reply, start, first, clock())})


def _line(http: BaseHTTPRequestHandler, data: dict) -> None:
    line = json.dumps(data, ensure_ascii=False).encode() + b"\n"
    http.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
    http.wfile.flush()


def _stream(http: BaseHTTPRequestHandler, reply, about: dict, chat: bool, start: float, clock) -> None:
    """One JSON object a line, as Ollama streams: each piece, then the last line, ``done``, with the durations."""
    first = None
    try:
        http.send_response(200)
        http.send_header("Content-Type", "application/x-ndjson")
        http.send_header("Transfer-Encoding", "chunked")
        http.end_headers()
        try:
            for piece in reply:
                if isinstance(piece, Reading):
                    continue
                first = clock() if first is None else first
                if isinstance(piece, Thought):
                    _line(http, {**about, **_piece(chat, thought=piece.text), "done": False})
                elif isinstance(piece, Calls):
                    _line(http, {**about, **_piece(chat, calls=piece.calls), "done": False})
                elif piece:
                    _line(http, {**about, **_piece(chat, piece), "done": False})
        except OSError:
            raise
        except Exception as error:  # noqa: BLE001 - the stream has begun: said in its last line, with no done line
            if not isinstance(error, (LineLost, NotOffered)):
                logged_failure(reply.job)
            said = f"request {reply.job}: {getattr(error, 'brief', error)}" if isinstance(error, (LineLost, NotOffered)) else f"request {reply.job} failed"
            _line(http, {"error": said, **({"interrupted": _interrupted(error)} if isinstance(error, LineLost) else {})})
            # And the connection is closed without the chunks' end: a tool that passes the error line by (Open WebUI
            # takes a line with no message for the end of the answer) is told by its HTTP library that the answer
            # did not arrive whole, instead of showing half an answer as a whole one.
            return
        _line(http, {**about, **_piece(chat), **_done(reply, start, first, clock())})
        http.wfile.write(b"0\r\n\r\n")
    except OSError:
        pass  # the caller went away
    finally:
        reply.close()  # stops the job if the answer was not read to its end
        http.close_connection = True
