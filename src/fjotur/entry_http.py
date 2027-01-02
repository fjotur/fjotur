"""The entry over HTTP: a subset of the OpenAI chat completions format.

    POST /v1/chat/completions    one request, answered whole or as a stream
    GET  /v1/models              the models served here

This is a thin adapter. It turns a request body into a call of
``Entry.submit`` and the reply into the format's JSON, and decides nothing
about the work itself.

What the format leaves open is settled here, visibly:

- The format has no place for the kind of work or the equivalence level. A
  request may carry ``kind`` and ``equivalence`` as extra fields; without
  them the values given when the server was made apply. A batch request may
  carry ``behind``: how many more of its batch the caller will send after
  it (``Entry.submit``).
- ``max_tokens`` (or ``max_completion_tokens``) may be left out (or null);
  the limit given when the server was made then applies, and with none
  given there the answer may run until the context ends, as vLLM's does.
- A model is served for a number of positions, the prompt and the answer
  together. A prompt that fills them is refused (400, with both numbers);
  an answer that would run past them is cut where they end and finishes
  with "length", as vLLM does.
- An answer that cannot go on (every device that serves the model was taken
  back by its owner or left, and no other can take the line over) is an
  error, not an answer that ended: a client given "length" would take half
  an answer for a whole one. Answered whole, it is a 503 (code
  "interrupted") that carries why (``interrupted``: in words, and which
  machines are held and why), what was used, and what was written
  (``written``); a stream ends with an error event saying the same, and no
  "[DONE]". OpenAI's clients retry a 503; a stream's client sees an error.
- A missing ``temperature`` means 0: the best-scoring token, the same on
  every machine. Sampling needs a seed here; a request that gives none is
  given one, and the seed used is returned in the answer (``seed``), so the
  request can be repeated. Where the device that chooses the tokens does not sample (an
  old phone app), a request with a temperature is answered with the
  best-scoring token all the same, and the answer says so in ``sampling``
  (what was asked, what was used, why): tools that always send a temperature
  still get an answer, and the asker can see it was not sampled.
- Anything that would change the answer and is not built is refused, not
  ignored: several choices, a forced format, token probabilities, a picture
  or a sound in a message. What only says the same another way is taken: a
  text in parts, the role "developer", and what a client sends back of an
  answer as it had it, with nothing in it (``as_the_entry_reads``).
- A long prompt read in pieces (``JobQueue``'s ``read_in``) is followed as
  it is read: a stream gives a chunk with no choices and ``reading``
  (positions read, and of how many) after each piece, before the answer.
- A model that thinks before it answers gives its thinking apart from the
  answer, in ``reasoning_content`` (as DeepSeek, vLLM and llama.cpp do).
  ``chat_template_kwargs`` (vLLM's and SGLang's field) may carry
  ``enable_thinking`` and nothing else; asking a model for what it cannot
  do (not to think, of one that always thinks) is refused. So is a
  ``reasoning_effort`` (OpenAI's field: how hard to think) its template does
  not take. ``thinking_token_budget`` (vLLM's field) is the most the thinking
  may be: at that length it is ended for the model, which goes on with its
  answer; the usage then says where (``thinking_ended_at``).

A caller proves itself with ``Authorization: Bearer <key>``. The server
listens on the loopback address unless told otherwise, and speaks plain
HTTP: reaching it from another machine is for whatever is put in front of it.

When the caller goes away, the job is stopped, whether its answer is streamed
or given whole, and also while a long prompt is read before anything is
written: the reply is read on a thread of its own (``_Started``), and while a
piece is awaited the connection is looked at every ``WATCH_EVERY`` seconds
(``gone``). A stream that has said nothing for ``KEEP_ALIVE`` seconds is sent
a comment, which clients pass by, so that nothing between them and the entry
takes the connection for idle.

A stream whose turn has not come, behind other requests, is begun once it has waited ``KEEP_ALIVE`` seconds, and sent a
comment (``: waiting``): a client that is told nothing gives up (OpenCode after 300 seconds) and asks again, behind the
same line. What is refused before that is refused with its own status; after it, in the stream, as an error event.

A request to a model that was let go waits while it is loaded on its devices,
tens of seconds for a large one. A stream is begun once it has waited
``KEEP_ALIVE`` seconds, and sent a comment saying how far the loading has come
(``: warming 63%``) every ``KEEP_ALIVE`` seconds after (``submitted``); a
refusal that comes after that is said in the stream, as an error event.

Other APIs are answered beside this one at their own paths (``ApiFormat``:
Anthropic's Messages, ``entry_anthropic``; Ollama's, ``entry_ollama``), each saying its refusals in its
own shape.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import math
import queue
import select
import socket
import ssl
import threading
import time
import traceback
from collections.abc import Callable, Sequence
from http.server import BaseHTTPRequestHandler
from typing import Protocol

from .contract import MOST_SEED, MOST_TOP_K, Sampling, penalty_of, top_p_of
from .engine import NotOffered
from .entry import Calls, Entry, Refused, StopAt, Thought, TooLong
from .jobs import NOT_STARTED, Busy, LineLost, NoRoomHere, NotServed, Outside, Reading
from .own_port import OwnPortServer
from .request_log import CALLER_HEADER, RequestLog, via_of
from .vouched import NotVouched, caller_in

MAX_BODY = 4 * 2**20
WATCH_EVERY = 1.0  # seconds between looks at whether the caller is still there, while its answer is awaited
KEEP_ALIVE = 10.0  # seconds a stream may say nothing before it is sent a comment
COUNT_PATH = "/v1/fjotur/count"  # Fjotur's own, beside the format's: how long prompts are, before they are sent
MOST_COUNTED = 1000
LOAD_PATH = "/v1/models/load"  # a model about to be asked: its name, and nothing of what is to be asked
LOADS_A_MINUTE = 6  # for each caller, whatever the models
BATCH_PATHS = ("/v1/files", "/v1/batches")  # the OpenAI batch API: kept by the host, beside the format's requests
MOST_FILE_BODY = 210 * 2**20  # a batch's file of requests (OpenAI's limit is 200 MB), with its form around it
# Fields that are accepted and change nothing about the answer.
_HARMLESS = {"user", "metadata", "store"}
# Fields that would change the answer; accepted only at the value that changes nothing.
_ONLY = {"n": 1, "logprobs": False, "response_format": None, "logit_bias": None, "top_logprobs": None}
# How a token is drawn beyond a temperature (``Sampling.narrowed``): top_k is not OpenAI's, but vLLM's and others',
# beside it. Penalties are taken in OpenAI's range.
_DRAWN = ("top_k", "top_p", "presence_penalty", "frequency_penalty")
MOST_PENALTY = 2
_KNOWN = {"model", "messages", "max_tokens", "max_completion_tokens", "temperature", "seed", "stream", "kind",
          "equivalence", "chat_template_kwargs", "behind", "machines", "stop", "stream_options", "tools", "tool_choice",
          "parallel_tool_calls", "reasoning_effort", "thinking_token_budget"} | _HARMLESS | set(_ONLY) | set(_DRAWN)
MOST_STOPS = 4  # as OpenAI takes


def _usage(reply) -> dict:
    """What an answer used, as OpenAI says it: of the prompt's tokens, how many were not read again, the line having
    begun from a beginning it kept (``prompt_tokens_details.cached_tokens``); the tokens written count the thinking
    too, and of them how many were the thinking is said apart (``completion_tokens_details.reasoning_tokens``).
    Each only where it is not 0; and, where the thinking was ended for the model at the length the request gave it,
    after how many of its tokens (``thinking_ended_at``)."""
    thought, cached = getattr(reply, "thought_tokens", 0), getattr(reply, "cached_tokens", 0)
    thinking = {**({"reasoning_tokens": thought} if thought else {}), **ended_at(reply)}
    return {"prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.tokens,
            "total_tokens": reply.prompt_tokens + reply.tokens,
            **({"prompt_tokens_details": {"cached_tokens": cached}} if cached else {}),
            **({"completion_tokens_details": thinking} if thinking else {})}


def ended_at(reply) -> dict:
    at = getattr(reply, "thinking_ended_at", None)
    return {} if at is None else {"thinking_ended_at": at}


def thinking_budget(request: dict) -> int | None:
    """``thinking_token_budget`` as vLLM takes it: a length, 0 ending the thinking at once; -1 (``NO_LIMIT``), none,
    whatever is usual for the model; None where the request does not say, which leaves it to what is usual."""
    budget = request.get("thinking_token_budget")
    if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int) or budget < -1):
        raise _Bad(400, "thinking_token_budget: a whole number, 0 or more, or -1 for no limit")
    return budget


def _drawn(request: dict, temperature: float) -> dict:
    """What a request asks of a draw beyond its temperature, as ``Sampling`` takes it: in whole numbers
    (``top_p_of``, ``penalty_of``, of the numbers as JSON gives them), and with what changes nothing left out
    (top_p 1, a penalty of 0, top_k 0 or -1 as vLLM and its clients take them). With no temperature the best token
    is taken, and top_k and top_p change nothing."""
    drawn: dict = {}
    top_k, top_p = request.get("top_k"), request.get("top_p")
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < -1:
            raise _Bad(400, "top_k must be a whole number, 1 or more (0 or -1: any)")
        if top_k >= 1 and temperature > 0:
            drawn["top_k"] = min(top_k, MOST_TOP_K - 1)  # more than any vocabulary keeps every token, as any such number does
    if top_p is not None:
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not 0 < top_p <= 1:
            raise _Bad(400, "top_p must be above 0 and 1 at most; to take the best token, send temperature 0")
        if top_p < 1 and temperature > 0:
            drawn["top_p"] = top_p_of(float(top_p))
    for name, field in (("presence_penalty", "presence"), ("frequency_penalty", "frequency")):
        given = request.get(name)
        if given is None:
            continue
        if isinstance(given, bool) or not isinstance(given, (int, float)) or not -MOST_PENALTY <= given <= MOST_PENALTY:
            raise _Bad(400, f"{name} must be a number from -{MOST_PENALTY} to {MOST_PENALTY}")
        if penalty_of(float(given)):
            drawn[field] = penalty_of(float(given))
    return drawn


# What an answer as OpenAI's own libraries hold it carries beside its text; sent back with the conversation, mostly empty.
_OF_AN_ANSWER = ("refusal", "annotations", "audio", "function_call", "tool_calls", "reasoning_content")


def as_the_entry_reads(messages, tools) -> tuple[list, list | None]:
    """A conversation and its tools, as OpenAI's clients write them, the way the entry reads them: a text in parts as
    one text, "developer" (the newer name) as "system", what is there with nothing in it left out, and no tools for an
    empty list of them. Anything else is as it was, for the entry to refuse with why."""
    read = []
    for message in messages:
        if not isinstance(message, dict):
            read.append(message)
            continue
        message = {key: value for key, value in message.items() if not (key in _OF_AN_ANSWER and (value is None or value == []))}
        if message.get("role") == "developer":
            message["role"] = "system"
        content = message.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str):
                    kind = part.get("type") if isinstance(part, dict) else type(part).__name__
                    raise _Bad(400, f"a message's content is a text, or a list of parts of type text; {kind!r} is not read here")
            message["content"] = "".join(part["text"] for part in content)
        read.append(message)
    return read, None if tools == [] else tools


class _Bad(Exception):
    def __init__(self, status: int, message: str, kind: str = "invalid_request_error") -> None:
        super().__init__(message)
        self.status, self.kind = status, kind


class ApiFormat(Protocol):
    """One API's way of asking and answering over the same entry: the paths that are its, what is answered there,
    and how a refusal is said (each API's clients read errors in their own shape, and some retry or give up by it).
    ``kind`` is the server's own word for what went wrong, OpenAI's error types ("invalid_request_error",
    "authentication_error", "not_found_error", "server_error"); ``why`` the exception, where there is one. ``api`` is
    its name among the ways in a request log tells apart (``request_log.APIS``)."""

    api: str

    def serves(self, path: str) -> bool:
        ...

    def answers(self, path: str) -> bool:
        """Whether a request at ``path`` (one it serves) asks for an answer to be written, not for a count or a list."""
        ...

    def handle(self, http: BaseHTTPRequestHandler, path: str) -> None:
        ...

    def error(self, status: int, message: str, kind: str, code: str | None = None,
              why: Exception | None = None) -> tuple[int, dict]:
        ...

    def refused_in_stream(self, status: int, body: dict) -> bytes:
        """A refusal (``error``'s answer) said in a stream already begun while the request waited for its model:
        the last event the caller is sent, in the shape its clients read a failed stream in."""
        ...


class _OpenAIErrors:
    """OpenAI's shape of an error, for its paths and any path no format serves."""

    api = "openai"

    def serves(self, path: str) -> bool:
        return False

    def answers(self, path: str) -> bool:
        return path == "/v1/chat/completions"

    def handle(self, http, path: str) -> None:
        raise _Bad(404, f"nothing at {path}")

    def error(self, status: int, message: str, kind: str, code: str | None = None, why=None) -> tuple[int, dict]:
        if code is None and isinstance(why, TooLong):  # what a client goes by to shorten its conversation and go on
            code = "context_length_exceeded"
        return status, {"error": {"message": message, "type": kind, **({"code": code} if code else {})}}

    def refused_in_stream(self, status: int, body: dict) -> bytes:
        return error_event(body)


def error_event(body: dict) -> bytes:
    """An ``error`` event carrying a refusal as the API says it (OpenAI's clients and Anthropic's read it so)."""
    return b"event: error\ndata: " + json.dumps(body, ensure_ascii=False).encode() + b"\n\n"


def normal_path(path: str) -> str:
    """The path a request is answered at: its query left out (Claude Code adds ``?beta=true``), and a doubled
    ``/v1`` taken once (a client given a base address that already ends in it)."""
    path = path.split("?", 1)[0].rstrip("/") or "/"
    while path.startswith("/v1/v1/"):
        path = path[3:]
    return path


def gone(http: BaseHTTPRequestHandler) -> bool:
    """Whether the caller has closed its side of the connection: something to read that is the end.

    Over TLS the end cannot be peeked at: a caller that closes properly first sends an encrypted notice, which only
    reading tells from data. So one byte is read through the encryption, without waiting. A caller does not send its
    next request before this one is answered; if one did, that byte is lost, and nothing more is read on the
    connection (it is closed after this answer)."""
    connection = http.connection
    try:
        if isinstance(connection, ssl.SSLSocket):
            if not connection.pending() and not _readable(connection):
                return False
            before = connection.gettimeout()
            connection.setblocking(False)
            try:
                taken = connection.recv(1)
            except (ssl.SSLWantReadError, ssl.SSLWantWriteError):
                return False  # part of a record only: nothing to say yet
            except (ssl.SSLZeroReturnError, ssl.SSLEOFError):
                return True
            finally:
                connection.settimeout(before)
            if not taken:
                return True
            http.close_connection = True
            return False
        return _readable(connection) and connection.recv(1, socket.MSG_PEEK) == b""
    except (BlockingIOError, InterruptedError, ValueError):
        return False  # nothing to read, or a socket already let go of: not said to be gone here
    except OSError:
        return True



def _readable(connection) -> bool:
    if hasattr(select, "poll"):  # not select() here: it cannot take a descriptor past 1023, which a busy front may have
        polled = select.poll()
        polled.register(connection, select.POLLIN)
        return bool(polled.poll(0))
    return bool(select.select([connection], [], [], 0)[0])  # Windows has no poll(); its select() takes any socket


HANDSHAKE = 10.0  # seconds a connection has to finish the encryption handshake


class EntryServer:
    def __init__(
        self,
        entry: Entry,
        models: list[str],
        key: bytes,
        *,
        kind: str,
        equivalence: str,
        max_tokens: int | None,
        new_seed: Callable[[], int],
        clock: Callable[[], float],
        bind: str = "127.0.0.1",
        port: int = 0,
        allow_non_loopback: bool = False,
        tls: ssl.SSLContext | None = None,
        batches: Callable[[str, str, str, bytes], tuple[int, str, bytes]] | None = None,
        formats: Sequence[ApiFormat] = (),
        requests: RequestLog | None = None,
        vouches: bytes | None = None,
    ) -> None:
        """``vouches``: the secret by which this machine's host names the member a request is for (``vouched``); without
        it no member's name is taken.

        ``kind``, ``equivalence`` and ``max_tokens`` apply to requests that
        do not say. ``new_seed`` gives the seed for a sampling request that
        brought none; ``clock`` gives the time written into answers.

        With ``tls`` every connection is encrypted with it (a server's
        context, holding its certificate). Without it the key and every
        text cross in the clear, so it listens on a loopback address only:
        on any other address ``tls`` is required as well as the say-so.

        ``batches`` answers the OpenAI batch API's paths (``BATCH_PATHS``),
        once the key is checked: (method, path with its query, content type,
        body) -> (status, content type, body). Without it they are not here.

        ``formats``: other APIs answered beside OpenAI's (``ApiFormat``), each at its own paths, with the same key
        (given as ``Authorization: Bearer`` or ``x-api-key``).

        ``requests``: told of each request for an answer that is turned away, with the way it came in; the entry
        tells it of those it takes, as they end. Without it nothing of them is written."""
        if not key:
            raise ValueError("refusing to serve without a key")
        if not ipaddress.ip_address(bind).is_loopback:
            if not allow_non_loopback:
                raise ValueError(f"{bind} is not a loopback address; say so explicitly to listen there")
            if tls is None:
                raise ValueError(f"refusing to listen on {bind} unencrypted: the key and every text would cross the network "
                                 "in the clear; give a certificate")
        self._entry, self._models, self._key, self._vouches = entry, list(models), key, vouches
        self._defaults = {"kind": kind, "equivalence": equivalence, "max_tokens": max_tokens}
        self._new_seed, self._clock, self._batches = new_seed, clock, batches
        self._formats, self._openai, self._requests = list(formats), _OpenAIErrors(), requests
        self._loads: dict[str, list[float]] = {}  # who asked for a model to be loaded ahead -> when, within a minute (this clock's seconds)
        self._loads_lock = threading.Lock()
        self._unserved: list[float] = []  # when requests were turned away for want of a layout (monotonic seconds)
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args) -> None:  # the entry keeps the record; nothing goes to stderr
                pass

            def handle(self) -> None:
                if tls is not None:
                    # Here and not when the connection is taken: one that comes and says nothing must not keep others out.
                    try:
                        self.request.settimeout(HANDSHAKE)
                        self.request.do_handshake()
                        self.request.settimeout(None)
                    except (OSError, ssl.SSLError):
                        return  # not a TLS client, or one that does not trust us: nothing is answered
                super().handle()

            def send_response(self, *args) -> None:
                self.answering = True  # an answer has begun: no other can be given in its place
                super().send_response(*args)

            def do_GET(self) -> None:
                outer._handle(self, body=False)

            def do_POST(self) -> None:
                outer._handle(self, body=True)

            def do_DELETE(self) -> None:
                outer._handle(self, body=False)

        class Server(OwnPortServer):
            # How many connections may wait to be taken. The library's own five turned away one of eight who
            # asked at the same moment (seen with a real front): they are to wait in the line, not be refused.
            request_queue_size = 256

        self._server = Server((bind, port), Handler)
        if tls is not None:
            self._server.socket = tls.wrap_socket(self._server.socket, server_side=True, do_handshake_on_connect=False)
        self._server.daemon_threads = True
        self.address = self._server.server_address
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def unserved_within(self, seconds: float) -> int:
        """How many requests were turned away in the last ``seconds`` because no layout stood."""
        now = time.monotonic()
        return sum(1 for t in self._unserved if now - t < seconds)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    # -- one request

    def _handle(self, http: BaseHTTPRequestHandler, body: bool) -> None:
        path = normal_path(http.path)
        api = next((f for f in self._formats if f.serves(path)), self._openai)
        http.answering = False
        http.via = via_of(http.headers.get(CALLER_HEADER), api.api)  # read by each format, for the entry's record
        try:
            given, key = http.headers.get("Authorization", ""), http.headers.get("x-api-key", "")
            if not (hmac.compare_digest(given.encode(), b"Bearer " + self._key) or hmac.compare_digest(key.encode(), self._key)):
                raise _Bad(401, "missing or wrong key", "authentication_error")
            try:  # who was proved, and never a name a program sends of itself (``CALLER_HEADER``)
                http.caller = caller_in(http.headers, self._vouches)
            except NotVouched as error:
                raise _Bad(403, str(error), "authentication_error") from None
            if self._entry.turned_away(http.caller):
                raise _Bad(403, "this machine was taken out of the pool", "authentication_error")
            if api is not self._openai:
                return api.handle(http, path)  # each format says which methods its paths take
            if path.startswith(BATCH_PATHS):
                return self._batch_api(http)
            if http.command == "DELETE":
                raise _Bad(404, f"nothing to delete at {http.path}")
            if not body:
                if path != "/v1/models":
                    raise _Bad(404, f"nothing at {http.path}")
                return _send(http, 200, {"object": "list", "data": [{"id": m, "object": "model"} for m in self._models]})
            if path == COUNT_PATH:
                return self._count(http, self._read(http))
            if path == LOAD_PATH:
                return self._load_ahead(http)
            if path != "/v1/chat/completions":
                raise _Bad(404, f"nothing at {http.path}")
            self._complete(http, self._read(http))
        except _Bad as error:
            self._turned_away(http, api, path, "key" if error.status == 401 else "invalid")
            _refuse(http, api, *api.error(error.status, str(error), error.kind, why=error))
        except (Refused, NotImplementedError) as error:
            self._turned_away(http, api, path, "too_long" if isinstance(error, TooLong) else "refused", getattr(error, "model", None))
            _refuse(http, api, *api.error(400, str(error), "invalid_request_error", why=error))
        except Outside as error:  # waits for a line within where its content may go; not counted as unserved
            self._turned_away(http, api, path, "outside")
            _refuse(http, api, *api.error(503, str(error), "server_error", "outside", why=error))
        except Busy as error:  # every seat taken for longer than a caller is let wait: told when to come back
            self._turned_away(http, api, path, "busy")
            _refuse(http, api, *api.error(503, str(error), "server_error", "busy", why=error),
                  headers={"Retry-After": str(error.retry_after)})
        except LineLost as error:
            now = time.monotonic()
            self._unserved = [t for t in self._unserved if now - t < 600] + [now]
            self._turned_away(http, api, path, "unserved")
            # Nothing serves the model (asking again at once changes nothing) is told apart from a line lost under
            # the job, by its code and with the kind of cause and how much (memory short, no device, a context past
            # the model's file): whoever asks is most often the one who can change it. Not the pool's own words:
            # they name its machines and what each holds, and a key may have been handed to anyone.
            said, code = ((NOT_STARTED if error.brief == NOT_STARTED else "this model is not served right now" + (f" ({error.brief})" if error.brief else ""), error.code) if isinstance(error, NotServed)
                          else ("this model cannot take work right now", None))
            _refuse(http, api, *api.error(503, said, "server_error", code, why=error))
        except OSError:  # the caller went away before anything was sent: its job, if any, was stopped
            http.close_connection = True
        except Exception:  # noqa: BLE001 - a fault of ours: said as one, not a connection that ends with nothing said
            logged_failure(f"{http.command} {path}")
            http.close_connection = True
            if not http.answering or getattr(http, "stream_begun", False):  # (else what was sent cannot be taken back: a stream goes on to say it)
                _refuse(http, api, *api.error(500, "this request failed here; the front's log says why", "server_error"))
        finally:
            http.keep_alive = None  # a connection may carry another request: nothing of this one's stream is kept
            http.stream_begun = False

    def _turned_away(self, http: BaseHTTPRequestHandler, api, path: str, why: str, model: str | None = None) -> None:
        """A request for an answer turned away, told to the request log: one asked at a path where its format writes an
        answer (``ApiFormat.answers``). The list of models, counting, batches and paths of nothing are not requests for
        an answer."""
        if self._requests is not None and http.command == "POST" and api.answers(path):
            self._requests.refused(via=http.via, why=why, model=model)

    @staticmethod
    def _read(http: BaseHTTPRequestHandler) -> dict:
        return read_body(http)

    def _batch_api(self, http: BaseHTTPRequestHandler) -> None:
        if self._batches is None:
            raise _Bad(404, "batches are not run here")
        try:
            length = int(http.headers.get("Content-Length") or 0)
        except ValueError:
            raise _Bad(411, "the request must say how long its body is") from None
        if length > MOST_FILE_BODY:
            raise _Bad(413, f"the body is larger than {MOST_FILE_BODY // 2**20} MB")
        body = http.rfile.read(length) if length else b""
        status, kind, data = self._batches(http.command, http.path, http.headers.get("Content-Type", ""), body)
        http.send_response(status)
        http.send_header("Content-Type", kind)
        http.send_header("Content-Length", str(len(data)))
        http.end_headers()
        http.wfile.write(data)

    def _load_ahead(self, http: BaseHTTPRequestHandler) -> None:
        """The model named is about to be asked: it may load meanwhile (``Entry.load_ahead``). Each caller may say so a
        few times a minute, whatever the models, counted before anything is answered."""
        with self._loads_lock:
            now = time.monotonic()
            self._loads = {who: at for who, times in self._loads.items() if (at := [t for t in times if now - t < 60])}
            times = self._loads.setdefault(http.caller or "", [])
            if len(times) >= LOADS_A_MINUTE:
                after = max(1, math.ceil(60 - (now - times[0])))
                return _refuse(http, self._openai, *self._openai.error(429, f"a model may be loaded ahead {LOADS_A_MINUTE} times a minute", "rate_limit_error"),
                               headers={"Retry-After": str(after)})
            times.append(now)
        asked = self._read(http)
        if set(asked) != {"model"} or not isinstance(asked["model"], str):
            raise _Bad(400, "loading a model ahead takes its name, as model, and nothing else")
        _send(http, 202, {"model": asked["model"], "state": self._entry.load_ahead(asked["model"])})

    def _count(self, http: BaseHTTPRequestHandler, asked: dict) -> None:
        """How long each of several requests' prompts is, as its model reads it, and how many positions the model is
        served for: so that a long batch can be checked before it is run, in one call. Nothing is computed or kept."""
        requests = asked.get("requests")
        if not isinstance(requests, list) or not requests or len(requests) > MOST_COUNTED:
            raise _Bad(400, f"requests is a list of 1 to {MOST_COUNTED} chat requests")
        counted = []
        for request in requests:
            if not isinstance(request, dict) or not isinstance(request.get("model"), str) or not isinstance(request.get("messages"), list):
                raise _Bad(400, "each request names a model and carries a list of messages")
            thinking = (request.get("chat_template_kwargs") or {}).get("enable_thinking")
            effort = request.get("reasoning_effort")
            if effort is not None and not isinstance(effort, str):
                raise _Bad(400, "reasoning_effort must be a word")
            # as a completion writes them: with tool_choice none the model is not told of them
            messages, tools = as_the_entry_reads(request["messages"], request.get("tools"))
            tools = None if request.get("tool_choice") == "none" else tools
            try:
                tokens, context = self._entry.count(request["model"], messages, thinking, tools,
                                                    **({"effort": effort} if effort is not None else {}))
            except Refused as why:
                counted.append({"error": str(why)})
                continue
            counted.append({"prompt_tokens": tokens, "context": context})
        _send(http, 200, {"counts": counted})

    def _complete(self, http: BaseHTTPRequestHandler, request: dict) -> None:
        unknown = sorted(set(request) - _KNOWN)
        if unknown:
            raise _Bad(400, f"fields not known here: {unknown}")
        for name, only in _ONLY.items():
            if request.get(name, only) != only:
                raise _Bad(400, f"{name} is not built here; leave it out")
        model, messages = request.get("model"), request.get("messages")
        if not isinstance(model, str) or not isinstance(messages, list) or not messages:
            raise _Bad(400, "a request names a model and carries a list of messages")
        if "max_tokens" in request and "max_completion_tokens" in request:
            raise _Bad(400, "give max_tokens or max_completion_tokens, not both")
        limit = request.get("max_tokens", request.get("max_completion_tokens"))
        limit = self._defaults["max_tokens"] if limit is None else limit
        temperature, seed, stream = request.get("temperature", 0), request.get("seed"), request.get("stream", False)
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int)):
            raise _Bad(400, "max_tokens must be a whole number")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature < 0:
            raise _Bad(400, "temperature must be a number, 0 or more")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < MOST_SEED):
            raise _Bad(400, "seed must be a whole number, 0 or more and below 2**53")
        if not isinstance(stream, bool):
            raise _Bad(400, "stream must be true or false")
        drawn = _drawn(request, temperature)
        template = request.get("chat_template_kwargs")
        if template is not None and (not isinstance(template, dict) or set(template) - {"enable_thinking"}):
            raise _Bad(400, "chat_template_kwargs may carry enable_thinking only")
        thinking = (template or {}).get("enable_thinking")
        behind = request.get("behind", 0)
        if isinstance(behind, bool) or not isinstance(behind, int) or behind < 0:
            raise _Bad(400, "behind must be a whole number, 0 or more")
        machines = request.get("machines")
        if machines is not None and (not isinstance(machines, list) or not machines
                                     or not all(isinstance(m, str) and m for m in machines)):
            raise _Bad(400, "machines is a list of the machines the request may go to, by name")
        if thinking is not None and not isinstance(thinking, bool):
            raise _Bad(400, "enable_thinking must be true or false")
        effort = request.get("reasoning_effort")
        if effort is not None and not isinstance(effort, str):
            raise _Bad(400, "reasoning_effort must be a word")
        budget = thinking_budget(request)
        stops = request.get("stop")
        stops = [stops] if isinstance(stops, str) else stops
        if stops is not None and (not isinstance(stops, list) or not 0 < len(stops) <= MOST_STOPS
                                  or not all(isinstance(s, str) and s for s in stops)):
            raise _Bad(400, f"stop is a string, or a list of 1 to {MOST_STOPS} of them, none empty")
        options = request.get("stream_options")
        if options is not None and (not isinstance(options, dict) or set(options) - {"include_usage"}
                                    or not isinstance(options.get("include_usage", False), bool)):
            raise _Bad(400, "stream_options may carry include_usage (true or false) only")
        usage_apart = bool((options or {}).get("include_usage")) and stream
        messages, tools = as_the_entry_reads(messages, request.get("tools"))
        choice = request.get("tool_choice", "auto")
        if choice == "none":
            tools, choice = None, "auto"  # the model is not told of them, so it calls none
        one_call = request.get("parallel_tool_calls", True) is False
        if not isinstance(request.get("parallel_tool_calls", True), bool):
            raise _Bad(400, "parallel_tool_calls must be true or false")
        if temperature > 0 and seed is None:
            seed = self._new_seed()
        def submit(sampling):
            def put():
                return self._entry.submit(
                    model, messages, kind=request.get("kind", self._defaults["kind"]),
                    equivalence=request.get("equivalence", self._defaults["equivalence"]), max_tokens=limit, sampling=sampling,
                    thinking=thinking, behind=behind, via=http.via, caller=http.caller, **({"machines": machines} if machines is not None else {}),
                    **({"effort": effort} if effort is not None else {}),
                    **({"thinking_limit": budget} if budget is not None else {}),
                    **({"tools": tools} if tools is not None else {}),
                    **({"tool_choice": choice} if choice != "auto" else {}),
                )
            return _Started(submitted(put, http, lambda: self._entry.warmth(model)) if stream else put(), http)

        if stream:
            http.keep_alive = begun_after(http, KEEP_ALIVE)
        reply, used = submit(Sampling(float(temperature), seed, **drawn) if temperature > 0 else Sampling(**drawn)), None
        # A device that does not sample (an old phone app): its best tokens, said so. Not where more was asked for
        # than a temperature: what a model's makers say it is to be drawn with is not dropped, even said so.
        if temperature > 0 and not drawn and isinstance(reply.failed, NotOffered):
            reply.close()
            reply, used = submit(Sampling()), {"temperature_asked": temperature, "temperature_used": 0, "why": str(reply.failed)}
        if stops:
            reply = StopAt(reply, stops)
        about = {"id": reply.job, "created": int(self._clock()), "model": model}
        if used:
            about["sampling"] = used
        elif temperature > 0:
            about["seed"] = seed
        if stream:
            self._stream(http, reply, about, usage_apart, one_call)
        else:
            self._whole(http, reply, about, one_call)

    def _whole(self, http, reply, about: dict, one_call: bool = False) -> None:
        pieces, thought, calls = [], [], None
        try:
            try:
                for piece in reply:
                    if gone(http):  # the caller went away: the job is stopped, nothing is sent
                        reply.close()
                        return
                    if isinstance(piece, Thought):
                        thought.append(piece.text)
                    elif isinstance(piece, Calls):
                        calls = piece.calls[:1] if one_call else piece.calls
                    elif not isinstance(piece, Reading):
                        pieces.append(piece)
            except LineLost as error:
                # It cannot go on. Not an answer that ended ("length" would have a client take half an answer for a
                # whole one), but a refusal a client retries: what was written comes with it, and why it stopped.
                written = {**({"content": "".join(pieces)} if pieces else {}),
                           **({"reasoning_content": "".join(thought)} if thought else {})}
                return _send(http, 503, {**about, **_cut_short(reply, error), **({"written": written} if written else {})})
            text = "".join(pieces)
        except NotOffered as error:  # asked for something the model's engine never does: said as it is, it is the asker's to change
            return _send(http, 400, {"error": {"message": f"request {reply.job}: {error}", "type": "invalid_request_error"}})
        except OSError:
            return  # the caller went away while a piece was awaited: its job was stopped (``_Started``)
        except Exception:
            logged_failure(reply.job)
            return _send(http, 500, {"error": {"message": f"request {reply.job} failed", "type": "server_error"}})
        served_by = reply.served_by
        _send(http, 200, {
            **about, "object": "chat.completion",
            **({"served_by": served_by} if served_by else {}),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text if text or not calls else None,
                                                 **({"reasoning_content": "".join(thought)} if thought else {}),
                                                 **({"tool_calls": calls} if calls else {})},
                         "finish_reason": "tool_calls" if calls else "length" if reply.hit_the_limit else "stop"}],
            "usage": _usage(reply),
        })

    def _stream(self, http, reply, about: dict, usage_apart: bool = False, one_call: bool = False) -> None:
        """``usage_apart`` (``stream_options.include_usage``): the usage comes in a chunk of its own after the last
        piece, with no choices, as OpenAI sends it; without it, with the last piece."""
        def send(chunk: dict) -> None:
            chunked(http, b"data: " + json.dumps(chunk, ensure_ascii=False).encode() + b"\n\n")

        def event(delta: dict, finish: str | None = None, **more) -> None:
            send({**about, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                  **more})

        try:
            begin_stream(http)
            begun, called = [], []

            def begin() -> None:
                # The first chunk with choices (the role) goes with the first text, not before: clients that time the
                # first token by the first such chunk would otherwise count the prompt's reading as done after a piece.
                if not begun:
                    begun.append(True)
                    event({"role": "assistant", "content": ""})

            try:
                for piece in reply:
                    if isinstance(piece, Reading):  # no choices: a client that does not know it passes it by
                        send({**about, "object": "chat.completion.chunk", "choices": [],
                              "reading": {"done": piece.done, "total": piece.total}})
                    elif isinstance(piece, Calls):
                        begin()
                        called[:] = piece.calls[:1] if one_call else piece.calls
                        event({"tool_calls": [{"index": i, **call} for i, call in enumerate(called)]})
                    else:
                        begin()
                        # With how many tokens are written so far, the thinking among them: a piece can be several
                        # (text held back at a stop or a call), and whoever passes pieces on together can say the pace.
                        event({"reasoning_content": piece.text} if isinstance(piece, Thought) else {"content": piece},
                              written_tokens=reply.tokens)
            except OSError:
                raise
            except LineLost as error:
                # It cannot go on: an error event, and no "[DONE]", so that a client does not take what it has for a
                # whole answer. The event says why, which machines were held, and what was used.
                data = b"data: " + json.dumps({**about, **_cut_short(reply, error)}, ensure_ascii=False).encode() + b"\n\n"
                http.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(data), data))
                return
            except Exception as error:
                # The stream has begun, so the failure is said in it: an error event, and no "[DONE]".
                if not isinstance(error, NotOffered):
                    logged_failure(reply.job)
                said = ({"message": f"request {reply.job}: {error}", "type": "invalid_request_error"} if isinstance(error, NotOffered)
                        else {"message": f"request {reply.job} failed", "type": "server_error"})
                data = b"data: " + json.dumps({**about, "error": said, "usage": _usage(reply)}, ensure_ascii=False).encode() + b"\n\n"
                http.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(data), data))
                return
            if reply.served_by:  # who wrote it, with the last piece
                about["served_by"] = reply.served_by
            usage = _usage(reply)
            if not usage_apart:
                about["usage"] = usage  # with the last piece, as a whole answer has it
            begin()
            event({}, "tool_calls" if called else "length" if reply.hit_the_limit else "stop")
            if usage_apart:
                send({**{k: v for k, v in about.items() if k != "served_by"}, "object": "chat.completion.chunk", "choices": [],
                      "usage": usage})
            done = b"data: [DONE]\n\n"
            http.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(done), done))
        except OSError:
            pass  # the caller went away
        finally:
            reply.close()  # stops the job if the answer was not read to its end
            http.close_connection = True


def _interrupted(error: Exception) -> dict:
    """Why an answer could not go on, for the asker: in words, which machines are held for their owners and why (in
    words, and as fixed codes a page or an agent can act on)."""
    room = {"no_room": {"positions": error.positions, "read": error.read}} if isinstance(error, NoRoomHere) else {}
    return {"why": str(error), "held": dict(getattr(error, "held", {}) or {}), "held_for": dict(getattr(error, "held_for", {}) or {}), **room}


def _cut_short(reply, error: Exception) -> dict:
    """An answer that could not go on, said as an error (code "interrupted"), with why (``interrupted``), what was
    used, and who wrote it; a whole answer adds what was written."""
    return {"error": {"message": f"request {reply.job}: {getattr(error, 'brief', error)}", "type": "server_error", "code": getattr(error, "code", "interrupted")},
            "interrupted": _interrupted(error), "usage": _usage(reply), **({"served_by": reply.served_by} if reply.served_by else {})}


class Gone(OSError):
    """The caller went away while its answer was awaited: its job has been stopped."""


_END, _FAILED = object(), object()


def warming_said(warmth: dict | None) -> bytes:
    """The comment a stream waiting for its model is sent: how far the loading has come, where the devices say."""
    if not warmth or warmth.get("state") != "warming":
        return b": waiting\n\n"
    done = total = 0
    for device in (warmth.get("devices") or {}).values():
        if not device.get("total"):
            if not device.get("ready"):
                return b": warming\n\n"  # one that does not say how much it loads: how far all have come is not known
            continue
        total += device["total"]
        done += device["total"] if device.get("ready") else (device.get("done") or 0)
    return b": warming %d%%\n\n" % (100 * done // total) if total else b": warming\n\n"


def submitted(make: Callable[[], object], http: BaseHTTPRequestHandler, warmth: Callable[[], dict | None]):
    """``make()``, for a stream: it puts the request in, and waits while the model is loaded on its devices when it
    was let go. A caller told nothing for that long may take the connection for dead, and so may whatever stands
    between, so it is waited for on a thread of its own: once ``KEEP_ALIVE`` seconds have gone by the stream is begun,
    and sent how far the loading has come (``warming_said``) every ``KEEP_ALIVE`` seconds. A caller that goes away
    meanwhile has its reply closed when it comes."""
    given: queue.Queue = queue.Queue(1)

    def run() -> None:
        try:
            given.put((True, make()))
        except BaseException as error:  # noqa: BLE001 - raised where it was asked for
            given.put((False, error))

    threading.Thread(target=run, daemon=True).start()
    began = time.monotonic()
    while True:
        try:
            ok, got = given.get(timeout=WATCH_EVERY)
        except queue.Empty:
            if gone(http):
                threading.Thread(target=_close_when_given, args=(given,), daemon=True).start()
                raise Gone("the caller went away") from None
            if time.monotonic() - getattr(http, "last_written", began) >= KEEP_ALIVE:
                begin_stream(http)
                chunked(http, warming_said(warmth()))
            continue
        if ok:
            return got
        raise got


def _close_when_given(given: queue.Queue) -> None:
    ok, got = given.get()
    if ok:
        got.close()


class _Started:
    """A reply read on a thread of its own, whose first piece has been asked for already: so that an engine's refusal
    (which comes before any text) is known before anything is sent, and the request can be put another way.

    While a piece is awaited, the caller is looked at every ``WATCH_EVERY`` seconds (``gone``): when it has gone, the
    reply is closed, which stops the job wherever it is (reading a long prompt, say), and ``Gone`` is raised. At each
    look ``http.keep_alive(reply)`` is called where one is set (a stream that has begun, or one that may begin now)."""

    def __init__(self, reply, http: BaseHTTPRequestHandler) -> None:
        self._reply, self._http, self._first, self.failed = reply, http, None, None
        self._pieces: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        try:
            self._first = self._next()
        except StopIteration:
            self._first = ""
        except Gone:
            raise
        except Exception as error:  # noqa: BLE001 - kept, and raised where the reply is read, as before
            self.failed = error

    def _read(self) -> None:
        try:
            for piece in self._reply:
                self._pieces.put(piece)
            self._pieces.put(_END)
        except BaseException as error:  # noqa: BLE001 - handed to whoever reads the reply
            self._pieces.put((_FAILED, error))

    def _next(self):
        while True:
            try:
                piece = self._pieces.get(timeout=WATCH_EVERY)
            except queue.Empty:
                if gone(self._http):
                    self._reply.close()
                    raise Gone("the caller went away") from None
                keep_alive = getattr(self._http, "keep_alive", None)
                if keep_alive is not None:
                    keep_alive(self)
                continue
            if piece is _END:
                raise StopIteration
            if isinstance(piece, tuple) and piece and piece[0] is _FAILED:
                raise piece[1]
            return piece

    def __getattr__(self, name):
        return getattr(self._reply, name)

    def __iter__(self):
        if self.failed is not None:
            raise self.failed
        if self._first:
            yield self._first
        while True:
            try:
                piece = self._next()
            except StopIteration:
                return
            yield piece


def chunked(http: BaseHTTPRequestHandler, data: bytes) -> None:
    """One piece of a stream begun with ``begin_stream``, written whole."""
    http.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
    http.wfile.flush()
    http.last_written = time.monotonic()


def begin_stream(http: BaseHTTPRequestHandler) -> None:
    """Begin an answer sent as server-sent events, in chunks; from now on, a stream that has said nothing for
    ``KEEP_ALIVE`` seconds while a piece is awaited is sent a comment. Begun once: a stream begun while its request
    waited for the model (``submitted``) goes on."""
    if getattr(http, "stream_begun", False):
        return
    http.stream_begun = True
    http.send_response(200)
    http.send_header("Content-Type", "text/event-stream; charset=utf-8")
    http.send_header("Cache-Control", "no-cache")
    http.send_header("Transfer-Encoding", "chunked")
    http.end_headers()
    http.last_written = time.monotonic()

    def keep_alive(_reply) -> None:
        if time.monotonic() - http.last_written >= KEEP_ALIVE:
            chunked(http, b": keep-alive\n\n")

    http.keep_alive = keep_alive


def begun_after(http: BaseHTTPRequestHandler, seconds: float) -> Callable[[object], None]:
    """What is called while a stream's first piece is awaited (``_Started``): once ``seconds`` have gone by from now the
    stream is begun and says that it waits; from then on ``begin_stream``'s own keeps it."""
    asked = time.monotonic()

    def keep_alive(_reply) -> None:
        if time.monotonic() - asked >= seconds:
            begin_stream(http)
            chunked(http, b": waiting\n\n")

    return keep_alive


def read_body(http: BaseHTTPRequestHandler, most: int = MAX_BODY) -> dict:
    """A request's body: one JSON object, of a length said and at most ``most`` bytes."""
    try:
        length = int(http.headers.get("Content-Length", ""))
    except ValueError:
        raise _Bad(411, "the request must say how long its body is") from None
    if not 0 < length <= most:
        raise _Bad(413, f"the body must be between 1 and {most} bytes")
    try:
        request = json.loads(http.rfile.read(length))
    except ValueError:
        raise _Bad(400, "the body is not JSON") from None
    if not isinstance(request, dict):
        raise _Bad(400, "the body must be a JSON object")
    return request


def logged_failure(job) -> None:
    """What went wrong with a request answered "failed": the asker is told no more, so it is kept in the front's log."""
    print(f"FAILED request {job}:\n{traceback.format_exc().rstrip()}", flush=True)


def _refuse(http: BaseHTTPRequestHandler, api: ApiFormat, status: int, body: dict, headers: dict[str, str] | None = None) -> None:
    """A refusal: an answer of its own, or, in a stream begun while the model loaded, its last event as ``api`` says it."""
    if getattr(http, "stream_begun", False):
        _end_stream(http, api.refused_in_stream(status, body))
    else:
        _send(http, status, body, headers)


def _end_stream(http: BaseHTTPRequestHandler, event: bytes) -> None:
    http.close_connection = True  # no "[DONE]": the stream ends with what went wrong
    try:
        http.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(event), event))
    except OSError:
        pass


def _send(http: BaseHTTPRequestHandler, status: int, body: dict, headers: dict[str, str] | None = None) -> None:
    data = json.dumps(body, ensure_ascii=False).encode()
    if getattr(http, "stream_begun", False):  # begun while the model loaded: a refusal is an error event
        return _end_stream(http, error_event(body))
    if status >= 400:
        http.close_connection = True  # the request's body may not have been read; nothing more is taken on this connection
    try:
        http.send_response(status)
        http.send_header("Content-Type", "application/json; charset=utf-8")
        http.send_header("Content-Length", str(len(data)))
        if status >= 400:
            http.send_header("Connection", "close")
        for name, value in (headers or {}).items():
            http.send_header(name, value)
        http.end_headers()
        http.wfile.write(data)
    except OSError:
        pass  # the caller went away
