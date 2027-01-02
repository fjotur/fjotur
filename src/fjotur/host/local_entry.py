"""The pool's LLM entry on a machine that is not its driver: the same address as on the driver, answered from there.

A coding tool runs on the machine its person sits at, and that is seldom the driver (an always-on machine in a
corner). So a host of the owner's other machines listens on its own loopback address, at the port the driver's entry
has, and hands every request there over a ``Channel``; what comes back goes to the caller as it comes.

The four formats the entry answers (OpenAI's, Anthropic's, the Responses API and Ollama's) pass as they are, with their
streams piece by piece; which paths and headers go is a list the driver holds to (``member_entry``). The key differs:
the caller gives this machine's own, which never leaves it, and the channel proves the machine to the driver, whose
entry then takes the request with the driver's key. Which machines may, and whether one was taken back, is decided
there; the key here only keeps other programs of this machine from the pool. A website open in its browser is kept out
by its headers (``Host``, ``Origin``) before the key is looked at.

The driver may be several minutes from the first byte (a long prompt read while every seat is taken, a model loaded
again), so the caller's connection is watched while waiting: a caller that leaves closes the exchange, and the
driver's entry stops its job as it does for a caller of its own.
"""

from __future__ import annotations

import contextlib
import hmac
import ipaddress
import json
import queue
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler
from typing import Protocol

from ..entry_http import BATCH_PATHS, gone, normal_path
from ..member_entry import AT_ONCE, HEADERS, PATHS, Refused, Unreachable
from ..own_port import OwnPortServer

# Said by each side of a connection about itself alone, or recomputed for the body as it is sent on.
HOP = {"connection", "keep-alive", "proxy-connection", "transfer-encoding", "te", "trailer", "upgrade", "host",
       "content-length"}
WROTE_HERE = {"server", "date"}  # this server writes its own
LOOK_EVERY_S = 0.5  # how often a caller is looked at while the driver has not answered
# The driver carries AT_ONCE requests of one machine and turns the next away. On the driver itself a program that asks more
# at once has them wait in line, so here they wait too, and are not refused; what is answered at once (the models, a
# count) has a place of its own, and does not wait behind long answers.
QUICK = frozenset(path for path, (methods, _) in PATHS.items() if "POST" not in methods or path.endswith(("_tokens", "/show", "/load")))
QUICK_AT_ONCE = 1


class Exchange(Protocol):
    def head(self) -> tuple[int, list[tuple[str, str]]]:
        """Waits for the driver's entry to answer: its status and headers."""
        ...

    def chunks(self) -> Iterator[bytes]:
        """The answer's body, piece by piece as it comes; it ends where the answer ends."""
        ...

    def close(self) -> None:
        """From any thread, at any time: the caller is gone, or all is read. The driver's entry hears the caller left."""
        ...


class Channel(Protocol):
    def send(self, method: str, path: str, headers: list[tuple[str, str]], body: bytes) -> Exchange:
        """Hands one request to the driver's entry, without waiting for it to answer."""
        ...


def passed_on(headers: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """A request's headers as they go to the driver: only those a format needs, so never this machine's key."""
    return [(name, value) for name, value in headers if name.lower() in HEADERS]


class _Bad(Exception):
    def __init__(self, status: int, why: str):
        super().__init__(why)
        self.status = status


def body_of(headers, rfile, most: int) -> bytes:
    """A request's body, whole: as long as it says, or in the pieces some clients send it in (``chunked``). ``_Bad``
    where it says both, neither clearly, or is more than ``most``."""
    lengths, coded = headers.get_all("Content-Length") or [], headers.get_all("Transfer-Encoding") or []
    if len(lengths) + len(coded) > 1:
        raise _Bad(400, "a request says once how long its body is")
    if coded:
        if coded[0].strip().lower() != "chunked":
            raise _Bad(501, "a body is sent whole, or in chunks")
        return _chunks(rfile, most)
    said = lengths[0].strip() if lengths else "0"
    if not (said.isascii() and said.isdigit()):
        raise _Bad(400, "a request says how long its body is, in digits")
    length = int(said) if len(said) < 16 else most + 1
    if length > most:
        raise _too_large(most)
    body = rfile.read(length) if length else b""
    if len(body) != length:
        raise _Bad(400, "the body ended before it was all here")
    return body


def _too_large(most: int) -> _Bad:
    return _Bad(413, f"the body is larger than {most // 2**20} MB" if most else "this takes no body")


def _chunks(rfile, most: int) -> bytes:
    parts, had = [], 0
    while True:
        size = rfile.readline(1024).split(b";", 1)[0].strip()
        if not size or len(size) > 15 or size.strip(b"0123456789abcdefABCDEF"):
            raise _Bad(400, "the body's chunks are not as they should be")
        count = int(size, 16)
        if not count:
            break
        had += count
        if had > most:
            raise _too_large(most)
        parts.append(rfile.read(count))
        if len(parts[-1]) != count or rfile.readline(3) not in (b"\r\n", b"\n"):
            raise _Bad(400, "the body's chunks are not as they should be")
    for _ in range(100):  # what may follow the last chunk is read past
        if rfile.readline(8192) in (b"\r\n", b"\n", b""):
            return b"".join(parts)
    raise _Bad(400, "the body's chunks are not as they should be")


def error_body(path: str, status: int, message: str, code: str) -> tuple[str, bytes]:
    """An error said here, in the shape the caller's format gives its errors."""
    if path.startswith(("/v1/messages", "/messages")):
        kind = {401: "authentication_error", 403: "permission_error", 404: "not_found_error", 413: "request_too_large",
                429: "rate_limit_error"}.get(status, "invalid_request_error" if status < 500 else "api_error")
        said = {"type": "error", "error": {"type": kind, "message": message}}
    elif path.startswith("/api/") or path == "/":
        said = {"error": message}
    else:
        kind = {401: "authentication_error", 429: "rate_limit_error"}.get(status, "invalid_request_error" if status < 500 else "server_error")
        said = {"error": {"message": message, "type": kind, "code": code}}
    return "application/json", json.dumps(said).encode()


class LocalEntry:
    """The entry's address on this machine. ``accepts`` says whether a key given is this machine's own."""

    def __init__(self, channel: Channel, accepts: Callable[[bytes], bool], *, bind: str = "127.0.0.1", port: int = 0):
        if not ipaddress.ip_address(bind).is_loopback:
            raise ValueError(f"{bind} is not a loopback address: this entry is for this machine's own programs")
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args) -> None:
                pass

            def do_GET(self) -> None:
                outer._handle(self)

            do_POST = do_PUT = do_DELETE = do_HEAD = do_GET

        self._channel, self._accepts = channel, accepts
        self._quick, self._long = threading.BoundedSemaphore(QUICK_AT_ONCE), threading.BoundedSemaphore(AT_ONCE - QUICK_AT_ONCE)
        class Server(OwnPortServer):
            request_queue_size = 256  # as the driver's entry has it: several who ask at the same moment are all let in

        self._server = Server((bind, port), Handler)
        self._server.daemon_threads = True
        self.address = self._server.server_address[:2]
        self._hosts = {f"{name}:{self.address[1]}" for name in ("127.0.0.1", "localhost")}
        self._thread = threading.Thread(target=self._server.serve_forever, name="local-entry", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    def _say(self, http: BaseHTTPRequestHandler, path: str, status: int, message: str, code: str, after: int | None = None) -> None:
        kind, data = error_body(path, status, message, code)
        http.close_connection = True  # the request's body may not have been read: nothing more is taken on this connection
        http.send_response(status)
        if after is not None:
            http.send_header("Retry-After", str(after))
        http.send_header("Content-Type", kind)
        http.send_header("Content-Length", str(len(data)))
        http.end_headers()
        if http.command != "HEAD":
            http.wfile.write(data)

    def _handle(self, http: BaseHTTPRequestHandler) -> None:
        path = normal_path(http.path)  # as the entry reads it: the query some tools add changes nothing
        if (http.headers.get("Host") or "").lower() not in self._hosts or http.headers.get("Origin") is not None:
            return self._say(http, path, 403, "this address is for programs of this machine, not for a web page", "not_allowed")
        # Either header may carry it, as on the driver: some tools send both, one of them left from another service.
        bearer, key = http.headers.get("Authorization", ""), http.headers.get("x-api-key", "")
        given = [bearer[len("Bearer "):] if bearer.startswith("Bearer ") else "", key]
        if not any([self._accepts(one.encode("utf-8", "surrogateescape")) for one in given if one]):
            return self._say(http, path, 401, "missing or wrong key", "invalid_api_key")
        if path.startswith(BATCH_PATHS):
            return self._say(http, path, 404, "files and batches are not taken on this machine yet: use them on the pool's first machine, "
                             "its driver, at the address and with the key its API page shows", "driver_only")
        if path not in PATHS:
            return self._say(http, path, 404, f"{path} is not answered on this machine; what else the pool answers, it does on its driver", "not_found")
        try:
            body = body_of(http.headers, http.rfile, PATHS[path][1])
        except _Bad as why:
            return self._say(http, path, why.status, str(why), "bad_request")
        with self._place(http, path) as had:
            if not had:
                http.close_connection = True
                return
            exchange = self._channel.send(http.command, path, passed_on(http.headers.items()), body)
            try:
                self._answer(http, path, exchange)
            finally:
                exchange.close()

    @contextlib.contextmanager
    def _place(self, http: BaseHTTPRequestHandler, path: str) -> Iterator[bool]:
        """One of the places the driver has for this machine, waited for; False where the caller left meanwhile."""
        places = self._quick if path in QUICK else self._long
        while not places.acquire(timeout=LOOK_EVERY_S):
            if gone(http):
                yield False
                return
        try:
            yield True
        finally:
            places.release()

    def _answer(self, http: BaseHTTPRequestHandler, path: str, exchange: Exchange) -> None:
        # The exchange is waited on in a thread of its own, so that this one can look at the caller meanwhile.
        # A caller that reads slowly holds the driver back, and not the answer in this machine's memory.
        came: queue.Queue = queue.Queue(maxsize=1)
        over = threading.Event()

        def hand(item) -> None:
            while not over.is_set():
                try:
                    return came.put(item, timeout=LOOK_EVERY_S)
                except queue.Full:
                    pass

        def read() -> None:
            try:
                hand(("head", exchange.head()))
                for chunk in exchange.chunks():
                    hand(("chunk", chunk))
                    if over.is_set():
                        return
                hand(("end", None))
            except Exception as error:  # noqa: BLE001 - handed to the caller's thread, which says it
                hand(("failed", error))

        threading.Thread(target=read, name="local-entry-exchange", daemon=True).start()
        try:
            self._give(http, path, came)
        finally:
            over.set()

    def _give(self, http: BaseHTTPRequestHandler, path: str, came: queue.Queue) -> None:
        started = False
        while True:
            try:
                what, it = came.get(timeout=LOOK_EVERY_S)
            except queue.Empty:
                if gone(http):
                    http.close_connection = True
                    return  # the finally closes the exchange: the driver's entry hears it
                continue
            if what == "failed":
                if started:  # the answer was begun: it can only be cut off
                    http.close_connection = True
                    return
                if isinstance(it, Refused):
                    return self._say(http, path, it.status, str(it), it.code, it.after)
                return self._say(http, path, 502, str(it) or "the pool's driver could not be reached", "unreachable")
            if what == "head":
                status, headers = it
                sized = any(name.lower() == "content-length" for name, _ in headers)
                http.send_response(status)
                for name, value in headers:
                    if name.lower() not in (HOP | WROTE_HERE) or (sized and name.lower() == "content-length"):
                        http.send_header(name, value)
                if not sized and http.command != "HEAD" and status not in (204, 304):
                    http.send_header("Transfer-Encoding", "chunked")
                http.end_headers()
                started = True
                continue
            try:
                if what == "chunk":
                    http.wfile.write(it if sized else b"%x\r\n%s\r\n" % (len(it), it))
                    http.wfile.flush()
                    continue
                if not sized and http.command != "HEAD" and status not in (204, 304):
                    http.wfile.write(b"0\r\n\r\n")
                    http.wfile.flush()
            except OSError:  # the caller left while the answer came
                http.close_connection = True
            return


def key_check(key: Callable[[], bytes]) -> Callable[[bytes], bool]:
    """``accepts`` for a key kept on this machine (read each time: a new one takes effect at once)."""
    return lambda given: hmac.compare_digest(given, key())
