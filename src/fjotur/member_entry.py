"""The pool's LLM entry for the owner's other machines: a request carried over the meeting point to the entry on the
driver, and its answer back, a piece at a time.

A machine comes in by its own credential, as with everything it asks. What it may ask is decided on the driver, before
a byte of the request's body is taken: whether that machine may (``members``), how much at once (``Gate``), and which
path, method, headers and length (``PATHS``, ``HEADERS``). What reaches the entry is written here from those lists, not
passed on as it came, and with the entry's own key, which the machine never sees.

    machine -> driver   {"entry": {"method", "path", "headers", "length"}}      the first message
    driver -> machine   {"go": true}   or   {"refused": why, "status", "code", "after"}
    machine -> driver   {"piece": bytes} ...          the body, as long as was said
    driver -> machine   {"wait": true} ...            while nothing is written yet
                        {"head": [status, headers]}, {"piece": bytes} ..., {"end": true}   or   {"failed": why}

Either side closing the connection is the other's word that nobody waits any more. One connection carries one request.
"""

from __future__ import annotations

import collections
import contextlib
import http.client
import queue
import socket
import ssl
import threading
import time
from collections.abc import Callable, Iterator, Mapping

from . import wire
from .link import TransportError, _context, _Link

PIECE = 64 * 2**10  # bytes of a body held at a time, in either direction
SAID_MOST = 16 * 2**10  # a request's path and headers together
SMALL = 1024  # what any message after the first may say beside its bytes
QUIET_S = 60.0  # a body, or a reader of the answer, that stands still this long is given up
WAIT_EVERY_S = 15.0  # how often a machine is told that its answer is still awaited
LOOK_EVERY_S = 0.5  # how often a machine that waits is looked at
AT_ONCE, AT_ONCE_IN_ALL, A_MINUTE = 8, 32, 120

_CHAT, _LONG, _NONE = 4 * 2**20, 32 * 2**20, 0  # the most a body may be: what the entry itself takes there
# What a member may ask: each path whole, with its methods and the most its body may be. Files and batches are not
# here: the entry keeps them for whoever has its key, and one machine would read another's.
PATHS: dict[str, tuple[frozenset[str], int]] = {
    **{path: (frozenset({"POST"}), most) for path, most in (
        ("/v1/chat/completions", _CHAT), ("/v1/messages", _LONG), ("/v1/messages/count_tokens", _LONG), ("/messages", _LONG),
        ("/messages/count_tokens", _LONG), ("/v1/responses", _LONG), ("/v1/responses/input_tokens", _LONG), ("/responses", _LONG),
        ("/responses/input_tokens", _LONG), ("/api/chat", _LONG), ("/api/generate", _LONG), ("/api/show", _CHAT),
        ("/v1/models/load", 1024))},
    **{path: (frozenset({"GET"}), _NONE) for path in ("/v1/models", "/api/tags", "/api/version", "/api/ps", "/")}}
HEADERS = frozenset({"content-type", "accept", "user-agent", "anthropic-version", "anthropic-beta", "openai-beta"})
ANSWERED = frozenset({"content-type", "content-length", "retry-after", "x-request-id", "request-id"})


class Unreachable(Exception):
    """The driver could not be reached, or the line to it broke before its entry answered."""


class Refused(Exception):
    """The driver does not take this request from this machine: how that is said to whoever asked."""

    def __init__(self, why: str, status: int = 403, code: str = "not_allowed", after: int | None = None):
        super().__init__(why)
        self.status, self.code, self.after = status, code, after


class Gate:
    """How many requests are carried at once, for a machine and in all, and how many a machine begins in a minute."""

    def __init__(self, at_once: int = AT_ONCE, in_all: int = AT_ONCE_IN_ALL, a_minute: int = A_MINUTE,
                 clock: Callable[[], float] = time.monotonic):
        self._at_once, self._in_all, self._a_minute, self._clock = at_once, in_all, a_minute, clock
        self._now: collections.Counter[str] = collections.Counter()
        self._began: dict[str, collections.deque] = {}
        self._lock = threading.Lock()

    @contextlib.contextmanager
    def one(self, machine: str) -> Iterator[None]:
        """Room for one more, for as long as it lasts; ``Refused`` where there is none."""
        with self._lock:
            at, began = self._clock(), self._began.setdefault(machine, collections.deque())
            while began and at - began[0] >= 60:
                began.popleft()
            if len(began) >= self._a_minute:
                raise Refused(f"this machine began {self._a_minute} requests within a minute; try again shortly", 429, "busy",
                              int(60 - (at - began[0])) + 1)
            began.append(at)  # also one turned away below: asking again at once is what is held back here
            if self._now[machine] >= self._at_once or self._now.total() >= self._in_all:
                raise Refused("as many requests as are carried at once are under way; try again shortly", 429, "busy", 5)
            self._now[machine] += 1
        try:
            yield
        finally:
            with self._lock:
                self._now[machine] -= 1
                if not self._now[machine]:
                    del self._now[machine]


def _plain(text) -> bool:
    return isinstance(text, str) and all(" " <= c <= "~" for c in text)


def request_of(asked) -> tuple[str, str, list[tuple[str, str]], int]:
    """The method, path, headers and body's length asked for, where all of it is on the lists; else ``Refused``."""
    bad = Refused("not a request as they are asked here", 400, "bad_request")
    if not isinstance(asked, Mapping) or set(asked) != {"method", "path", "headers", "length"}:
        raise bad
    method, path, headers, length = asked["method"], asked["path"], asked["headers"], asked["length"]
    if not isinstance(method, str) or not _plain(path) or type(length) is not int or length < 0 or not isinstance(headers, (list, tuple)):
        raise bad
    if path not in PATHS:  # compared whole and never read into: no list here has a path with a %, a \ or a ? in it
        raise Refused("this is not answered on another machine than the pool's driver; ask it there", 404, "not_found")
    methods, most = PATHS[path]
    if method not in methods:
        raise Refused(f"{path} is not asked with that method", 405, "bad_request")
    if length > most:
        raise Refused(f"the body is larger than {most // 2**20} MB" if most else "this takes no body", 413, "bad_request")
    kept, size = [], 0
    for header in headers:
        if not isinstance(header, (list, tuple)) or len(header) != 2 or not all(_plain(part) for part in header):
            raise bad
        name, value = header
        size += len(name) + len(value)
        if name.lower() not in HEADERS or name.lower() in {k for k, _ in kept}:
            raise bad  # the machine's own side leaves out the others: one that comes was not sent by it
        kept.append((name.lower(), value))
    if size > SAID_MOST:
        raise bad
    return method, path, kept, length


def _expect(link, *kinds: str):
    """The next message, which must be one of these with nothing beside it."""
    said = link.receive()
    if not isinstance(said, dict) or len(said) != 1 or next(iter(said)) not in kinds:
        raise wire.WireError("not what comes here")
    return next(iter(said.items()))


def _piece(value) -> bytes:
    if not isinstance(value, bytes) or not value:
        raise wire.WireError("a piece is bytes")
    return value


class EntryRequest:
    """One request to the pool's entry on this machine, with the entry's own key, its body given a piece at a time."""

    def __init__(self, port: int, key: str, method: str, path: str, headers: list[tuple[str, str]], length: int, quiet_s: float = QUIET_S):
        self._link = http.client.HTTPConnection("127.0.0.1", port, timeout=quiet_s)
        self._asked, self._length = (method, path, [*headers, ("Authorization", f"Bearer {key}")]), length
        self._answer: http.client.HTTPResponse | None = None

    def begin(self) -> None:
        self._link.connect()

    def give(self, body: Iterator[bytes]) -> None:
        method, path, headers = self._asked
        self._link.putrequest(method, path, skip_accept_encoding=True)
        for name, value in headers:
            self._link.putheader(name, value)
        if method == "POST":
            self._link.putheader("Content-Length", str(self._length))
        self._link.endheaders()
        for piece in body:
            self._link.send(piece)
        self._link.sock.settimeout(None)  # the first word may be many minutes away; whoever waits is looked at instead

    def head(self) -> tuple[int, list[tuple[str, str]]]:
        self._answer = self._link.getresponse()
        return self._answer.status, self._answer.getheaders()

    def chunks(self, size: int) -> Iterator[bytes]:
        while chunk := self._answer.read1(size):
            yield chunk

    def close(self) -> None:
        """From any thread: the entry sees its caller gone, and stops the job."""
        sock = self._link.sock
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        self._link.close()


class DriverSide:
    """What a meeting point does with a member's request: ``open_entry`` (method, path, headers) gives an exchange with
    the pool's entry on this machine (``EntryRequest``). ``vouch``: from a member's identity, the headers by which the
    entry knows whose request it is (``vouched.headers_for``); without it the entry takes it for the key holder's."""

    def __init__(self, open_entry, gate: Gate | None = None, clock: Callable[[], float] = time.monotonic,
                 quiet_s: float = QUIET_S, wait_every_s: float = WAIT_EVERY_S, look_every_s: float = LOOK_EVERY_S,
                 vouch: Callable[[str], Mapping[str, str]] = lambda member: {}):
        self._vouch = vouch
        self._open, self._gate, self._clock = open_entry, gate or Gate(), clock
        self._quiet, self._wait_every, self._look_every = quiet_s, wait_every_s, look_every_s

    def serve(self, link: _Link, machine: str, asked, member: str) -> None:
        """One request of ``machine``, whose right to ask was looked up and whose identity is ``member``. Returns when it is over; the caller closes."""
        link.sock.settimeout(self._quiet)
        link.max_message, link.max_description = PIECE, SMALL
        try:
            with self._gate.one(machine):
                method, path, headers, length = request_of(asked)
                exchange = self._open(method, path, [*headers, *self._vouch(member).items()], length)
                try:
                    self._carry(link, exchange, length)
                finally:
                    exchange.close()
        except Refused as why:
            link.send({"refused": str(why), "status": why.status, "code": why.code, "after": why.after})

    def _carry(self, link: _Link, exchange, length: int) -> None:
        def body() -> Iterator[bytes]:
            left = length
            while left:
                piece = _piece(_expect(link, "piece")[1])
                if len(piece) > left:
                    raise wire.WireError("more than was said")
                left -= len(piece)
                yield piece

        try:
            exchange.begin()
        except Exception as error:  # noqa: BLE001 - said without its text, which is this machine's own
            link.send({"failed": f"the pool's entry could not be reached ({type(error).__name__})"})
            return
        link.send({"go": True})
        exchange.give(body())  # an error here is the machine's going, or the entry's: either way it is over
        came: queue.Queue = queue.Queue(maxsize=1)
        over = threading.Event()

        def hand(item) -> None:
            while not over.is_set():
                try:
                    return came.put(item, timeout=self._look_every)
                except queue.Full:
                    pass

        def read() -> None:
            try:
                hand(("head", exchange.head()))
                for chunk in exchange.chunks(PIECE):
                    hand(("piece", chunk))
                hand(("end", True))
            except Exception as error:  # noqa: BLE001 - told to the machine below, by its kind alone
                hand(("failed", f"the pool's entry did not answer ({type(error).__name__})"))

        threading.Thread(target=read, name="member-entry", daemon=True).start()
        try:
            said_at, begun = self._clock(), False
            while True:
                try:
                    what, it = came.get(timeout=self._look_every)
                except queue.Empty:
                    if link.other_end_gone():
                        return
                    if self._clock() - said_at >= self._wait_every:
                        link.send({"wait": True})
                        said_at = self._clock()
                    continue
                if what == "head":
                    begun, it = True, [it[0], [[k, v] for k, v in it[1] if k.lower() in ANSWERED]]
                if what == "failed" and begun:
                    return  # an answer begun can only be cut off: closing says it
                link.send({what: it})
                said_at = self._clock()
                if what in ("end", "failed"):
                    return
        finally:
            over.set()


class PoolExchange:
    """One request from this machine to the pool's entry (``host.local_entry.Exchange``)."""

    def __init__(self, where: Callable[[], tuple[tuple[str, int], str, str]], method: str, path: str,
                 headers: list[tuple[str, str]], body: bytes, quiet_s: float = QUIET_S):
        self._where, self._quiet = where, quiet_s
        kept = {name.lower(): value for name, value in headers if name.lower() in HEADERS and _plain(value)}
        self._asked = {"method": method, "path": path, "headers": [[k, v] for k, v in kept.items()], "length": len(body)}
        self._body, self._link, self._closed, self._lock = body, None, False, threading.Lock()

    def _connected(self) -> _Link:
        address, identity, secret = self._where()
        raw = socket.create_connection(address, timeout=self._quiet)
        try:
            raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            link = _Link(_context(secret.encode(), server=False, identity=identity).wrap_socket(raw), PIECE)
        except BaseException:
            raw.close()
            raise
        with self._lock:
            if self._closed:
                link.close()
                raise Unreachable("the caller left")
            self._link = link
        return link

    def _next(self, *kinds: str):
        while True:
            what, it = _expect(self._link, "wait", *kinds)
            if what != "wait":
                return what, it

    def head(self) -> tuple[int, list[tuple[str, str]]]:
        try:
            link = self._connected()
            link.send({**wire.hello_versions(), "entry": self._asked})
            said = link.receive()
            if not isinstance(said, dict) or not ("go" in said or "refused" in said or "failed" in said):
                raise wire.WireError("not what comes here")
            if "refused" in said:
                raise _refusal(said)
            if "failed" in said:
                raise Unreachable(str(said["failed"])[:200])
            for at in range(0, len(self._body), PIECE):
                link.send({"piece": self._body[at:at + PIECE]})
            self._body = b""
            what, it = self._next("head", "failed")
            if what == "failed":
                raise Unreachable(str(it)[:200])
            status, headers = it
            if type(status) is not int or not 200 <= status <= 599 or not all(_plain(k) and _plain(v) for k, v in headers):
                raise wire.WireError("not an answer's beginning")
            return status, [(k, v) for k, v in headers if k.lower() in ANSWERED]
        except (OSError, ssl.SSLError, TransportError, wire.WireError, KeyError, TypeError, ValueError) as error:
            self._done()
            raise Unreachable(f"the pool's driver did not answer ({type(error).__name__})") from error
        except (Refused, Unreachable):
            self._done()
            raise

    def _done(self) -> None:
        if self._link is not None:
            self._link.close()

    def chunks(self) -> Iterator[bytes]:
        try:
            while True:  # a line that breaks raises here: an answer cut short is not one that ended
                what, it = self._next("piece", "end")
                if what == "end":
                    return
                yield _piece(it)
        finally:
            self._done()

    def close(self) -> None:
        with self._lock:
            self._closed, link = True, self._link
        if link is not None:
            link.abort()  # tells the driver, and wakes a thread that waits on it, which closes it (``link._wake``)


def _refusal(said: dict) -> Refused:
    status, code, after = said.get("status"), said.get("code"), said.get("after")
    return Refused(str(said["refused"])[:500], status if type(status) is int and 400 <= status <= 599 else 403,
                   code if isinstance(code, str) and _plain(code) else "not_allowed", after if type(after) is int and 0 < after <= 3600 else None)


class PoolChannel:
    """Requests from this machine to the pool's entry, each over a connection of its own. ``where``: the meeting point's
    address and this machine's identity and secret, read for each request (joining again changes them)."""

    def __init__(self, where: Callable[[], tuple[tuple[str, int], str, str]]):
        self._where = where

    def send(self, method: str, path: str, headers: list[tuple[str, str]], body: bytes) -> PoolExchange:
        return PoolExchange(self._where, method, path, headers, body)
