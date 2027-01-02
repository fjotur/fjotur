"""A device agent reachable from another process or machine.

``AgentServer`` puts one device agent behind a socket. ``RemoteAgent`` is what
the other side holds: it has the device agent's methods, so a coordinator
cannot tell a device in its own process from one across a network.

What a caller can make a device do is limited on the device's side:

- Connections are encrypted and both ends must hold the same secret (TLS with
  a pre-shared key). Without the secret nothing is answered.
- The server listens on the address it is given, the loopback address unless
  told otherwise, and refuses any other address unless that is asked for.
- Only weights on the list given at start can be assigned. A caller cannot
  make the device fetch or open anything else.
- A device that listens hands work on only to peers it was told about at
  start, by name. A device that came to a meeting point hands on to any
  device that came to the same one, reached through it, and is taken at its
  word for its own name: whoever holds the secret is trusted with both. A
  request never supplies an address.

No call is ever repeated automatically. If a reply is lost the caller does
not know whether the work was done; the position check on each pass
(``at``) is what keeps a second attempt from landing in the wrong place.
"""

from __future__ import annotations

import dataclasses
import hashlib
import ipaddress
import re
import secrets
import select
import socket
import ssl
import sys
import threading
import time
import weakref
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence

from . import wire
from .link import TransportError, _context, _Link, _wake, server_context_for  # the connection itself knows nothing of models
from .agent import AgentError, DeviceAgent, NoSeat
from .contract import Array, ChunkRef, JobState, Output, Sampling, Slot, Update
from .engine import CannotTakeBack, EngineError, NoRoom, NotOffered
from .where import Where, where_of
from .members import SUPPLIER_WHY

DEFAULT_TIMEOUT = 30.0  # seconds without a byte before a connection is given up
REFUSED_AGAIN = 3.0  # seconds before a device a meeting point refused asks again
HOLDER_ANSWERS = 2.0  # seconds a name's holder has to answer when another device says its name
HEARD_WITHIN = 10.0  # a device that sent something over a connection put through this long ago is here, answering or not
STILL_HERE = 3.0  # seconds after its last sign of life that a device's name is still held for it
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
LOADING_TIMEOUT = 1800.0  # changing a device's table can mean loading a large model
# A pass over many positions (a long prompt read in one go) takes longer than one over a few, the more so on a busy
# machine: a request that carries them is waited for this much longer for each, before its silence counts as a loss.
# 4,000 positions: 400 s more (a 27B model's 39 layers read them in about 80 s on a quiet processor).
READING_S_PER_POSITION = 0.1
MAX_MESSAGE = 8 * 2**30
# What one who holds a key, perhaps only an invite's, can make a meeting point hold before it has said who it is: a first
# message carries no arrays, and must have come in full this long after the connection was taken.
GREETING_PAYLOAD = 64 * 2**10
GREETING_WITHIN = 20.0  # a Wi-Fi link has been seen to stall a handshake for seconds
# An error said back is cut to this many characters (at most six bytes each once written): what went wrong may quote
# what was asked, and whoever asked need not be sent back as much as it sent.
ERROR_CHARACTERS = 8000
# The reasons connections were turned away are kept, counted and printed; they may quote what the other end said, so
# each is cut short, and past so many kinds the rest are counted together.
REASON_CHARACTERS, REASONS = 200, 100
OTHER_REASONS = "other reasons"
# Connections not yet past their handshake (at the meeting point, also their first message), at most: from one
# address, and in all. Each takes a thread until it is through or its time is up. A front opens a connection a job
# through the meeting point, so a busy one may have a few dozen handshakes under way at once from one address (its
# own machine); these are above that, and keep anyone who only opens connections from taking every thread.
UNVERIFIED_PER_ADDRESS, UNVERIFIED_IN_ALL = 32, 256


class _Unverified:
    """Who has connections waiting to be verified, and how many: a new one is let in only under both bounds."""

    def __init__(self, per_address: int = UNVERIFIED_PER_ADDRESS, in_all: int = UNVERIFIED_IN_ALL) -> None:
        self._per_address, self._in_all = per_address, in_all
        self._waiting: dict[str, int] = {}
        self._lock = threading.Lock()

    def enter(self, address: str) -> bool:
        with self._lock:
            if self._waiting.get(address, 0) >= self._per_address or sum(self._waiting.values()) >= self._in_all:
                return False
            self._waiting[address] = self._waiting.get(address, 0) + 1
            return True

    def leaving(self, address: str):
        """A call that lets the connection's place go, once however often it is called."""
        left = threading.Event()

        def leave() -> None:
            if left.is_set():
                return
            left.set()
            with self._lock:
                self._waiting[address] -= 1
                if not self._waiting[address]:
                    del self._waiting[address]
        return leave

_ERRORS = {"AgentError": AgentError, "EngineError": EngineError, "NotOffered": NotOffered, "NoRoom": NoRoom, "NoSeat": NoSeat,
           "CannotTakeBack": CannotTakeBack,
           "NotImplementedError": NotImplementedError}


def _weights_in(value) -> Iterator[str]:
    """Every weights name a request mentions, wherever it sits."""
    if isinstance(value, (ChunkRef, JobState, Update)):
        yield value.weights
    elif isinstance(value, Slot):
        yield from _weights_in(value.chunks)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _weights_in(key)
            yield from _weights_in(item)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            yield from _weights_in(item)


def _examples(value) -> list[tuple]:
    """Training data as it arrived: pairs of what is read and what should follow each position."""
    return [(inputs, list(targets)) for inputs, targets in value]


# The requests a device of this release answers (``AgentServer._call``), said in its hello: what a device can do is for the
# device to say, as a list a caller checks before sending (as LSP's capabilities and SSH's ext-info do), not for the
# caller to work out from a version number. A test keeps the list and the requests answered the same.
DEVICE_OPS = ("generate", "run", "run_in_order", "assign", "loading", "cancel", "rewind", "stop", "tokens_read", "export_state", "import_state", "fork",
              "give_state", "drop", "idle", "size_of", "told_of", "numerics", "train_step", "evaluate", "apply_update", "table", "live",
              "time_layers", "time_concurrency", "settled_since", "job_holds_by_layer")
CHOOSES_WITHIN = "allowed"  # said beside the requests, not one of them: this device's run takes allowed (``contract.Allowed``)
DRAWS_NARROWED = "narrowed"  # likewise: this device draws with top_k, top_p and penalties (``contract.Sampling.narrowed``)
TAKES_DRAFT = "draft"  # likewise: this device's run takes draft and sure_above, and hands them and the tokens on


def _stop_listening(listener: socket.socket) -> None:
    """Close a listener a thread waits on in ``accept``. On Linux closing alone does not wake that thread, and the port
    goes on taking connections until one more has come; shutting it down first does. Elsewhere closing is enough, and
    shutting down a socket that is not connected may be refused."""
    try:
        listener.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    listener.close()


class AgentServer:
    def _ops(self) -> list[str]:
        """What this device answers: every request, and choosing among allowed tokens, and drawing with more than a
        temperature, only where its engine does."""
        return [*DEVICE_OPS, TAKES_DRAFT, *([CHOOSES_WITHIN] if self._agent.chooses_within() else []),
                *([DRAWS_NARROWED] if getattr(self._agent, "draws_narrowed", lambda: False)() else [])]

    def __init__(
        self,
        agent: DeviceAgent,
        secret: bytes,
        *,
        allowed_weights: Collection[str],
        bind: str = "127.0.0.1",
        port: int = 0,
        peers: Mapping[str, RemoteAgent] | None = None,
        allow_non_loopback: bool = False,
        timeout: float = DEFAULT_TIMEOUT,
        max_message: int = MAX_MESSAGE,
        join: tuple[str, int] | Where | None = None,
        spare: int = 3,
        machine: str | None = None,
        local_port: int | None = None,
        identity: str | None = None,
        build: str | None = None,
    ) -> None:
        """``build``: what this device process is (``build.fingerprint``), said in its hello, so that what was measured
        of an earlier process with the same one is kept. ``identity`` (with ``join``): who this device says it is to the meeting point, with ``secret`` as that
        identity's: its machine's credential (``m:<id>``); without one, its name and the pool's shared secret.

        ``local_port`` (with ``join``): also listen on that port of the loopback address, so that devices on this
        machine told of it (``peers``) hand work to this one directly instead of through the meeting point. What
        comes in there is held to the same secret and limits as anything else. 0 takes any free port.

        ``machine``: the name of the machine this device is a unit of (its host's), said to a meeting point so
        that devices on one machine can be told apart from devices on others; none says nothing.

        With ``join``, the device does not listen at all: it connects out
        to a meeting point at that address (``MeetingPoint``) and answers
        requests that come back over the connections it opened, keeping
        ``spare`` of them open and waiting. That is for a device nothing can
        connect to (behind a home router, on a phone network): it needs only
        to be able to reach the meeting point. What a caller can make it do
        is limited exactly as when it listens."""
        self._agent = agent
        self._allowed = frozenset(allowed_weights)
        self._peers = dict(peers or {})
        for peer in self._peers.values():
            peer.checks_choosing = False  # (``RemoteAgent.checks_choosing``)
        self._timeout, self._max_message = timeout, max_message
        self._links: set[_Link] = set()
        self._lock = threading.Lock()
        # A device measures one thing at a time. A measurement loads its chunk, fills it with jobs and unloads it at
        # the end, and goes on when the caller that asked is gone (a front restarted part way through): a second one
        # beside it, from the front that came next, found its chunk unloaded under it, and that front turned the
        # device away. The second waits for the first, or its caller's patience runs out and it asks again later.
        self._measuring = threading.Lock()
        self._closed = False
        self._unverified = _Unverified()
        self._listener, self._through = None, None
        self.join_failures: dict[str, int] = {}  # why attempts to reach the meeting point failed, and how often
        self.joined = False  # whether the meeting point last carried a request here (True) or could not be reached (False)
        self.failures: dict[str, int] = {}  # what went wrong here while carrying out a request, and how often
        self.instance = secrets.token_hex(8)  # this process, as apart from another that says the same name
        self.machine, self.build = machine, build
        self.local_address = None
        self._direct = frozenset(self._peers)  # the devices this one hands work to without the meeting point
        if join is not None:
            self._through = where_of(join)  # the meeting point: given, or looked up before each connection
            self._context = _context(secret, server=False, identity=identity or agent.name)
            self.address = None
            self._waiting, self._changed = 0, threading.Condition()
            threading.Thread(target=self._join, args=(self._through, spare), name=f"join-{agent.name}", daemon=True).start()
            if local_port is not None:
                self._server_context = _context(secret, server=True)
                self._listener = socket.create_server(("127.0.0.1", local_port))
                self.local_address = self._listener.getsockname()[:2]
                threading.Thread(target=self._accept, name=f"serve-local-{agent.name}", daemon=True).start()
            return
        if not ipaddress.ip_address(bind).is_loopback and not allow_non_loopback:
            raise ValueError(f"refusing to listen on {bind}: only loopback addresses unless explicitly allowed")
        self._context = self._server_context = _context(secret, server=True)
        self._listener = socket.create_server((bind, port))
        self.address = self._listener.getsockname()[:2]
        threading.Thread(target=self._accept, name=f"serve-{agent.name}", daemon=True).start()

    def close(self) -> None:
        self._closed = True
        if self._listener is not None:
            _stop_listening(self._listener)
        if self._through is not None:
            with self._changed:
                self._changed.notify_all()
        with self._lock:
            for link in list(self._links):
                link.abort()  # a thread reads each: closing alone would leave it waiting, and answering (``_wake``)

    def _peer(self, name: str):
        """The device this one hands work on to under that name: one it was
        told about at start, or, for a device that came to a meeting point,
        any other device that came there, reached through it."""
        with self._lock:
            if name not in self._peers:
                if self._through is None:
                    raise AgentError(f"this device has no peer called {name}")
                self._peers[name] = _Through(name, self._through, self._context, self._timeout, self._max_message)
                self._peers[name].checks_choosing = False  # (``RemoteAgent.checks_choosing``)
            return self._peers[name]

    def _join(self, where: Where, spare: int) -> None:
        """Keep ``spare`` connections to the meeting point open and waiting
        for a request, opening another whenever one of them takes one."""
        while not self._closed:
            with self._changed:
                self._changed.wait_for(lambda: self._closed or self._waiting < spare, 1.0)
                if self._closed or self._waiting >= spare:
                    continue
                self._waiting += 1  # counted before it is open, so that only as many are opened as are missing
            threading.Thread(target=self._come, args=(where,), daemon=True).start()

    def _come(self, where: Where) -> None:
        def no_longer_waiting() -> None:
            with self._changed:
                self._waiting -= 1
                self._changed.notify_all()

        address = where.now()
        try:
            try:
                raw = socket.create_connection(address, timeout=self._timeout)
            except OSError:
                where.failed(address)  # it may be somewhere else now
                raise
            raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            link = _Link(self._context.wrap_socket(raw), self._max_message)
            link.send({"hello": self._agent.name, "id": self.instance, **wire.hello_versions(), "ops": self._ops(),
                       **({"build": self.build} if self.build else {}),
                       **({"whole_model_only": True} if getattr(self._agent, "whole_model_only", lambda: False)() else {}),
                       **({"machine": self.machine} if self.machine else {}),
                       **({"direct": sorted(self._direct)} if self._direct else {})})
        except (OSError, ssl.SSLError) as error:
            self.join_failures[type(error).__name__ + ": " + str(error)] = self.join_failures.get(type(error).__name__ + ": " + str(error), 0) + 1
            self.joined = False
            time.sleep(1.0)  # the meeting point is not there yet, or will not have us: try again shortly
            no_longer_waiting()
            return
        # Once a connection has carried a request it belongs to whoever sent it, to use again or
        # not: only that end knows whether it is free. So it counts as waiting until its first
        # request and never again, and another fresh one is opened in its place.
        self._answer_on(link, on_first=no_longer_waiting)

    def _accept(self) -> None:
        while not self._closed:
            try:
                raw, peer = self._listener.accept()
            except OSError:
                return
            if not self._unverified.enter(peer[0]):
                raw.close()  # too many from there not yet through their handshake: nothing is answered
                continue
            threading.Thread(target=self._serve, args=(raw, self._unverified.leaving(peer[0])), daemon=True).start()

    def _serve(self, raw: socket.socket, verified=lambda: None) -> None:
        raw.settimeout(self._timeout)
        try:
            raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # a token goes out as soon as it is written
            sock = self._server_context.wrap_socket(raw, server_side=True)
        except (ssl.SSLError, OSError):
            raw.close()  # wrong secret, or not our protocol: nothing is answered
            return
        finally:
            verified()
        self._answer_on(_Link(sock, self._max_message))

    def _answer_on(self, link: _Link, on_first=None) -> None:
        """Answer the requests that arrive on one connection, until it ends.
        ``on_first`` is called once, when the first request arrives or the
        connection ends without one."""
        with self._lock:
            if self._closed:  # opened while this device was being closed: it answers nothing
                link.close()
                if on_first is not None:
                    on_first()
                return
            self._links.add(link)
        turned_away = False
        try:
            while True:
                link.sock.settimeout(None)  # an idle connection may wait for its next request
                request = link.receive()
                if self._closed:  # closed while this waited: a unit that has been closed answers nothing more
                    break
                if isinstance(request, dict) and "refused" in request:  # the meeting point will not have us
                    why = f"refused: {request['refused']}"
                    self.join_failures[why] = self.join_failures.get(why, 0) + 1
                    self.joined = False
                    time.sleep(REFUSED_AGAIN)
                    turned_away = True
                    break
                if on_first is not None:  # a connection to the meeting point: it carries requests here
                    on_first, told = None, on_first
                    self.joined = True
                    told()
                link.sock.settimeout(self._timeout)
                self._answer(link, request)
        except (TransportError, wire.WireError, OSError, ssl.SSLError):
            pass  # the caller went away or sent something malformed: drop the connection
        finally:
            if on_first is not None:
                if not self._closed and not turned_away:
                    time.sleep(1.0)  # it ended before any request came: not opened again at once, or a point that turns us away spins us
                on_first()
            with self._lock:
                self._links.discard(link)
            link.close()

    def _answer(self, link: _Link, request) -> None:
        try:
            if not isinstance(request, dict) or "op" not in request:
                raise wire.WireError("not a request")
            op, args = request["op"], request.get("args", {})
            if not isinstance(args, dict):
                raise AgentError("request is not well formed")
            named = [args["weights"]] if isinstance(args.get("weights"), str) else []  # a request that names weights in so many words
            for weights in (*named, *_weights_in(request)):
                if not isinstance(weights, str) or weights not in self._allowed:  # (what is no name is none of the allowed)
                    raise AgentError(f"weights not allowed on this device: {weights}")
            if op == "generate":
                return self._generate(link, args)
            try:
                answer = self._call(op, args)
            except (KeyError, TypeError, ValueError) as error:  # an argument missing or of the wrong kind
                raise AgentError(f"request is not well formed: {error!r}") from None
            except (AgentError, EngineError, NotImplementedError, TransportError):
                raise
            except Exception as error:
                # Anything else that went wrong while doing what was asked (weights that are allowed but are not there
                # to be read, say). The caller is told what, and so is whoever watches this device; dropping the
                # connection without a word left both guessing, and the caller trying again for ever.
                why = f"{type(error).__name__}: {str(error).splitlines()[0][:200] if str(error) else ''}"
                self.failures[why] = self.failures.get(why, 0) + 1
                raise AgentError(f"{self._agent.name} could not do this ({op}): {why}") from None
            try:
                link.send({"ok": answer})
            except wire.WireError as error:  # nothing of it has gone out: the caller is told, and the connection is as it was
                raise AgentError(f"{self._agent.name} cannot send its answer ({op}): {error}") from None
        except (AgentError, EngineError, NotImplementedError) as error:
            link.send({"error": type(error).__name__, "message": str(error)[:ERROR_CHARACTERS]})
        except TransportError as error:
            # A peer this device was to hand on to could not be reached. The caller is told so;
            # its connection to this device is fine.
            link.send({"error": "TransportError", "message": f"{self._agent.name} could not reach a peer: {error}"})

    def _call(self, op: str, args: dict):
        agent = self._agent
        if op in ("run", "run_in_order"):  # run_in_order: a run that may wait for the passes ahead of it (``wait_for``)
            if op == "run":
                args.pop("wait_for", None)
            then = []
            for name, ref in args.pop("then", []):
                then.append((self._peer(name), ref))
            chunk_id, ref, job = args.pop("chunk_id"), args.pop("ref"), args.pop("job")
            return agent.run(chunk_id, ref, job, then=then, **args)
        if op == "assign":
            return agent.assign(args["slots"])
        if op == "loading":
            return agent.loading()
        if op == "cancel":
            return agent.cancel(args["chunk_id"])
        if op == "rewind":
            return agent.rewind(args["ref"], args["job"], args["tokens"])
        if op == "stop":
            return agent.stop(args["job"], args.get("ref"))
        if op == "tokens_read":
            return agent.tokens_read(args["ref"], args["job"])
        if op == "export_state":
            return agent.export_state(args["ref"], args["job"])
        if op == "import_state":
            return agent.import_state(args["ref"], args["job"], args["state"])
        if op == "fork":
            return agent.fork(args["ref"], args["job"], args["as_job"], args.get("upto"))
        if op == "give_state":
            name, peer_ref = args["to"]
            # To itself: a job here takes over from another job here, under its own name.
            target = agent if name == agent.name else self._peer(name)
            return agent.give_state(args["ref"], args["job"], (target, peer_ref), args.get("as_job"))
        if op == "drop":
            return agent.drop(args["job"], args.get("ref"), stop=bool(args.get("stop", False)))
        if op == "idle":
            return agent.idle(args["job"], args.get("ref"), float(args.get("wait", 30.0)))
        if op == "size_of":
            return agent.size_of(args["refs"])
        if op == "job_holds_by_layer":
            held = agent.job_holds_by_layer(args["ref"])
            return None if held is None else {str(length): list(each) for length, each in held.items()}
        if op == "told_of":
            return agent.told_of(args["ref"])
        if op == "numerics":
            return list(agent.numerics(args["ref"]))
        if op == "train_step":
            return agent.train_step(args["chunk_id"], args["ref"], args["job"], _examples(args["examples"]))
        if op == "evaluate":
            return list(agent.evaluate(args["chunk_id"], args["ref"], args["job"], _examples(args["examples"])))
        if op == "apply_update":
            return agent.apply_update(args["ref"], args["updates"], float(args["rate"]), args.get("expect"))
        if op == "table":
            return list(agent.table)
        if op == "live":
            return agent.live()
        if op == "time_layers":
            from .measure import time_layers

            with self._measuring:
                timing = time_layers(agent, args["weights"], int(args["total_layers"]), **args.get("options", {}))
            # The two about layers that keep a matrix only where there are some: a coordinator before them took every
            # field it was sent, and refused one it did not know.
            beyond = {} if timing.takes_back and not timing.job_bytes else {"job_bytes": timing.job_bytes, "takes_back": timing.takes_back}
            # Likewise said only where they hold: what fixes how far a job can grow, and reading in pieces.
            beyond |= {"positions": timing.positions} if timing.positions is not None else {}
            beyond |= {"given_back": timing.given_back} if timing.given_back is not None else {}
            # (None and none read alike where ``takes_back`` is not so: said only where it is some)
            beyond |= {"goes_back": timing.goes_back} if timing.goes_back else {}
            beyond |= {"pieces": True} if timing.pieces else {}
            beyond |= {"table_before": timing.table_before} if timing.table_before is not None else {}
            beyond |= {"computes_table": True} if timing.computes_table else {}
            beyond |= {"after_wait": [list(point) for point in timing.after_wait]} if timing.after_wait else {}
            beyond |= ({"read_ms_per_position": timing.read_ms_per_position, "read_ms_per_pass": timing.read_ms_per_pass}
                       if timing.read_ms_per_position is not None else {})
            beyond |= {"read_not_timed": timing.read_not_timed} if timing.read_not_timed else {}
            beyond |= {"scored": timing.scored} if timing.scored is not None else {}
            beyond |= ({"drafts": True, "draft_state_bytes": timing.draft_state_bytes, "draft_job_bytes": timing.draft_job_bytes}
                       if timing.drafts else {})
            return {"ms_per_layer": timing.ms_per_layer, "ms_per_pass": timing.ms_per_pass,
                    "ms_to_score": timing.ms_to_score, "state_bytes": timing.state_bytes,
                    "hidden_bytes": timing.hidden_bytes, "samples": dict(timing.samples), **beyond}
        if op == "time_concurrency":
            # Timed here, on the device: tokens are sent on as fast as they are written, so a
            # caller at the other end of the connection cannot hold the jobs back to line them up.
            from .measure import time_concurrency

            with self._measuring:
                timing = time_concurrency(
                    agent, args["ref"], args["prompts"], batch=bool(args["batch"]),
                    counts=None if args["counts"] is None else tuple(args["counts"]),
                    tokens=int(args["tokens"]), repeats=int(args["repeats"]),
                    budget_ms=None if args.get("budget_ms") is None else float(args["budget_ms"]),  # (a newer caller's)
                )
            return {"ms_per_token": dict(timing.curve.ms_per_token), "samples": dict(timing.samples)}
        if op == "settled_since":
            return agent.settled_since(int(args.get("seq", 0)), int(args.get("limit", 5000)))
        raise NotImplementedError(f"unknown request: {op}")  # said as its own kind, so that no caller reads the text

    def _generate(self, link: _Link, args: dict) -> None:
        """What goes wrong is sorted as for any other request (``_answer``), also once the writing has begun: an
        engine looks at some of what it was given only when it is asked for the first token."""
        stream = None
        try:
            try:
                stream = self._agent.generate(
                    args["chunk_id"], args["ref"], args["job"], args["tokens"], args["max_tokens"], args.get("sampling") or Sampling(),
                    args.get("stop", ()), at=args.get("at"),
                )
                for token in stream:
                    link.send({"token": token})
                    if link.other_end_gone():
                        return  # nobody is listening: do not write the rest
            except (KeyError, TypeError, ValueError) as error:  # an argument missing or of the wrong kind
                raise AgentError(f"request is not well formed: {error!r}") from None
            except (AgentError, EngineError, NotImplementedError, TransportError, wire.WireError, OSError):
                raise  # (the last three: the caller's end of it, which whoever answers on this connection sees to)
            except Exception as error:
                why = f"{type(error).__name__}: {str(error).splitlines()[0][:200] if str(error) else ''}"
                self.failures[why] = self.failures.get(why, 0) + 1
                raise AgentError(f"{self._agent.name} could not do this (generate): {why}") from None
            link.send({"end": True})
        finally:
            if stream is not None:
                stream.close()  # a caller that went away gives the seat back


class MeetingPoint:
    """Where devices that cannot be connected to come: they connect here
    (``AgentServer(join=...)``), say their name, and wait. ``agent(name)``
    gives a handle that sends its requests over the connections that device
    opened; it is otherwise a ``RemoteAgent``.

    Both ends must hold the same secret, as everywhere. A device is taken at
    its word for its name: whoever holds the secret is trusted with that.
    But a name belongs to one process at a time. Each device process says an
    id of its own with its name; while the process that holds a name shows
    signs of life (a connection waiting here, or one taken in the last few
    seconds), another process saying the same name is refused and told so.
    Whether the holder is still there is not taken from its connections
    looking open, which they go on doing after a power cut: it is asked.
    A device that restarts gets its name back once the old process is seen
    to be gone. ``id_of`` tells which process holds a name now, which is how
    a caller notices that a device was replaced by another. Names in
    ``reserved`` are never given out, and a name must be plain (letters,
    digits, dot, dash, underscore).
    """

    def __init__(
        self,
        secret: bytes,
        *,
        bind: str = "127.0.0.1",
        port: int = 0,
        allow_non_loopback: bool = False,
        timeout: float = DEFAULT_TIMEOUT,
        max_message: int = MAX_MESSAGE,
        reserved: Collection[str] = (),
        clock: Callable[[], float] = time.monotonic,
        members=None,
        coordinators: Mapping[str, bytes] | None = None,
        relay_asks=None,
        entry=None,
        only_from: Callable[[str], bool] | None = None,
        greeting_within: float = GREETING_WITHIN,
    ) -> None:
        """``greeting_within``: seconds from taking a connection to having its first message in full (the handshake
        and the hello); one that takes longer is closed, however steadily its bytes come.

        ``only_from``: which addresses a connection may come from, asked before anything is read from it (a meeting
        point listening on the home network takes none from beyond it); without it, any.

        ``members`` (``members.Members``): each machine comes in with a credential of its own, and may only say
        names of its own units; without it, everyone holds ``secret``.

        ``coordinators``: who may ask what this meeting point knows (who is here, on which machine) and be put
        through to any device: the front and the job service of the pool's driver, each under its identity
        (``c:front``, ``c:jobs``) and secret. A meeting point that runs inside the front needs none."""
        if not ipaddress.ip_address(bind).is_loopback and not allow_non_loopback:
            raise ValueError(f"refusing to listen on {bind}: only loopback addresses unless explicitly allowed")
        self._members, self._only_from = members, only_from
        self._relay_asks = relay_asks  # (caller, method, path, body, identity) -> (status, answer): the driver host's asks, for members
        self._entry = entry  # (link, machine, asked, identity): one request to the pool's LLM entry carried (``member_entry.DriverSide.serve``)
        self._asking: weakref.WeakKeyDictionary[_Link, str] = weakref.WeakKeyDictionary()  # who has such a request open
        self._coordinators = dict(coordinators or {})
        self._context = _context(secret, server=True) if secret else None
        self._keys = _EitherKeys(self._coordinators, members, secret) if (members or self._coordinators) else None
        self._identities: dict[str, str] = {}  # name -> the identity its holder came in by
        self._reserved, self._clock = frozenset(reserved), clock
        self._ids: dict[str, str] = {}  # name -> the id of the process that holds it
        self._machines: dict[str, str] = {}  # name -> the machine its holder said it is on (if it said)
        self._direct: dict[str, frozenset] = {}  # name -> the devices its holder said it hands work to directly
        self._kinds: dict[str, str] = {}  # name -> what its holder said it is: "model" (a device agent) or "program" (a program unit)
        self._said: dict[str, dict] = {}  # name -> what its holder said it speaks: {"wire": [oldest, newest], "ops": [...] or None}
        self.put_through = 0  # hand-offs between devices carried through here
        self.serving: list | None = None  # the models the pool serves, as its front said them (None: not said yet)
        self.coming: list = []  # the models its owner has downloaded for later, as its front said them: the machines fetch these too
        self.deletes: list = []  # the models whose files its owner asked machines to delete, until when, as its front said them
        self.reports: dict[str, dict] = {}  # machine -> what its host last said of itself (models, disk, units), with when
        self.pool_summary: dict | None = None  # the pool as its front last said it, for the members whose role may see it
        self.driver: str | None = None  # the driver's machine name, as its front said it
        self._seen: dict[str, float] = {}  # name -> when that process last showed it was there
        self._heard: dict[str, float] = {}  # name -> when bytes last came from that device over a connection put through
        self._probe: dict[str, _Link] = {}  # name -> the one connection kept for asking that device whether it is there
        self.turned_away: dict[str, int] = {}  # connections that were not taken, by what went wrong
        self._timeout, self._max_message, self._greeting_within = timeout, max_message, greeting_within
        self._listener = socket.create_server((bind, port))
        self.address = self._listener.getsockname()[:2]
        self._came = threading.Condition()
        self._links: dict[str, list[_Link]] = {}
        # Every connection a machine has open here, waiting or put through, by who came in on it: for as long as it is.
        self._open: weakref.WeakKeyDictionary[_Link, str] = weakref.WeakKeyDictionary()
        self._closed = False
        self._unverified = _Unverified()
        threading.Thread(target=self._accept, name="meeting-point", daemon=True).start()

    def _accept(self) -> None:
        while not self._closed:
            try:
                raw, peer = self._listener.accept()
            except OSError:
                return
            if self._only_from is not None and not self._only_from(peer[0]):
                self._turn_away(f"from {peer[0]}, which is not on this network")
                raw.close()
                continue
            if not self._unverified.enter(peer[0]):
                self._turn_away(f"too many waiting from {peer[0]}")
                raw.close()
                continue
            leave = self._unverified.leaving(peer[0])

            def greet(raw=raw, leave=leave) -> None:
                try:
                    self._greet(raw, leave)
                finally:
                    leave()  # whatever ended it: its place goes (once; most often already at its first message)
            threading.Thread(target=greet, daemon=True).start()

    def _turn_away(self, why: str) -> None:
        why = why[:REASON_CHARACTERS]
        if why not in self.turned_away and len(self.turned_away) >= REASONS:
            why = OTHER_REASONS
        self.turned_away[why] = self.turned_away.get(why, 0) + 1

    def _greet(self, raw: socket.socket, greeted_now=lambda: None) -> None:
        """``greeted_now``: told once the connection is past its first message, or has failed before it."""
        raw.settimeout(self._timeout)
        holder: dict = {}
        sock, late, greeted = None, None, threading.Event()
        try:
            raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            context = server_context_for(self._keys, holder) if self._keys else self._context
            sock = context.wrap_socket(raw, server_side=True, do_handshake_on_connect=False)
            # Each read waits up to ``timeout``; this bounds them all together, so that bytes sent slowly enough
            # cannot hold a connection (and its thread) here without end.
            late = threading.Timer(self._greeting_within, lambda: greeted.is_set() or _wake(sock))
            late.daemon = True
            late.start()
            sock.do_handshake()
            link = _Link(sock, min(self._max_message, GREETING_PAYLOAD))
            identity = holder.get("identity", "")
            hello = link.receive()
            greeted.set()
            late.cancel()
            greeted_now()
            link.max_message = self._max_message
            if self._members and not identity.startswith("j:") and identity not in self._coordinators:
                with self._came:
                    self._open[link] = identity
            if self._members and identity.startswith(("j:", "m:")) and ("join" in hello or "leave" in hello or "models" in hello or "display_name" in hello):
                return self._joining(link, identity, hello)
            if self._members and identity.startswith("m:") and "asks" in hello:
                return self._asks(link, identity, hello)
            if self._members and identity.startswith("m:") and "entry" in hello:
                return self._ask_entry(link, identity, hello)
            if "ask" in hello:
                if identity in self._coordinators:
                    if self._agreed(link, hello, "the pool's coordinator"):
                        self._answer_ask(link, hello)
                    return
                raise wire.WireError("only the pool's coordinators ask")
            name = hello["to"] if "to" in hello else hello["hello"]
            if not isinstance(name, str) or not name:
                raise wire.WireError("no name")
        except (ssl.SSLError, OSError, TransportError, wire.WireError, KeyError, TypeError) as error:
            greeted.set()
            greeted_now()
            if late is not None:
                late.cancel()  # its thread is not kept waiting for nothing
            self._turn_away(type(error).__name__)
            (sock or raw).close()  # wrong secret, or not one of ours: nothing is answered
            return
        if identity in self._coordinators and "to" not in hello:
            link.close()  # a coordinator asks or is put through; it says no name of its own
            return
        if "to" in hello:
            if self._members and identity.startswith("j:"):
                link.close()  # an invite only asks for its credential
                return
            if not self._agreed(link, hello, f"whoever asked for {name}"):
                return
            return self._put_through(link, name, identity)
        instance = hello.get("id", "")
        why = None
        if self._members:
            own = self._members.machine_of(identity)
            if identity.startswith("j:"):
                why = "an invite only asks for its credential"
            elif own is not None:
                if not name.startswith(f"{own}."):
                    why = f"{name} is not a unit of {own}, whose credential this is"
                elif not self._members.may(identity, "sees_content"):  # whatever the machine says or is set to
                    why = f"{own} is {SUPPLIER_WHY}"
                hello = {**hello, "machine": own}  # the machine is the credential's, whatever was said
            elif name != identity:
                why = "with the pool's shared secret a device may only say the name it came in by"
        if why is not None:
            pass
        elif not NAME.match(name) or not isinstance(instance, str):
            why = "not a plain name"
        elif name in self._reserved:
            why = "that name is not given out"
        agreed = None
        if why is None:
            try:
                agreed = wire.agree(wire.speaks(hello), who=name, us="the pool's driver")
            except (wire.NoCommonVersion, wire.WireError) as error:
                why = str(error)
        with self._came:
            contended = why is None and self._ids.get(name, instance) != instance
            held_by = self._ids.get(name)
        if contended and self.here(name, wait=0.0):
            # Another process holds the name and answers. (Its connections looking open would not be enough: a
            # device that lost power or its network leaves them looking open for a long time. So it was asked.)
            # Unless the one that answered is this one: a unit opens several connections at once, and another of
            # them may have taken the name over from the one before while this asked.
            with self._came:
                if self._ids.get(name) != instance:
                    why = "another device holds that name"
        with self._came:
            # The same machine come back, by its own credential (its unit restarted: a host that changes what a unit
            # offers starts it again at once): the one before did not answer, so it is taken as gone at once, even
            # while its connections still look open here (a busy machine notices a closed one only a moment later).
            # Only another device's hold is kept for its last moments, against two of them taking turns with a name.
            same_machine = bool(self._members) and self._identities.get(name) == identity
            if why is None and self._ids.get(name, instance) != instance:
                if same_machine:
                    if self._ids.get(name) != held_by:
                        why = "another device holds that name"  # another of its own took the name meanwhile
                elif self._links.get(name) or self._clock() - self._seen.get(name, -STILL_HERE) < STILL_HERE:
                    why = "another device holds that name"  # it took the name meanwhile, or was heard from a moment ago
            if why is None:
                if self._ids.get(name) != instance:  # a new holder: nothing of the old one's is kept
                    for other in [*self._links.pop(name, []), *filter(None, [self._probe.pop(name, None)])]:
                        other.close()
                self._ids[name], self._seen[name] = instance, self._clock()
                if self._members:
                    self._identities[name] = identity
                machine = hello.get("machine")
                if isinstance(machine, str) and NAME.match(machine):
                    self._machines[name] = machine
                else:  # a new holder that does not say (or says something not a name) is on no known machine
                    self._machines.pop(name, None)
                kind = hello.get("kind", "model")
                self._kinds[name] = kind if kind in ("model", "program") else "model"
                ops = hello.get("ops")
                built = hello.get("build")
                self._said[name] = {"wire": list(wire.speaks(hello)),
                                    "ops": sorted(o for o in ops if isinstance(o, str)) if isinstance(ops, list) else None,
                                    "build": built if isinstance(built, str) and len(built) <= 64 else None,
                                    **({"whole_model_only": True} if hello.get("whole_model_only") is True else {})}
                direct = hello.get("direct")
                self._direct[name] = frozenset(d for d in direct if isinstance(d, str) and NAME.match(d)) if isinstance(direct, list) else frozenset()
                self._links.setdefault(name, []).append(link)
                self._came.notify_all()
        if why is not None:
            self._turn_away(why)
            try:
                link.send({"refused": why})
            except (OSError, ssl.SSLError, TransportError):
                pass
            link.close()

    def _agreed(self, link: _Link, hello: dict, who: str) -> bool:
        """Whether the asker speaks a version of the protocol this meeting point speaks; if not, it is told why, by name
        of the side to update, and the connection ends. Every way in says its versions first: a hello, a machine's
        question, a coordinator's, and a call put through to a device."""
        try:
            wire.agree(wire.speaks(hello), who=who, us="the pool's driver")
            return True
        except (wire.NoCommonVersion, wire.WireError) as error:
            self._turn_away(str(error))
            try:
                link.send({"error": "NoCommonVersion", "message": str(error)})
            except (OSError, ssl.SSLError, TransportError):
                pass
            link.close()
            return False

    def _joining(self, link: _Link, identity: str, hello: dict) -> None:
        """A machine asking for its credential with an invite, or leaving the pool with its credential."""
        try:
            # A host says the versions of the protocol it speaks with each question; with none in common it is told,
            # by name, which side to update. One that says nothing came before versions were said: the first.
            agreed = wire.agree(wire.speaks(hello), who=f"this machine ({identity})", us="the pool's driver")
            if identity.startswith("j:") and "join" in hello:
                link.send({"credential": self._members.join(identity).to_json()})
            elif identity.startswith("m:") and "models" in hello:  # what the pool serves, for a machine's host to keep
                machine = self._members.machine_of(identity)
                role = self._members.role_of(identity)
                if machine and isinstance(hello.get("report"), dict):  # and what that host says of its machine, for the pool's page
                    # The role as the driver gave it, and the version agreed on: which versions are out there, for whoever updates them.
                    shown = self._members.names().get(machine)
                    self.reports[machine] = {**hello["report"], "role": role, "wire": agreed, "reported_at": time.time(),
                                             **({"display_name": shown} if shown else {})}
                sees = self._members.may(identity, "sees_pool")
                carries = self._members.may(identity, "sees_content")  # one that runs none of it keeps no model
                # (how long an ask to delete stands yet, not until when: that machine's clock may be another)
                deletes = [{"id": ask["id"], "model": ask["model"], "left_s": round(ask["until"] - time.time(), 1)} for ask in self.deletes
                           if machine in ask["machines"]] if carries else []
                link.send({"models": self.serving if carries else [], "coming": self.coming if carries else [], "delete": deletes, "role": role, "driver": self.driver,
                           **({"entry": self._members.may_use_entry(identity)} if self._entry is not None else {}),
                           **({"pool": self._named(self.pool_summary)} if sees and self.pool_summary is not None else {})})
            elif identity.startswith("m:") and "display_name" in hello:  # a name to show a machine by
                machine = hello.get("machine")
                shown = self._members.name(identity, machine, hello["display_name"], driver=self.driver)
                if machine in self.reports:  # shown at once, not only at the machine's next report
                    report = {k: v for k, v in self.reports[machine].items() if k != "display_name"}
                    self.reports[machine] = {**report, **({"display_name": shown} if shown else {})}
                link.send({"machine": machine, "display_name": shown})
            elif identity.startswith("m:") and "leave" in hello:
                self._members.leave(identity)
                with self._came:
                    self._open.pop(link, None)  # the one it is told on that it has left
                self.drop_revoked()
                link.send({"left": True})
            else:
                link.send({"refused": "not asked of this identity"})
        except (ValueError, OSError, ssl.SSLError, TransportError, wire.NoCommonVersion, wire.WireError) as error:
            self._turn_away(str(error))
            try:
                link.send({"refused": str(error)})
            except (OSError, ssl.SSLError, TransportError):
                pass
        finally:
            link.close()

    def _asks(self, link: _Link, identity: str, hello: dict) -> None:
        """A member's question to the pool's models (or about one it asked), handed to the driver's host as that member's
        own: under its machine's name, and only for a role that may ask."""
        asked = hello["asks"]
        try:
            wire.agree(wire.speaks(hello), who=f"this machine ({identity})", us="the pool's driver")
            if not self._members.may(identity, "asks"):
                link.send({"status": 403, "answer": {"error": "this machine's role in the pool does not ask its models", "code": "not_allowed"}})
            elif self._relay_asks is None:
                link.send({"status": 409, "answer": {"error": "this pool's driver does not take asks from other machines", "code": "not_driver"}})
            elif not (isinstance(asked, dict) and asked.get("method") in ("GET", "POST", "DELETE")
                      and isinstance(asked.get("path"), str) and asked["path"].startswith("/api/asks")
                      and isinstance(asked.get("caller"), str) and re.fullmatch(r"[A-Za-z0-9_-]{1,40}", asked["caller"])):
                link.send({"status": 400, "answer": {"error": "not an ask", "code": "bad_request"}})
            else:
                machine = self._members.machine_of(identity)
                status, answer = self._relay_asks(f"{machine}.{asked['caller']}", asked["method"], asked["path"], asked.get("body"), identity)
                link.send({"status": status, "answer": answer})
        except (wire.NoCommonVersion, wire.WireError) as error:
            self._turn_away(str(error))
            try:
                link.send({"refused": str(error)})
            except (OSError, ssl.SSLError, TransportError):
                pass
        except (OSError, ssl.SSLError, TransportError, ValueError) as error:
            self._turn_away(str(error))
        finally:
            link.close()

    def _ask_entry(self, link: _Link, identity: str, hello: dict) -> None:
        """A request of a member's own programs to the pool's LLM entry, for a machine its owner lets ask it."""
        try:
            wire.agree(wire.speaks(hello), who=f"this machine ({identity})", us="the pool's driver")
            with self._came:
                self._asking[link] = identity  # before it is looked up: a right taken back from here on ends it
            try:
                may = self._members.may_use_entry(identity)
            except (OSError, ValueError, KeyError):
                may = False  # what cannot be looked up is not allowed
            if self._entry is None:
                link.send({"refused": "this pool's driver does not take API requests from other machines", "status": 409, "code": "not_driver"})
            elif not may:
                link.send({"refused": "the API is off for this machine: turn it on for it on the API access page of the machine that made the pool, or there with `fjotur pool api <this machine's name> on`", "status": 403, "code": "not_allowed"})
            else:
                self._entry(link, self._members.machine_of(identity), hello["entry"], identity)
        except (wire.NoCommonVersion, wire.WireError) as error:
            self._turn_away(str(error))
            try:
                link.send({"refused": str(error), "status": 400, "code": "bad_request"})
            except (OSError, ssl.SSLError, TransportError):
                pass
        except (OSError, ssl.SSLError, TransportError) as error:
            self._turn_away(type(error).__name__)  # the machine left, or was taken out
        finally:
            link.close()

    def _answer_ask(self, link: _Link, hello: dict) -> None:
        """What a coordinator asks: who is here (``who``), whether one came (``came``) or is still here (``here``)."""
        try:
            ask = hello["ask"]
            if ask == "who":
                with self._came:
                    names = {*self._links, *self._probe, *self._ids}
                    who = {name: {"machine": self._machines.get(name), "direct": sorted(self._direct.get(name, ())),
                                  "kind": self._kinds.get(name, "model"),
                                  **self._said.get(name, {"wire": [1, 1], "ops": None, "build": None}),
                                  "id": self._ids.get(name),
                                  "waiting": len(self._links.get(name, ())) + (name in self._probe)} for name in names}
                link.send({"who": who, "turned_away": dict(self.turned_away)})
            elif ask == "came":
                link.send({"came": self.came(str(hello["name"]), float(hello.get("wait", 0)))})
            elif ask == "here":
                link.send({"here": self.here(str(hello["name"]), float(hello.get("wait", 1.0)))})
            elif ask == "reports":  # what each machine's host last said of itself
                link.send({"reports": self._named({"machines": self.machine_reports()})["machines"]})
            elif ask == "pool":  # the front says how the pool stands, for the members that may see it
                self.say_pool(dict(hello["pool"]), hello.get("driver"), hello.get("report"))
                link.send({"pool": True})
            elif ask == "serving":  # the front says which models the pool serves
                self.serving, self.coming = [dict(model) for model in hello["models"]], [dict(model) for model in hello.get("coming", ())]
                self.to_delete(hello.get("delete", ()))
                link.send({"serving": True})
            else:
                link.send({"error": "WireError", "message": f"nothing to ask called {ask!r}"})
        except (OSError, ssl.SSLError, TransportError, wire.WireError, KeyError, ValueError, TypeError):
            pass
        finally:
            link.close()

    def machine_reports(self) -> dict:
        """What each machine's host last said, without those that left or were taken out. Looked at each time it is asked for,
        by the same list that keeps such a machine out, so a report still on its way as it left does not bring it back."""
        if self._members is not None:
            try:
                for machine in self._members.revoked_machines():
                    self.reports.pop(machine, None)
            except OSError:  # not to be read just now: shown as they were
                pass
        return dict(self.reports)

    def to_delete(self, asks) -> None:
        """The models whose files the driver asks machines to delete, each for ``left_s`` more: kept by this one's own clock."""
        now = time.time()
        self.deletes = [{**ask, "until": now + float(ask["left_s"])} for ask in asks]

    def _named(self, summary: dict) -> dict:
        """``summary`` with each machine shown by the name it has now. The front says the pool every few seconds and a
        member asks for it every few more, so a name given in between would otherwise reach the members' pages only
        some twenty seconds later; the names are kept here (``names.json``), so they are put in as it is sent."""
        machines = summary.get("machines")
        if self._members is None or not isinstance(machines, dict):
            return summary
        names = self._members.names()
        now = {}
        for machine, report in machines.items():
            if isinstance(report, dict):
                report = {k: v for k, v in report.items() if k != "display_name"}
                report = {**report, **({"display_name": names[machine]} if machine in names else {})}
            now[machine] = report
        return {**summary, "machines": now}

    def say_pool(self, summary: dict, driver: str | None, report: dict | None = None) -> None:
        """How the pool stands, as its front says it, for the members whose role may see it; and what the driver's host
        says of its own machine (``report``), which it has no credential to say here itself: kept as any machine's is."""
        self.pool_summary, self.driver = summary, driver
        if driver and isinstance(report, dict):
            shown = self._members.names().get(driver) if self._members is not None else None
            self.reports[driver] = {**report, "role": "owner", "reported_at": time.time(), **({"display_name": shown} if shown else {})}

    def drop_revoked(self) -> list[str]:
        """End what devices that may no longer come in still have open: machines taken out, and devices on the
        shared secret whose machine now has a credential. Every connection of theirs, waiting or put through to
        another with something on its way, from whichever side it was asked for. The names dropped."""
        if not self._members:
            return []
        with self._came:
            here = {*self._identities.values(), *self._open.values()}
        try:  # all of it looked up before anything is ended: a list that cannot be read just now takes no one out
            if not self._members.known():
                return []
            gone = {identity for identity in here if self._members.secret_for(identity) is None}
        except (OSError, ValueError, KeyError):
            return []
        with self._came:
            asking = list(self._asking.items())
        for link, identity in asking:
            try:
                if not self._members.may_use_entry(identity):
                    link.abort()  # whoever carries it wakes and closes it, and the entry stops the job
            except (OSError, ValueError, KeyError):
                pass  # not to be looked up just now: what runs goes on, what is new is refused
        dropped = []
        with self._came:
            for name, identity in list(self._identities.items()):
                if identity not in gone:
                    continue
                for link in [*self._links.pop(name, []), *filter(None, [self._probe.pop(name, None)])]:
                    link.close()
                self._identities.pop(name, None)
                self._ids.pop(name, None)
                self._seen.pop(name, None)
                dropped.append(name)
            self._came.notify_all()
            still_open = list(self._open.items())
        for link, identity in still_open:
            if identity in gone:
                link.abort()  # whoever carries it wakes, and ends the other side with it
        return dropped

    def _answers(self, link: _Link) -> bool:
        """Is there a device behind this waiting connection? It is asked what
        its table is and given ``HOLDER_ANSWERS`` seconds."""
        try:
            link.sock.settimeout(HOLDER_ANSWERS)
            link.send({"op": "table", "args": {}})
            return "ok" in link.receive()
        except (OSError, ssl.SSLError, TransportError, wire.WireError, TypeError):
            return False

    def here(self, name: str, wait: float = 1.0) -> bool:
        """Is the device of that name here now? Connections whose other end
        has closed are put away first; a device that is here keeps some
        waiting and opens another the moment one is taken, so if none is
        there it is given ``wait`` seconds to show one before it counts as
        gone. A device that went silent without closing (frozen, or cut off)
        still has connections that look open, so it is asked something
        small and given ``HOLDER_ANSWERS`` seconds, twice before it counts
        as gone, unless it sent something over a connection put through
        here in the last ``HEARD_WITHIN`` seconds: then it is busy. One connection per device is kept for asking: a connection
        that has carried a request is no longer one of those the device
        keeps waiting, and it opens another in its place, so asking on a
        waiting one every time would leave one more open at every look."""
        for _ in range(2):
            with self._came:
                held, alive = self._links.get(name, []), []
                for link in held:
                    if link.other_end_gone():
                        link.close()
                    else:
                        alive.append(link)
                held[:] = alive
                asked = self._probe.pop(name, None)
                if asked is not None and asked.other_end_gone():
                    asked.close()
                    asked = None
                if asked is None and held:
                    asked = held.pop()
            if asked is None:
                return self.came(name, wait)
            if self._answers(asked):
                with self._came:
                    self._probe[name], self._seen[name] = asked, self._clock()
                return True
            asked.close()
        if self._clock() - self._heard.get(name, float("-inf")) < HEARD_WITHIN:
            # It did not answer in time, yet it is sending work back over connections put through here: busy, not
            # gone (a machine whose every core writes many jobs at once, or this one slowed by other work). One that
            # froze or was cut off sends nothing, and is found out once that is longer ago than this.
            return True
        with self._came:  # nobody behind it: what else it left open here is put away too
            for other in self._links.pop(name, []):
                other.close()
            self._seen.pop(name, None)
        return False

    def direct_of(self, name: str) -> frozenset:
        """The devices the device of that name said it hands work to directly (not through here)."""
        with self._came:
            return self._direct.get(name, frozenset())

    def machine_of(self, name: str) -> str | None:
        """The machine the device of that name said it is on, or nothing if it did not say."""
        with self._came:
            return self._machines.get(name)

    def id_of(self, name: str) -> str | None:
        """The id of the process that holds this name, or nothing if none ever came under it."""
        with self._came:
            return self._ids.get(name)

    def _reaches(self, identity: str, name: str) -> bool:
        """Whether whoever came in by ``identity`` may be put through to the unit ``name``: a coordinator, to any. To a
        model's unit also a member whose role has it work on what is asked, as units hand it to one another this way,
        and, where the pool still takes them, a machine on the pool's shared secret. No one else, a kind of identity or
        of unit not known here included: what runs command jobs has them from the pool's job service."""
        if identity in self._coordinators or (self._members is None and not self._coordinators):
            return True
        if self.kind_of(name) != "model":
            return False
        if self._members is None:
            return True
        if identity.startswith("m:"):
            return self._members.may(identity, "sees_content")
        return ":" not in identity

    def _put_through(self, caller: _Link, name: str, identity: str) -> None:
        """One device asks for another that came here: join the caller's
        connection to one the other has waiting, and pass everything on both
        ways until either ends. The two then talk as if directly connected.
        Devices that came here cannot connect to each other; this is how one
        hands a hidden state or a job's state to another. Whether the caller
        may is looked at before, and again once the other is in hand: what a
        unit is, is known only when it has come, which may be after it was
        asked for."""
        other = None
        try:
            if not self._reaches(identity, name):
                raise TransportError(f"this machine's role in the pool does not reach {name}")
            # A device that is here keeps connections waiting, so this does not take long; one
            # that is not here should be found out well before the caller's own patience ends.
            other = self._take(name, min(self._timeout, 5.0))
            if not self._reaches(identity, name):
                raise TransportError(f"this machine's role in the pool does not reach {name}")
        except TransportError as error:
            if other is not None:
                other.close()  # the unit opens another in its place
            try:
                caller.send({"error": "TransportError", "message": str(error)})
            except (OSError, ssl.SSLError):
                pass
            caller.close()
            return
        try:
            caller.send({"ok": True})
        except (OSError, ssl.SSLError):
            caller.close()
            other.close()
            return
        with self._came:
            self.put_through += 1

        def carry(source: _Link, sink: _Link, heard: str | None = None) -> None:
            try:
                source.sock.settimeout(None)
                while True:
                    data = source.sock.recv(65536)
                    if not data:
                        break
                    if heard is not None:
                        self._heard[heard] = self._clock()  # one name, one value: no lock needed for a time stamp
                    sink.sock.sendall(data)
            except (OSError, ssl.SSLError):
                pass
            finally:
                # One side has ended: the other is of no use to anybody now. The thread that carries the other way
                # is reading it, and it is that thread that closes it, once it has been woken (``abort``): closed
                # from here, the connection stayed open under that thread for as long as it read (on Linux), so
                # whoever was at its other end was never told, and waited for an answer out its whole patience.
                source.close()
                sink.abort()

        threading.Thread(target=carry, args=(caller, other), daemon=True).start()
        threading.Thread(target=carry, args=(other, caller, name), daemon=True).start()

    def waiting(self) -> dict[str, int]:
        """How many connections each device has open and waiting here."""
        with self._came:
            # The connection kept for asking a device whether it is there shows that it is, like one that waits.
            return {name: len(self._links.get(name, ())) + (name in self._probe)
                    for name in {*self._links, *self._probe} if self._links.get(name) or name in self._probe}

    def kind_of(self, name: str) -> str:
        """What the device of that name said it is: "model" (a device agent) or "program" (a program unit)."""
        with self._came:
            return self._kinds.get(name, "model")

    def said_by(self, name: str) -> dict:
        """What the device of that name said it speaks when it came: ``wire`` [oldest, newest], ``ops`` (None: it did not
        say, as devices before the list did)."""
        with self._came:
            return dict(self._said.get(name, {"wire": [1, 1], "ops": None, "build": None}))

    def _take(self, name: str, wait: float) -> _Link:
        with self._came:
            if not self._came.wait_for(lambda: self._closed or self._links.get(name), wait):
                raise TransportError(f"{name} has no connection waiting here")
            if self._closed:
                raise TransportError("the meeting point is closed")
            link = self._links[name].pop()
            self._seen[name] = self._clock()
        if link.other_end_gone():  # the device went away while this one waited: take the next
            link.close()
            return self._take(name, wait)
        return link

    def came(self, name: str, wait: float) -> bool:
        """Wait up to ``wait`` seconds for the device of that name to have a
        connection open here, and say whether it has."""
        with self._came:
            return bool(self._came.wait_for(lambda: self._closed or self._links.get(name) or name in self._probe, wait)) and not self._closed

    def agent(self, name: str, *, wait: float = 5.0, **options) -> RemoteAgent:
        """A handle to the device of that name. A request waits up to ``wait``
        seconds for the device to have a connection open here; a device that
        is here keeps some open, so that is only ever long for one that has
        gone. To wait for a device to arrive, use ``came``."""
        handle = _Joined(name, self, wait, **options)
        _bind(handle, self.said_by(name))
        return handle

    def close(self) -> None:
        self._closed = True
        _stop_listening(self._listener)
        with self._came:
            links = [link for held in self._links.values() for link in held] + list(self._probe.values())
            self._links.clear()
            self._probe.clear()
            self._came.notify_all()
        for link in links:
            link.close()


class _TokenStream:
    """Tokens arriving from a device. Closing it early drops the connection,
    which the device takes as "stop"."""

    def __init__(self, remote: RemoteAgent, link: _Link) -> None:
        self._remote, self._link = remote, link
        self._first = True  # the first token comes after the prompt is read, which is waited for longer

    def __iter__(self) -> _TokenStream:
        return self

    def __next__(self) -> int:
        if self._link is None:
            raise StopIteration
        try:
            message = self._remote._reply(self._link)
        except BaseException:
            self.close()
            raise
        if self._first:
            self._first = False
            self._link.sock.settimeout(self._remote._timeout)  # from here on, one token at a time
        if "token" in message:
            return message["token"]
        self._remote._release(self._link)
        self._link = None
        raise StopIteration

    def close(self) -> None:
        if self._link is not None:
            self._remote._discard(self._link)
            self._link = None

    def __del__(self) -> None:
        self.close()


class RemoteAgent:
    """A device agent somewhere else. Same methods as ``DeviceAgent``."""

    # Whether a pass with ``allowed`` is checked here against what the choosing device said it answers. A device
    # handing a pass on to its peers does not check again: whoever sent the pass checked it, knowing what each device
    # said when it came, which a device does not know of its peers (and one that did not know ``allowed`` would refuse
    # the pass, not choose loosely).
    checks_choosing = True

    def __init__(
        self,
        name: str,
        host: str,
        port: int,
        secret: bytes,
        *,
        caller: str = "caller",
        timeout: float = DEFAULT_TIMEOUT,
        loading_timeout: float = LOADING_TIMEOUT,
        max_message: int = MAX_MESSAGE,
        version: int = wire.NEWEST,
    ) -> None:
        self.name = name
        self.version = version  # of the protocol, the newest this program and the device both speak (``_bind``)
        self.ops: frozenset | None = None  # the requests the device said it answers; None: it did not say
        self.build: str | None = None  # what the device process is, as it said (``build.fingerprint``)
        self.whole_model_only = False  # whether it said that it runs a model whole and never a part of it
        self._address = (host, port)
        self._context = _context(secret, server=False, identity=caller)
        self._timeout, self._loading_timeout, self._max_message = timeout, loading_timeout, max_message
        self._idle: list[_Link] = []
        self._lock = threading.Lock()
        self.sent = self.received = 0  # bytes over all connections, for seeing what crossed

    # -- connections

    def _take(self) -> _Link:
        while True:
            with self._lock:
                link = self._idle.pop() if self._idle else None
            if link is None:
                break
            if not link.other_end_gone():
                return self._using(link)
            link.close()  # the device was restarted since this one was last used: open a new one
        try:
            raw = socket.create_connection(self._address, timeout=self._timeout)
            raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # a small message goes out at once
            return self._using(_Link(self._context.wrap_socket(raw), self._max_message))
        except (OSError, ssl.SSLError) as error:
            raise TransportError(f"cannot reach {self.name}: {error}") from None

    def _using(self, link: _Link) -> _Link:
        with self._lock:
            self.__dict__.setdefault("_out", set()).add(link)
        return link

    def cut(self) -> None:
        """Give this device up: every connection to it is ended, those waiting
        and those with a request under way. Whoever waits for an answer on
        one gets an error at once instead of when its patience runs out,
        which is what a device that went silent would otherwise cost."""
        with self._lock:
            idle, self._idle, used = self._idle, [], list(self.__dict__.get("_out", ()))
        for link in idle:
            link.close()
        for link in used:
            link.abort()

    def _count(self, link: _Link) -> None:
        with self._lock:
            self.sent, self.received = self.sent + link.sent, self.received + link.received
            self.__dict__.get("_out", set()).discard(link)
        link.sent = link.received = 0

    def _release(self, link: _Link) -> None:
        self._count(link)
        with self._lock:
            self._idle.append(link)

    def _discard(self, link: _Link) -> None:
        self._count(link)
        link.close()

    def _say(self, link: _Link, message: dict) -> None:
        """Send a request. A connection the other end has dropped may fail here already, not only when the
        answer is read (on Windows it does): either way it is this module's own error."""
        try:
            link.send(message)
        except (OSError, ssl.SSLError) as error:
            raise TransportError(f"cannot send to {self.name}: {error}") from None

    def _reply(self, link: _Link) -> dict:
        try:
            message = link.receive()
        except (OSError, ssl.SSLError, wire.WireError) as error:
            raise TransportError(f"no usable answer from {self.name}: {error}") from None
        if "error" in message:
            raise _ERRORS.get(message["error"], TransportError)(message["message"])
        return message

    def can(self, op: str) -> bool:
        """Does the device answer this request? As it said in its hello; for one that did not say (before the list),
        by the version the request came in (``wire.SINCE``)."""
        ops = getattr(self, "ops", None)
        if ops is not None:
            return op in ops
        if op in (CHOOSES_WITHIN, DRAWS_NARROWED, TAKES_DRAFT):
            return False  # not a request that came in with a version: only a device that says so does it
        return wire.SINCE.get(op, 1) <= getattr(self, "version", wire.NEWEST)

    def _ask(self, op: str, timeout: float | None = None, **args):
        if getattr(self, "refused", None):
            raise AgentError(self.refused)
        if not self.can(op):
            # Not sent: the device would not know it, or would take its arguments for a malformed request.
            raise NotImplementedError(f"device {self.name} does not answer {op} (it speaks version {getattr(self, 'version', wire.NEWEST)})")
        link = self._take()
        try:
            link.sock.settimeout(timeout or self._timeout)
            self._say(link, {"op": op, "args": args, "v": getattr(self, "version", wire.NEWEST)})
            answer = self._reply(link)["ok"]
        except (AgentError, EngineError, NotImplementedError):
            self._release(link)  # the device answered; the connection is fine
            raise
        except BaseException:
            self._discard(link)  # never reuse a connection whose state is unknown, and never retry
            raise
        self._release(link)
        return answer

    def close(self) -> None:
        with self._lock:
            links, self._idle = self._idle, []
        for link in links:
            link.close()

    def reading(self, positions: int) -> float:
        """How long a pass over so many positions is waited for (``READING_S_PER_POSITION``)."""
        return self._timeout + max(0, positions) * READING_S_PER_POSITION

    # -- the device agent's methods

    def run(
        self,
        chunk_id: str,
        ref: ChunkRef,
        job: str,
        *,
        tokens: Sequence[int] | None = None,
        hidden: Array | None = None,
        rewind: int = 0,
        last: int = 1,
        sampling: Sampling = Sampling(),
        with_scores: bool = False,
        then: Sequence[tuple[object, ChunkRef]] = (),
        at: int | None = None,
        wait_for: float = 0.0,
        allowed=None,
        draft: int | None = None,
        sure_above: int = 0,
    ) -> Output:
        """``draft``, ``sure_above``: asked of the last device's guessing layer (``DeviceAgent.run``), sent only where
        every device on the way takes them: one that does not would refuse the pass, and the drafts are only ever a
        saving, so without them the pass goes as before and gives none. Decided where the line is begun, as with
        ``allowed``: a device handing on to the next does not know what that one said it does.

        ``allowed``: the tokens the last device may choose among (``contract.Allowed``), sent only where that device
        says it chooses within them: a device that does not would choose any token, and the constraint would be lost
        without a word. ``wait_for``: the pass may wait that long on each device for the passes ahead of it (``DeviceAgent.run``),
        sent as ``run_in_order``, which only a device that says it answers it is sent; the time it is waited for here
        grows by as much for every device it goes through."""
        positions = len(tokens) if tokens is not None else (hidden.shape[1] if hidden is not None and len(hidden.shape) > 1 else 1)
        if wait_for > 0 and not self.can("run_in_order"):
            raise NotImplementedError(f"device {self.name} does not answer run_in_order: it cannot wait for its place")
        if allowed is not None and self.checks_choosing:
            scoring = then[-1][0] if then else self  # the device that gives the scores, and so chooses
            if not getattr(scoring, "can", lambda op: True)(CHOOSES_WITHIN):
                raise NotImplementedError(f"device {getattr(scoring, 'name', scoring)} does not choose among allowed tokens")
        if sampling.narrowed and self.checks_choosing:
            scoring = then[-1][0] if then else self
            if not getattr(scoring, "can", lambda op: True)(DRAWS_NARROWED):
                raise NotImplementedError(f"device {getattr(scoring, 'name', scoring)} does not draw with top_k, top_p or penalties")
        if draft is not None and self.checks_choosing and not all(
                getattr(device, "can", lambda op: True)(TAKES_DRAFT) for device in (self, *(peer for peer, _ in then))):
            draft = None
            if hidden is not None and not sampling.counts:
                tokens = None  # they came along only for the drafts: a device that is not asked for any is not given them
        return self._ask(
            "run_in_order" if wait_for > 0 else "run",
            timeout=self.reading(positions) + wait_for * (1 + len(then)),
            chunk_id=chunk_id,
            ref=ref,
            job=job,
            tokens=None if tokens is None else list(tokens),
            hidden=hidden,
            rewind=rewind,
            last=last,
            sampling=sampling,
            with_scores=with_scores,
            then=[[peer.name, peer_ref] for peer, peer_ref in then],  # peers go by name, never by address
            at=at,
            **({"wait_for": wait_for} if wait_for > 0 else {}),
            **({"allowed": allowed} if allowed is not None else {}),
            **({"draft": draft, "sure_above": sure_above} if draft is not None else {}),
        )

    def generate(
        self, chunk_id: str, ref: ChunkRef, job: str, tokens: Sequence[int], max_tokens: int,
        sampling: Sampling = Sampling(), stop: Collection[int] = (), at: int | None = None,
    ) -> _TokenStream:
        if getattr(self, "refused", None):
            raise AgentError(self.refused)
        if sampling.narrowed and not self.can(DRAWS_NARROWED):
            raise NotImplementedError(f"device {self.name} does not draw with top_k, top_p or penalties")
        link = self._take()
        try:
            link.sock.settimeout(self.reading(len(tokens)))  # until the first token: the prompt is read first
            self._say(link, {"op": "generate", "v": getattr(self, "version", wire.NEWEST), "args": {
                "chunk_id": chunk_id, "ref": ref, "job": job, "tokens": list(tokens),
                "max_tokens": max_tokens, "sampling": sampling, "stop": sorted(stop), "at": at,
            }})
        except BaseException:
            self._discard(link)
            raise
        return _TokenStream(self, link)

    def assign(self, slots: Sequence[Slot]) -> None:
        self._ask("assign", timeout=self._loading_timeout, slots=list(slots))

    def loading(self) -> dict | None:
        """How far the chunk this device is loading has come ({"done", "total"} in bytes), or None. A device of a
        version before this one does not know the request: that is raised, and the caller says it cannot tell."""
        return self._ask("loading", timeout=5.0)

    def cancel(self, chunk_id: str) -> None:
        self._ask("cancel", chunk_id=chunk_id)

    def rewind(self, ref: ChunkRef, job: str, tokens: int) -> None:
        self._ask("rewind", ref=ref, job=job, tokens=tokens)

    def export_state(self, ref: ChunkRef, job: str) -> JobState:
        return self._ask("export_state", ref=ref, job=job)

    def import_state(self, ref: ChunkRef, job: str, state: JobState) -> None:
        self._ask("import_state", ref=ref, job=job, state=state)

    def fork(self, ref: ChunkRef, job: str, as_job: str, upto: int | None = None) -> None:
        """A job there that has read what ``job`` has (``DeviceAgent.fork``): nothing crosses but the request."""
        self._ask("fork", ref=ref, job=job, as_job=as_job, **({"upto": upto} if upto is not None else {}))

    def give_state(self, ref: ChunkRef, job: str, to: tuple[object, ChunkRef], as_job: str | None = None) -> int:
        peer, peer_ref = to
        # No byte comes back until the whole state has reached the other device, which for a
        # long prompt on a large model is hundreds of megabytes over whatever link they share.
        return self._ask(
            "give_state", timeout=self._loading_timeout, ref=ref, job=job, to=[peer.name, peer_ref], as_job=as_job
        )

    def drop(self, job: str, ref: ChunkRef | None = None, *, stop: bool = False) -> None:
        self._ask("drop", job=job, ref=ref, stop=stop)

    def stop(self, job: str, ref: ChunkRef | None = None) -> None:
        self._ask("stop", job=job, ref=ref)

    def tokens_read(self, ref: ChunkRef, job: str) -> int:
        return self._ask("tokens_read", ref=ref, job=job)

    def idle(self, job: str, ref: ChunkRef | None = None, timeout: float = 30.0) -> bool:
        return self._ask("idle", timeout=timeout + self._timeout, job=job, ref=ref, wait=timeout)

    def size_of(self, refs: Sequence[ChunkRef]) -> int:
        return self._ask("size_of", refs=list(refs))

    def job_holds_by_layer(self, ref: ChunkRef) -> dict[int, tuple[int, ...]] | None:
        """What one job comes to hold there of each layer (``DeviceAgent.job_holds_by_layer``); None from a device that
        does not say, or does not know the request."""
        if not self.can("job_holds_by_layer"):
            return None
        held = self._ask("job_holds_by_layer", ref=ref)
        return None if held is None else {int(length): tuple(each) for length, each in held.items()}

    def told_of(self, ref: ChunkRef) -> dict:
        return self._ask("told_of", timeout=self._loading_timeout, ref=ref)

    def train_step(self, chunk_id: str, ref: ChunkRef, job: str, examples) -> Update:
        return self._ask("train_step", timeout=self._loading_timeout, chunk_id=chunk_id, ref=ref, job=job,
                         examples=[list(example) for example in examples])

    def evaluate(self, chunk_id: str, ref: ChunkRef, job: str, examples) -> tuple[float, int]:
        loss, positions = self._ask("evaluate", timeout=self._loading_timeout, chunk_id=chunk_id, ref=ref, job=job,
                                    examples=[list(example) for example in examples])
        return float(loss), int(positions)

    def apply_update(self, ref: ChunkRef, updates: Sequence[Update], rate: float, expect: str | None = None) -> ChunkRef:
        return self._ask("apply_update", timeout=self._loading_timeout, ref=ref, updates=list(updates), rate=rate,
                         expect=expect)

    def numerics(self, ref: ChunkRef) -> tuple[str, str]:
        return tuple(self._ask("numerics", timeout=self._loading_timeout, ref=ref))

    @property
    def table(self) -> tuple[Slot, ...]:
        return tuple(self._ask("table"))

    def live(self) -> dict:
        return self._ask("live")

    def settled_since(self, seq: int = 0, limit: int = 5000) -> dict:
        return self._ask("settled_since", seq=seq, limit=limit)

    def time_layers(self, weights: str, total_layers: int, **options):
        """The device's layer timing, measured by the device itself: timed
        from here, every pass would carry a round trip."""
        from .measure import LayerTiming

        answer = self._ask("time_layers", timeout=self._loading_timeout, weights=weights, total_layers=total_layers,
                           options=options)
        known = {f.name for f in dataclasses.fields(LayerTiming)}
        said = {name: value for name, value in answer.items() if name in known}  # a later device may say more
        if "after_wait" in said:
            said["after_wait"] = tuple((float(gap), float(times)) for gap, times in said["after_wait"])
        return LayerTiming(**said)

    def time_concurrency(self, ref: ChunkRef, prompts, *, batch: bool, counts=(1, 2, 3, 4, 8), tokens: int = 64,
                         repeats: int = 3, budget_ms: float | None = None):
        """The device's concurrency curve, measured by the device itself
        (see ``measure.time_concurrency``, which this returns the like of)."""
        from .measure import ConcurrencyTiming
        from .place import Concurrency

        answer = self._ask(
            "time_concurrency", timeout=self._loading_timeout, ref=ref, prompts=[list(p) for p in prompts],
            batch=batch, counts=None if counts is None else list(counts), tokens=tokens, repeats=repeats,
            # A device of an older build does not read it, and measures as far as it gains: the same curve, longer.
            **({} if budget_ms is None else {"budget_ms": budget_ms}),
        )
        return ConcurrencyTiming(Concurrency(batch, answer["ms_per_token"], self.name, ref), answer["samples"])


class _Joined(RemoteAgent):
    """A device reached over connections it opened to a meeting point."""

    def __init__(
        self, name: str, point: MeetingPoint, wait: float, *, timeout: float = DEFAULT_TIMEOUT,
        loading_timeout: float = LOADING_TIMEOUT,
    ) -> None:
        self.name, self._point, self._wait = name, point, wait
        self._timeout, self._loading_timeout = timeout, loading_timeout
        self._idle: list[_Link] = []
        self._lock = threading.Lock()
        self.sent = self.received = 0

    def _take(self) -> _Link:
        while True:
            with self._lock:
                link = self._idle.pop() if self._idle else None
            if link is None:
                return self._using(self._point._take(self.name, self._wait))
            if not link.other_end_gone():
                return self._using(link)
            link.close()  # the device went away since this one was last used

    def _reply(self, link: _Link) -> dict:
        """As any device's reply; one that came at all, an error it sent included, says it is here (``MeetingPoint.here``)."""
        try:
            message = super()._reply(link)
        except TransportError:
            raise  # nothing usable came from it
        except BaseException:
            self._point._heard[self.name] = self._point._clock()
            raise
        self._point._heard[self.name] = self._point._clock()
        return message


class _EitherKeys:
    """The coordinators' secrets, then the members' (or the one shared secret)."""

    def __init__(self, coordinators: Mapping[str, bytes], members, shared: bytes | None):
        self.coordinators, self.members, self.shared = coordinators, members, shared

    def secret_for(self, identity: str) -> bytes | None:
        if identity in self.coordinators:
            return self.coordinators[identity]
        if self.members is not None:
            return self.members.secret_for(identity)
        return self.shared if not identity.startswith(("c:", "m:", "j:")) else None


class MeetingPointClient:
    """A meeting point that runs as its own program, as the front (or the job service) uses it: the same questions as
    a ``MeetingPoint`` in the same process, asked over a connection, and devices reached by being put through."""

    CACHE = 1.0  # seconds a look at who is here stands for

    def __init__(self, address: tuple[str, int] | Where, secret: bytes, identity: str, *, timeout: float = DEFAULT_TIMEOUT,
                 max_message: int = MAX_MESSAGE, clock: Callable[[], float] = time.monotonic) -> None:
        self._where, self._identity, self._timeout, self._max_message, self._clock = where_of(address), identity, timeout, max_message, clock
        self._context = _context(secret, server=False, identity=identity)
        self._who: tuple[float, dict] | None = None
        self.turned_away: dict[str, int] = {}

    @property
    def address(self) -> tuple[str, int]:
        return self._where.now()

    def _ask(self, message: dict, wait: float = 0.0) -> dict:
        address = self._where.now()
        try:
            try:
                raw = socket.create_connection(address, timeout=self._timeout + wait)
            except OSError:
                self._where.failed(address)
                raise
            link = _Link(self._context.wrap_socket(raw), self._max_message)
        except (OSError, ssl.SSLError) as error:
            raise TransportError(f"cannot reach the meeting point at {address[0]}:{address[1]}: {error}") from None
        try:
            link.send({**wire.hello_versions(), **message})  # the versions of the protocol this program speaks, every time
            answer = link.receive()
        finally:
            link.close()
        if "error" in answer:
            raise TransportError(answer["message"])
        return answer

    def say_pool(self, summary: dict, driver: str | None, report: dict | None = None) -> None:
        """Tell the meeting point how the pool stands (what ``pool.json`` holds), for the members whose role may see it,
        and what the driver's host says of its own machine (``MeetingPoint.say_pool``)."""
        self._ask({"ask": "pool", "pool": summary, "driver": driver, **({"report": report} if report is not None else {})})

    def machine_reports(self) -> dict:
        """What each machine's host last said of itself (its models, disk, units), with when (``reported_at``)."""
        return self._ask({"ask": "reports"})["reports"]

    def say_serving(self, models: list, coming: list = (), delete: list = ()) -> None:
        """Tell the meeting point which models the pool serves, which its owner has downloaded for later and whose files
        are to be deleted, for the machines' hosts to ask."""
        self._ask({"ask": "serving", "models": list(models), "coming": list(coming), "delete": list(delete)})

    def _look(self) -> dict:
        now = self._clock()
        if self._who is None or now - self._who[0] > self.CACHE:
            answer = self._ask({"ask": "who"})
            self._who, self.turned_away = (now, answer["who"]), answer["turned_away"]
        return self._who[1]

    def came(self, name: str, wait: float) -> bool:
        self._who = None
        return bool(self._ask({"ask": "came", "name": name, "wait": wait}, wait)["came"])

    def here(self, name: str, wait: float = 1.0) -> bool:
        self._who = None
        return bool(self._ask({"ask": "here", "name": name, "wait": wait}, wait + 2 * HOLDER_ANSWERS)["here"])

    def waiting(self) -> dict[str, int]:
        return {name: d["waiting"] for name, d in self._look().items() if d["waiting"]}

    def machine_of(self, name: str) -> str | None:
        return self._look().get(name, {}).get("machine")

    def direct_of(self, name: str) -> frozenset:
        return frozenset(self._look().get(name, {}).get("direct", ()))

    def id_of(self, name: str) -> str | None:
        return self._look().get(name, {}).get("id")

    def agent(self, name: str, *, wait: float = 5.0, **options) -> RemoteAgent:
        handle = _Through(name, self._where, self._context, options.get("timeout", self._timeout), self._max_message)
        try:
            _bind(handle, self.said_by(name))
        except TransportError:  # not told (an identity that may not ask who is here): only what every version knows
            handle.version, handle.ops = wire.OLDEST, None
        return handle

    def kind_of(self, name: str) -> str:
        return self._look().get(name, {}).get("kind", "model")

    def said_by(self, name: str) -> dict:
        """What the device of that name said it speaks when it came, as the meeting point kept it."""
        found = self._look().get(name, {})
        return {"wire": found.get("wire", [1, 1]), "ops": found.get("ops"), "build": found.get("build"),
                **({"whole_model_only": True} if found.get("whole_model_only") is True else {})}

    def connect(self, name: str) -> _Link:
        """A connection to the device of that name, put through by the meeting point, for a protocol of its own
        (a program unit's)."""
        return _Through(name, self._where, self._context, self._timeout, self._max_message)._take()

    def drop_revoked(self) -> list[str]:
        return []  # the meeting point's own program does that

    def close(self) -> None:
        pass


def _bind(handle: RemoteAgent, said: dict) -> None:
    """Agree on a version with a device, as this program and it speak (not as the meeting point and it do: a front and
    a device are another pair), and keep what it said it answers. With nothing in common it is not used at all."""
    oldest, newest = said.get("wire") or [1, 1]
    ops = said.get("ops")
    handle.ops = frozenset(ops) if isinstance(ops, list) else None
    handle.build = said.get("build")  # what the device process is, for keeping what was measured of it (``Pool.add``)
    handle.whole_model_only = said.get("whole_model_only") is True
    try:
        handle.version = wire.agree((int(oldest), int(newest)), who=handle.name, us="the pool's driver")
    except wire.NoCommonVersion as error:  # every request is refused here, saying why: the device is not taken
        handle.version, handle.refused = None, str(error)


class _Through(RemoteAgent):
    """Another device that came to the same meeting point, reached through it."""

    def __init__(self, name: str, point: tuple[str, int] | Where, context: ssl.SSLContext, timeout: float, max_message: int) -> None:
        self.name, self._point, self._context = name, where_of(point), context
        self._timeout, self._loading_timeout, self._max_message = timeout, LOADING_TIMEOUT, max_message
        self._idle: list[_Link] = []
        self._lock = threading.Lock()
        self.sent = self.received = 0

    def _take(self) -> _Link:
        while True:
            with self._lock:
                link = self._idle.pop() if self._idle else None
            if link is None:
                break
            if not link.other_end_gone():
                return self._using(link)
            link.close()
        point = self._point.now()
        try:
            try:
                raw = socket.create_connection(point, timeout=self._timeout)
            except OSError:
                self._point.failed(point)
                raise
            raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            link = _Link(self._context.wrap_socket(raw), self._max_message)
            link.send({"to": self.name, **wire.hello_versions()})
            answer = link.receive()
        except (OSError, ssl.SSLError, wire.WireError) as error:
            raise TransportError(f"cannot reach {self.name} through the meeting point: {error}") from None
        if "error" in answer:
            link.close()
            raise TransportError(answer["message"])
        return self._using(link)
