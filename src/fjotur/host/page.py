"""The local page: the owner's browser on this machine talks to the host here, and to nothing else.

A small HTTP server on 127.0.0.1 serves the page's files (``fjotur/web``, written apart from the host), a
JSON interface (``/api/...``) and, on the driver, a relay to the front's OpenAI-compatible entry (``/v1/...``) that
adds the entry's key, so the page never holds it.

Any web site the owner has open can send requests to 127.0.0.1, so:

- the ``Host`` a request names must be this server's (``127.0.0.1:<port>`` or ``localhost:<port>``): a site that
  points its own name at 127.0.0.1 (DNS rebinding) is refused;
- every request but for the page's own files, which hold nothing of this machine's, carries the page's token
  (``X-Fjotur-Token``), and an ``Origin``, when the browser says one, that is this server's. The token is in no answer:
  every account of this machine can ask here, and only the owner is to have it (``way_in``);
- no response allows other origins (no CORS headers), so another site cannot read what comes back.

What the interface does is the host's: it is handed in (``Actions``), and this module knows nothing of settings,
files or processes. An action that cannot be done raises ``PageError`` with a fixed code the page translates.
"""

from __future__ import annotations

import hmac
import http.client
import json
from urllib.parse import parse_qs
import mimetypes
import pathlib
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler
from typing import Callable, Protocol

from ..own_port import OwnPortServer
from ..tray.words import words_for
from ..vouched import KEY_HOLDER, PAGE, NotVouched, caller_in
from .asks import DRAWN

PAGE_PORT = 47315
TOKEN_HEADER = "X-Fjotur-Token"
CALLER_HEADER = "X-Fjotur-Caller"  # who an ask is for, as the local program that holds the token says (the page: the owner)
CLIENT_HEADER = "X-Fjotur-Client"
MOST_BODY = 1 << 20
LET_GO_S = 2.0  # how long the rest of a request that was not taken is dropped, before its connection is closed
# The batches' token: for a program on this machine that hands in batches for several people (a team's own service),
# not the owner's whole page. It opens only these paths, and every request it makes names who it is for, kept apart from
# the owner and the pool's machines as ``local:<name>``: a ':' is in no machine's name, so no caller it names can be
# the owner's or a member's.
BATCH_PATHS = ("/api/batches", "/api/plans")
BATCH_READS = ("/api/models", "/api/pool", "/api/status")  # read, not changed: what is served, and whether it runs
PROGRAM_CALLER = re.compile(r"[A-Za-z0-9_-]{1,40}")
PROGRAM_PREFIX = "local:"
# The version of what a program may count on in the batches' interface (docs/web-api.md, "The batch contract"): said on
# every answer under CONTRACT_PATHS, as "major.minor". The major part goes up only when something promised there changes
# or goes away, and a program stops on one it does not know; the minor part goes up when something is added (a path, a
# field, a state, a code), and a program built for an older one goes on.
BATCH_API = "2.0"
CONTRACT_PATHS = (*BATCH_PATHS, "/api/models")
BATCH_API_HEADER = "X-Fjotur-Batch-API"
MOST_UPLOAD = 256 << 20  # a batch's files, in base64, in one request


class PageError(Exception):
    def __init__(self, code: str, message: str, status: int = 400, **more) -> None:
        super().__init__(message)
        self.code, self.status, self.more = code, status, more  # ``more``: fields the page may use (the driver's name)


class Actions(Protocol):
    """What the page may read and do on this machine (the host implements it)."""

    def status(self) -> dict: ...
    def pool(self) -> dict: ...  # raises PageError("not_driver", ..., 404) off the driver
    def setup(self) -> dict: ...  # where making a pool here stands (``no_pool.NoPool`` before there is one)
    def create_pool(self, body: dict) -> dict: ...  # 202 {"stage": "creating"}, or a PageError
    def catalog(self) -> dict: ...
    def models(self) -> dict: ...  # {"models": [{"id", "state"}]}; raises PageError("not_driver", ..., 409) off the driver
    def endpoint(self) -> dict: ...  # {"url", "key"}; off the driver this machine's own, or PageError("api_not_here")
    def pause(self) -> None: ...
    def resume(self) -> None: ...
    def set_yield(self, given: dict) -> dict: ...
    def set_lend(self, given: dict) -> dict: ...
    def set_idle(self, given: dict) -> dict: ...  # {"minutes": n}: how long a model stays loaded after its last request
    def set_context(self, given: dict) -> dict: ...  # {"model": name, "tokens": n}: positions one request to it may fill
    def set_seats(self, given: dict) -> dict: ...  # {"model": name, "seats": n or null}: how many requests at once it takes
    def serve(self, given: dict) -> dict: ...  # {"model": name}: served in place of the model or models served now
    def invite(self, name: str) -> dict: ...
    def add_model(self, name: str) -> dict: ...
    def remove_model(self, name: str) -> dict: ...
    def delete_files(self, name: str) -> dict: ...  # 202 {"asked", "not_asked"}: the machines that delete the model's files, and that do not
    def files_gone_seen(self) -> dict: ...  # this machine's owner saw what was deleted here from another machine
    def new_key(self) -> dict: ...
    def let_ask(self, machine: str, given: dict) -> dict: ...  # {"on": bool}: whether that machine's programs may ask the API
    def remove_machine(self, machine: str) -> dict: ...  # out of the pool; on the driver only
    def leave(self, purge: bool) -> dict: ...
    def update(self, body: dict) -> dict: ...  # {} alone: this machine to the newest signed version (``update_here``)
    def entry(self) -> tuple[int, str] | None: ...  # where the front's entry is and its key (the driver only), else None
    def start_ask(self, caller: str, ask: dict, client: str | None, member: str | None = None) -> dict: ...  # member: whose it is, where the meeting point handed it on
    def ask_status(self, caller: str, job_id: str, wait: float, from_char: int | None = None,
                   from_thought: int | None = None) -> dict: ...
    def ask_result(self, caller: str, job_id: str) -> dict: ...
    def cancel_ask(self, caller: str, job_id: str) -> dict: ...
    def list_asks(self, caller: str, state: str | None) -> list: ...
    def device_report(self, caller: str) -> dict: ...
    def hand_in_batch(self, caller: str, body: dict) -> dict: ...  # the batch's progress; on the driver only
    def batch_list(self, caller: str) -> list: ...
    def batch_progress(self, caller: str, batch: str) -> dict: ...
    def batch_results(self, caller: str, batch: str) -> list: ...
    def batch_export(self, caller: str, batch: str) -> tuple[str, str, bytes]: ...  # (file name, type, bytes)
    def batch_retry(self, caller: str, batch: str, body: dict) -> dict: ...
    def batch_cancel(self, caller: str, batch: str) -> dict: ...
    def batch_delete(self, caller: str, batch: str) -> dict: ...
    def plan_get(self, caller: str, plan: str) -> dict: ...
    def plan_start(self, caller: str, plan: str, body: dict) -> dict: ...
    def usage(self) -> dict: ...  # the usage statistics: the owner's choice, and what would be sent (docs/web-api.md)
    def record(self) -> dict: ...  # the pool's record: level, kinds, badges, timeline (docs/web-api.md)
    def card(self) -> dict: ...  # {"card": ...}: the pool's name, its machines, and what each did month by month
    def name_pool(self, given: dict) -> dict: ...
    def record_backup(self) -> dict: ...  # the record as a file, to put back on a new first machine (docs/web-api.md)
    def look_at_backup(self, raw: bytes) -> dict: ...  # PageError("bad_backup") when it is none; nothing is changed
    def put_backup_back(self, raw: bytes) -> dict: ...
    def set_usage(self, given: dict) -> dict: ...  # PageError("stale_version", ..., 409) when the page showed another version  # the device catalog's standard test, run now, and its report


FALLBACK = (b'<!doctype html><html><head><meta charset="utf-8">'
            b"<title>Fjotur</title></head><body><p>This version has no page; its interface answers at /api/status.</p>"
            b"</body></html>")


class OpenWhenFree:
    """The page's server, opened once its port is free. A host started again a moment after the one before it ended can
    find the port still held (Windows says WinError 10013 until the old socket is gone), and another program may hold it
    for a while: tried at once, then again each ``every`` seconds that ``look`` is called, said once and once opened."""

    def __init__(self, open_: Callable[[], "PageServer"], clock: Callable[[], float], *, every: float = 10.0,
                 say: Callable[[str], None] = print, port: int = PAGE_PORT):
        self._open, self._clock, self._every, self._say, self._port = open_, clock, every, say, port
        self._next, self._told = 0.0, False
        self.server: PageServer | None = None

    def look(self) -> "PageServer | None":
        if self.server is None and self._clock() >= self._next:
            try:
                self.server = self._open()
            except OSError as e:
                self._next = self._clock() + self._every
                if not self._told:
                    self._say(f"PAGE not opened on port {self._port}: {e}; trying again every {self._every:g} s")
                    self._told = True
            else:
                self._say(f"PAGE {self.server.url}")
        return self.server


class PageServer:
    def __init__(self, actions: Actions, files: pathlib.Path, token: str, *, port: int = PAGE_PORT, say: Callable[[str], None] = print,
                 batches_token: str | None = None, icon: bool = True, vouches: bytes | None = None):
        """``icon``: whether this machine shows Fjotur's icon, which opens the page. ``batches_token``: the token that opens only the batches (``BATCH_PATHS``), for a program on this machine;
        None: there is none."""
        self.actions, self.files, self.token, self.say = actions, files.resolve(), token, say
        self.batches_token, self.icon = batches_token, icon
        self.vouches = vouches  # the secret by which the meeting point, which this host started, names a member (``vouched``)
        handler = _handler(self)
        self._server = OwnPortServer(("127.0.0.1", port), handler)
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self.hosts = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        self.origins = {f"http://{host}" for host in self.hosts}
        self._thread = threading.Thread(target=self._server.serve_forever, name="page", daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def _collects_usage(page: PageServer) -> bool:
    """Whether usage reports go anywhere: without a service that takes them, the usage routes are not there (404), and
    the page does not ask whether to share."""
    return getattr(page.actions, "usage_to", None) is not None


def _handler(page: PageServer):
    routes_get = {"/api/status": "status", "/api/pool": "pool", "/api/catalog": "catalog", "/api/models": "models", "/api/usage": "usage", "/api/record": "record", "/api/setup": "setup",
                  "/api/jobs": "jobs"}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "fjotur-page"

        def log_message(self, *args) -> None:  # the host's log is for what happens, not for every request
            pass

        def _contract_version(self) -> None:
            """Every answer under the contract's paths says its version, whatever it carries (JSON, an export's file)."""
            if any(self.path.split("?", 1)[0] == p or self.path.startswith(p + "/") for p in CONTRACT_PATHS):
                self.send_header(BATCH_API_HEADER, BATCH_API)

        def _json(self, status: int, body, headers: dict[str, str] | None = None) -> None:
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self._contract_version()
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def _error(self, error: PageError) -> None:
            """A request refused: said, and the connection ends with it."""
            after = error.more.get("retry_after")  # a busy pool: when to send it again, as the entry's Retry-After says
            self._json(error.status, {"error": str(error), "code": error.code, **error.more},
                       {"Connection": "close", **({"Retry-After": str(after)} if after is not None else {})})

        def _failed(self, error: Exception) -> None:
            self._json(500, {"error": f"{type(error).__name__}: {error}", "code": "failed"}, {"Connection": "close"})

        def _take(self, most: int) -> bytes:
            """The request's body, whole."""
            said = self.headers.get("Content-Length") or "0"
            if not (said.isascii() and said.isdigit()) or self.headers.get("Transfer-Encoding"):
                raise PageError("bad_request", "a request says how long its body is, in Content-Length")
            if int(said) > most:
                raise PageError("bad_request", "the request is too large", 413)
            body = self.rfile.read(int(said))
            self._took = True
            return body

        def _answer(self, how: Callable[[], None]) -> None:
            """One request, answered. A connection carries another only after one whose body was taken whole."""
            self._took = self.headers.get("Content-Length") in (None, "0") and not self.headers.get("Transfer-Encoding")
            try:
                how()
            finally:
                if not self._took:
                    self.close_connection = True
                    self._let_go()

        def _let_go(self) -> None:
            """The answer is out: what is still on its way is dropped for a moment, so that whoever sends it reads the answer
            and not a connection that broke."""
            until = time.monotonic() + LET_GO_S
            try:
                self.wfile.flush()
                self.connection.shutdown(socket.SHUT_WR)
                while (left := until - time.monotonic()) > 0:
                    self.connection.settimeout(left)
                    if not self.connection.recv(1 << 16):
                        return
            except OSError:  # it ended, or went on for too long
                pass

        def _checked(self, owners: bool, path: str = "") -> None:
            """``owners``: what is asked is the owner's, to change or to read."""
            self._program = False
            if self.headers.get("Host", "") not in page.hosts:
                raise PageError("bad_host", "this page answers only as 127.0.0.1 or localhost on its own port", 403)
            if owners:
                origin = self.headers.get("Origin")
                if origin is not None and origin not in page.origins:
                    raise PageError("bad_origin", "a request from another site is not taken", 403)
                given = (self.headers.get(TOKEN_HEADER) or "").encode()
                if hmac.compare_digest(given, page.token.encode()):
                    return
                if page.batches_token and hmac.compare_digest(given, page.batches_token.encode()):
                    opened = BATCH_PATHS + (BATCH_READS if self.command == "GET" else ())
                    if not any(path == p or path.startswith(p + "/") for p in opened):
                        raise PageError("bad_token", "the batches' token opens only the batches", 403)
                    self._program = True
                    return
                raise PageError("bad_token", self._reopen() or "this request does not carry the page's token", 403)

        def _reopen(self) -> str | None:
            """What the owner is to do, for a browser that was not let in: in its languages, as it shows an error's words
            (a page left open from before 1.11.2 does as well). None to a program, which names none."""
            named = self.headers.get("Accept-Language")
            if not named:
                return None
            return words_for([one.split(";")[0].strip() for one in named.split(",")])("reopen" if page.icon else "reopen.no_icon")

        def _body(self, most: int = MOST_BODY) -> dict:
            raw = self._take(most)
            try:
                body = json.loads(raw) if raw else {}
            except ValueError:
                raise PageError("bad_request", "the request's body is not JSON") from None
            if not isinstance(body, dict):
                raise PageError("bad_request", "the request's body is a JSON object")
            return body

        def _member(self) -> str | None:
            """The member whose ask the meeting point handed on, by its credential; None for whoever asks on this machine."""
            try:
                caller = caller_in(self.headers, page.vouches, PAGE)
            except NotVouched as error:
                raise PageError("bad_member", str(error), 403) from None
            return None if caller == KEY_HOLDER else caller

        def _caller(self) -> str:
            named = self.headers.get(CALLER_HEADER)
            if member := self._member():  # by its credential and not its machine's name, which another may be given later
                return f"{member.partition(':')[2]}.{(named or 'owner').rpartition('.')[2]}"
            if not getattr(self, "_program", False):
                return named or "owner"
            if named is None or not PROGRAM_CALLER.fullmatch(named):
                raise PageError("bad_caller", "with the batches' token, every request names who it is for: 1 to 40 letters, digits, - or _")
            return PROGRAM_PREFIX + named

        def _batch_api(self) -> bool:
            """The OpenAI batch API, as the front's entry hands it here: the entry's key, not the page's token, is what
            lets it in. Whether this request was one."""
            path, _, query = self.path.partition("?")
            if not path.startswith(("/v1/files", "/v1/batches")):
                return False
            try:
                if self.headers.get("Host", "") not in page.hosts:
                    raise PageError("bad_host", "this page answers only as 127.0.0.1 or localhost on its own port", 403)
                found, api = page.actions.entry(), getattr(page.actions, "openai_batches", None)
                given = (self.headers.get("Authorization") or "").encode()
                if found is None or api is None or not hmac.compare_digest(given, b"Bearer " + found[1].encode()):
                    raise PageError("not_found", "the batch API is the entry's, on the pool's driver", 404)
                body = self._take(MOST_UPLOAD)
                status, kind, data = api.handle("api", self.command, path, query, self.headers.get("Content-Type", ""), body)
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except PageError as error:
                self._error(error)
            return True

        def do_GET(self) -> None:
            self._answer(self._read)

        def _read(self) -> None:
            if self._batch_api():
                return
            path, _, query = self.path.partition("?")
            try:
                # An export is a download by an ordinary link, which carries no headers: its token is in the link instead.
                linked = re.fullmatch(r"/api/batches/[A-Za-z0-9_-]+/export", path) and hmac.compare_digest(
                    (parse_qs(query).get("token") or [""])[0].encode(), page.token.encode())
                self._checked(not linked and path.startswith("/api/"), path)
                if path == "/api/record/card":
                    return self._json(200, page.actions.card())
                if path == "/api/record/backup":
                    return self._json(200, page.actions.record_backup())
                if path == "/api/asks":
                    state = (parse_qs(query).get("state") or [None])[0]
                    return self._json(200, {"jobs": page.actions.list_asks(self._caller(), state)})
                found = re.fullmatch(r"/api/asks/([^/]+)(/result)?", path)
                if found:
                    if found.group(2):
                        return self._json(200, page.actions.ask_result(self._caller(), found.group(1)))
                    asked = parse_qs(query)
                    wait = float((asked.get("wait") or ["0"])[0])
                    from_char = int(asked["from_char"][0]) if asked.get("from_char") else None
                    from_thought = int(asked["from_thought"][0]) if asked.get("from_thought") else None
                    return self._json(200, page.actions.ask_status(self._caller(), found.group(1), wait, from_char, from_thought))
                if path == "/api/batches":
                    return self._json(200, {"batches": page.actions.batch_list(self._caller())})
                found_plan = re.fullmatch(r"/api/plans/([A-Za-z0-9_]+)", path)
                if found_plan:
                    return self._json(200, page.actions.plan_get(self._caller(), found_plan.group(1)))
                batch = re.fullmatch(r"/api/batches/([A-Za-z0-9_-]+)(/results|/export)?", path)
                if batch:
                    if batch.group(2) == "/results":
                        return self._json(200, {"pieces": page.actions.batch_results(self._caller(), batch.group(1))})
                    if batch.group(2) == "/export":
                        name, kind, data = page.actions.batch_export(self._caller(), batch.group(1))
                        self.send_response(200)
                        self.send_header("Content-Type", kind)
                        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
                        self.send_header("Content-Length", str(len(data)))
                        self.send_header("Cache-Control", "no-store")
                        self._contract_version()
                        self.end_headers()
                        self.wfile.write(data)
                        return
                    return self._json(200, page.actions.batch_progress(self._caller(), batch.group(1)))
                if path in routes_get and (path != "/api/usage" or _collects_usage(page)):
                    return self._json(200, getattr(page.actions, routes_get[path])())
                if path == "/api/endpoint":
                    return self._json(200, page.actions.endpoint())
                if path.startswith("/api/") or path.startswith("/v1/"):
                    raise PageError("not_found", f"nothing at {path}", 404)
                self._file(path)
            except PageError as error:
                self._error(error)
            except Exception as error:  # noqa: BLE001 - said, and the server goes on
                self._failed(error)

        def _write(self, method: str) -> None:
            if self._batch_api():
                return
            path = self.path.split("?", 1)[0]
            try:
                self._checked(True, path)
                if path.startswith("/v1/") and method == "POST":
                    return self._relay(path)
                if (method, path) in (("POST", "/api/record/backup/look"), ("PUT", "/api/record/backup")):  # as it came: it is checked whole
                    raw = self._take(MOST_BODY)
                    return self._json(200, page.actions.look_at_backup(raw) if method == "POST" else page.actions.put_backup_back(raw))
                body = self._body(MOST_UPLOAD if method == "POST" and path == "/api/batches" else MOST_BODY)
                actions = page.actions
                if method == "POST" and path == "/api/batches":
                    return self._json(200, actions.hand_in_batch(self._caller(), body))
                batch = re.fullmatch(r"/api/batches/([A-Za-z0-9_-]+)(/retry|/cancel)?", path)
                if batch and method == "POST" and batch.group(2) == "/retry":
                    return self._json(200, actions.batch_retry(self._caller(), batch.group(1), body))
                if batch and method == "POST" and batch.group(2) == "/cancel":
                    return self._json(200, actions.batch_cancel(self._caller(), batch.group(1)))
                if batch and method == "DELETE" and not batch.group(2):
                    if self._program:  # deleting is the owner's: a program may stop a batch, not wipe its record
                        raise PageError("bad_token", "the batches' token does not delete a batch", 403)
                    return self._json(200, actions.batch_delete(self._caller(), batch.group(1)))
                started = re.fullmatch(r"/api/plans/([A-Za-z0-9_]+)/start", path)
                if started and method == "POST":
                    return self._json(200, actions.plan_start(self._caller(), started.group(1), body))
                found = re.fullmatch(r"/api/models/(.+?)(/download)?", path)
                if method == "POST" and path == "/api/asks":
                    member = self._member()
                    return self._json(200, actions.start_ask(self._caller(), body, self.headers.get(CLIENT_HEADER), **({"member": member} if member else {})))
                asked = re.fullmatch(r"/api/asks/([^/]+)", path)
                if asked and method == "DELETE":
                    return self._json(200, actions.cancel_ask(self._caller(), asked.group(1)))
                if method == "POST" and path == "/api/pool/create":
                    return self._json(202, actions.create_pool(body))
                if method == "POST" and path == "/api/pause":
                    actions.pause()
                    return self._json(200, {"paused": True})
                if method == "POST" and path == "/api/resume":
                    actions.resume()
                    return self._json(200, {"paused": False})
                if method == "PUT" and path == "/api/yield":
                    return self._json(200, actions.set_yield(body))
                if method == "PUT" and path == "/api/usage" and _collects_usage(page):
                    return self._json(200, actions.set_usage(body))
                if method == "PUT" and path == "/api/idle":
                    return self._json(200, actions.set_idle(body))
                if method == "PUT" and path == "/api/serve":
                    answer = actions.serve(body)
                    return self._json(202 if answer["restarting"] else 200, answer)
                if method == "PUT" and path == "/api/seats":
                    return self._json(200, actions.set_seats(body))
                if method == "PUT" and path == "/api/context":
                    return self._json(200, actions.set_context(body))
                if method == "PUT" and path == "/api/lend":
                    return self._json(200, actions.set_lend(body))
                if method == "POST" and path == "/api/invite":
                    name = body.get("name")
                    if not isinstance(name, str) or not name:
                        raise PageError("bad_request", "an invite names the machine it is for")
                    return self._json(200, actions.invite(name, str(body.get("role", "owner"))))
                if found and method == "POST" and found.group(2):
                    return self._json(200, actions.add_model(_unquote(found.group(1))))
                files = re.fullmatch(r"/api/models/(.+?)/files", path)
                if files and method == "DELETE":
                    return self._json(202, actions.delete_files(_unquote(files.group(1))))
                if method == "POST" and path == "/api/files-gone/seen":
                    return self._json(200, actions.files_gone_seen())
                if found and method == "DELETE" and not found.group(2):
                    return self._json(200, actions.remove_model(_unquote(found.group(1))))
                if method == "POST" and path == "/api/endpoint/key":
                    return self._json(200, actions.new_key())
                if method == "POST" and path == "/api/catalog/report":
                    return self._json(200, actions.device_report(self._caller()))
                renamed = re.fullmatch(r"/api/machines/([A-Za-z0-9_-]{1,64})", path)
                if renamed and method == "PUT":
                    return self._json(200, actions.rename(renamed.group(1), body))
                asking = re.fullmatch(r"/api/machines/([A-Za-z0-9_-]{1,64})/api", path)
                if asking and method == "PUT":
                    return self._json(200, actions.let_ask(asking.group(1), body))
                if method == "PUT" and path == "/api/record/name":
                    return self._json(200, actions.name_pool(body))
                if method == "POST" and path == "/api/update":
                    return self._json(202, actions.update(body))
                if renamed and method == "DELETE":
                    return self._json(200, actions.remove_machine(renamed.group(1)))
                if method == "POST" and path == "/api/leave":
                    return self._json(200, actions.leave(bool(body.get("purge", False))))
                raise PageError("not_found", f"nothing to {method} at {path}", 404)
            except PageError as error:
                self._error(error)
            except Exception as error:  # noqa: BLE001
                self._failed(error)

        def do_POST(self) -> None:
            self._answer(lambda: self._write("POST"))

        def do_PUT(self) -> None:
            self._answer(lambda: self._write("PUT"))

        def do_DELETE(self) -> None:
            self._answer(lambda: self._write("DELETE"))

        def _file(self, path: str) -> None:
            name = "index.html" if path in ("", "/") else path.lstrip("/")
            target = (page.files / name).resolve()
            if name == "index.html" and not target.is_file():  # a version without the page's files: the interface alone
                data = FALLBACK
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return
            if page.files not in target.parents or not target.is_file():
                raise PageError("not_found", f"nothing at {path}", 404)
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", (mimetypes.guess_type(target.name)[0] or "application/octet-stream")
                             + ("; charset=utf-8" if target.suffix in (".html", ".css", ".js", ".json", ".svg") else ""))
            self.send_header("Content-Length", str(len(data)))
            # index.html carries this run's token: never kept; a built page's assets/ are named by their content: kept
            cache = "no-store" if target.name == "index.html" else (
                "public, max-age=31536000, immutable" if name.startswith("assets/") else "max-age=60")
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(data)

        def _relay_by_asks(self) -> None:
            """The entry is on the driver: the request becomes an ask there (by way of the meeting point), and what it
            writes comes back as the entry's own answer would, streamed as it grows when asked to stream."""
            body = self._body()
            ask = {k: body[k] for k in ("model", "messages", "temperature", "seed", *DRAWN) if k in body}
            most = body["max_tokens"] if body.get("max_tokens") is not None else body.get("max_completion_tokens")
            if most is not None:  # none given (or null): none is made up here; the entry's own rule holds there too
                ask["max_tokens"] = most
            thinking = (body.get("chat_template_kwargs") or {}).get("enable_thinking")
            if thinking is not None:  # the page's switch, as the entry takes it
                ask["thinking"] = thinking
            caller = self._caller()
            started = page.actions.start_ask(caller, ask, self.headers.get(CLIENT_HEADER))
            job_id = started["job_id"]
            if not body.get("stream"):
                while page.actions.ask_status(caller, job_id, 30.0)["state"] not in ("done", "failed", "cancelled", "lost"):
                    pass
                answer = page.actions.ask_result(caller, job_id)
                if answer.get("interrupted"):  # as the entry says it: an error, with what was written
                    return self._json(503, {**_cut_short(answer, job_id),
                                            **({"written": {"content": answer["text"]}} if answer.get("text") else {})})
                return self._json(200, _openai_answer(answer, job_id))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def event(data: str) -> None:
                piece = f"data: {data}\n\n".encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
                self.wfile.flush()

            sent, thought = 0, 0
            try:
                while True:
                    status = page.actions.ask_status(caller, job_id, 10.0, sent, thought)
                    # Each piece is what was written between two looks, often several tokens: how many there are so
                    # far, the thinking among them, goes with it, as the entry says it.
                    counted = {"written_tokens": status["written_tokens"]} if "written_tokens" in status else {}
                    if status.get("thinking"):  # as the entry streams it: apart from the answer
                        event(json.dumps({"id": job_id, "object": "chat.completion.chunk", "model": ask.get("model"),
                                          "choices": [{"index": 0, "delta": {"reasoning_content": status["thinking"]},
                                                       "finish_reason": None}], **counted}, ensure_ascii=False))
                        thought += len(status["thinking"])
                    if status.get("text"):
                        event(json.dumps({"id": job_id, "object": "chat.completion.chunk", "model": ask.get("model"),
                                          "choices": [{"index": 0, "delta": {"content": status["text"]}, "finish_reason": None}],
                                          **counted}, ensure_ascii=False))
                        sent += len(status["text"])
                    if status["state"] in ("done", "failed", "cancelled", "lost"):
                        break
                try:
                    answer = page.actions.ask_result(caller, job_id)
                    if answer.get("interrupted"):  # as the entry says it: an error event, and no "[DONE]"
                        event(json.dumps(_cut_short(answer, job_id), ensure_ascii=False))
                        self.wfile.write(b"0\r\n\r\n")
                        self.close_connection = True
                        return
                    whole = _openai_answer(answer, job_id)
                    last = {k: v for k, v in whole.items() if k not in ("choices", "object")}
                    event(json.dumps({**last, "object": "chat.completion.chunk",
                                      "choices": [{"index": 0, "delta": {}, "finish_reason": whole["choices"][0]["finish_reason"]}]}, ensure_ascii=False))
                    event("[DONE]")
                except PageError as error:
                    event(json.dumps({"error": {"message": str(error), "type": "server_error", "code": error.code,
                                                **({"retry_after": error.more["retry_after"]} if "retry_after" in error.more else {})}}))
                self.wfile.write(b"0\r\n\r\n")
            except OSError:  # the page went away: the ask is cancelled there too
                try:
                    page.actions.cancel_ask(caller, job_id)
                except PageError:
                    pass
            self.close_connection = True

        def _relay(self, path: str) -> None:
            """The request, as it came, to the front's entry with its key; the answer back as it comes (a stream
            piece by piece)."""
            found = page.actions.entry()
            if found is None and path != "/v1/models/load" and getattr(page.actions, "asks", None) is not None:
                return self._relay_by_asks()
            if found is None:
                raise PageError("not_driver", "this machine runs no entry: ask on the pool's driver", 404)
            port, key = found
            body = self._take(MOST_BODY)
            link = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
            try:
                link.request("POST", path, body, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
                answer = link.getresponse()
                self.send_response(answer.status)
                kind = answer.getheader("Content-Type", "application/json")
                self.send_header("Content-Type", kind)
                if answer.getheader("Retry-After"):  # a busy pool says when to come back; the page tells the person
                    self.send_header("Retry-After", answer.getheader("Retry-After"))
                streamed = "event-stream" in kind
                if streamed:
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    while chunk := answer.read1(65536) if hasattr(answer, "read1") else answer.read(65536):
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.close_connection = True
                else:
                    data = answer.read()
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
            except OSError as error:
                raise PageError("failed", f"the entry did not answer: {error}", 502) from error
            finally:
                link.close()

    return Handler


def _openai_answer(answer: dict, job_id: str) -> dict:
    """An ask's answer in the shape of the entry's own (OpenAI's chat completion, with this pool's fields)."""
    out = {"id": job_id, "object": "chat.completion", "model": answer.get("model"),
           "choices": [{"index": 0, "message": {"role": "assistant", "content": answer.get("text", ""),
                                                **({"reasoning_content": answer["thinking"]} if answer.get("thinking") else {})},
                        "finish_reason": answer.get("finish_reason")}],
           "usage": {"prompt_tokens": (answer.get("metrics") or {}).get("input_tokens"),
                     "completion_tokens": (answer.get("metrics") or {}).get("output_tokens")}}
    for key in ("served_by", "sampling", "seed"):
        if answer.get(key) is not None:
            out[key] = answer[key]
    return out


def _cut_short(answer: dict, job_id: str) -> dict:
    """An ask that was cut short, as the entry says one: an error (code "interrupted") with why, and what was used."""
    metrics = answer.get("metrics") or {}
    return {"id": job_id, "model": answer.get("model"),
            "error": {"message": f"request {job_id}: {answer['interrupted'].get('why', 'the answer was cut short')}",
                      "type": "server_error", "code": "interrupted"},
            "interrupted": answer["interrupted"],
            "usage": {"prompt_tokens": metrics.get("input_tokens"), "completion_tokens": metrics.get("output_tokens")},
            **({"served_by": answer["served_by"]} if answer.get("served_by") else {})}


def _unquote(text: str) -> str:
    from urllib.parse import unquote

    return unquote(text)
