"""The way from the owner's other machines to the pool's LLM entry: who may, what may be asked, how much at once, and how
soon a right taken back ends what runs."""

import http.server
import json
import threading
import time

import pytest

from fjotur import members, wire
from fjotur.link import TransportError, _context, _Link
from fjotur.member_entry import (AT_ONCE, HEADERS, PATHS, PIECE, DriverSide, EntryRequest, Gate, PoolChannel, Refused, Unreachable,
                                 request_of)
from fjotur.members import Members, create, entry_for, entry_machines, invite, remove, take_invite
from fjotur.transport import MeetingPoint

KEY = "entry-key"


@pytest.fixture(autouse=True)
def with_it(monkeypatch):
    """What this file holds is held whether or not the version that goes out has it (``members.API_ELSEWHERE``)."""
    monkeypatch.setattr(members, "API_ELSEWHERE", True)


class Entry:
    """An entry that keeps what it was asked and answers when told to."""

    def __init__(self):
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length)
                outer.asked.append((self.command, self.path, dict(self.headers.items()), body))
                outer.here.release()
                if outer.hold.wait(20) and len(body) == length:
                    self.send_response(outer.status)
                    for k, v in {"Content-Type": "text/x", "X-Secret": KEY, "Transfer-Encoding": "chunked", **outer.more}.items():
                        self.send_header(k, v)
                    self.end_headers()
                    try:
                        for piece in outer.pieces:
                            time.sleep(outer.each)
                            self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
                            self.wfile.flush()
                        self.wfile.write(b"0\r\n\r\n")
                    except OSError:
                        outer.left.set()

            do_GET = do_POST

        self.asked, self.here, self.hold, self.left = [], threading.Semaphore(0), threading.Event(), threading.Event()
        self.pieces, self.each, self.status, self.more = [b"one", b"two"], 0.0, 200, {}
        self.hold.set()
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.port = self.server.server_address[1]


class Pool:
    def __init__(self, tmp_path, **how):
        self.folder, self.entry = tmp_path / "pool", Entry()
        create(self.folder)
        self.members = Members(self.folder, shared=b"shared")
        self.side = DriverSide(lambda *asked: EntryRequest(self.entry.port, KEY, *asked), **{"look_every_s": 0.05, **how})
        self.point = MeetingPoint(None, members=self.members, entry=self.side.serve)

    def join(self, machine="laptop", role="owner"):
        credential, _ = take_invite(invite(self.folder, machine, f"127.0.0.1:{self.point.address[1]}", role=role))
        return credential

    def ask(self, credential, method="POST", path="/v1/messages", headers=(), body=b"{}"):
        return PoolChannel(lambda: (self.point.address, credential.identity(), credential.secret)).send(method, path, list(headers), body)

    def link(self, identity, secret):
        import socket
        raw = socket.create_connection(self.point.address, timeout=10)
        return _Link(_context(secret.encode(), server=False, identity=identity).wrap_socket(raw), 2**20)

    def said(self, credential, asked) -> dict:
        link = self.link(credential.identity(), credential.secret)
        try:
            link.send({**wire.hello_versions(), "entry": asked})
            return link.receive()
        finally:
            link.close()


@pytest.fixture
def pool(tmp_path):
    made = Pool(tmp_path)
    yield made
    made.point.close()
    made.entry.server.shutdown()
    made.entry.server.server_close()


ASKED = {"method": "POST", "path": "/v1/messages", "headers": [["content-type", "application/json"]], "length": 2}


def wait_for(what, within=5.0):
    end = time.monotonic() + within
    while time.monotonic() < end:
        if what():
            return True
        time.sleep(0.01)
    return False


def test_a_request_goes_with_the_entry_s_key_and_only_what_is_listed_and_its_answer_comes_without_what_is_not(pool):
    body = bytes(range(256)) * 1024  # four pieces
    exchange = pool.ask(pool.join(), headers=[("Content-Type", "application/json"), ("Authorization", "Bearer mine"), ("x-api-key", "mine"),
                                              ("X-Fjotur-Caller", "batch"), ("Cookie", "c"), ("anthropic-version", "1")], body=body)
    status, headers = exchange.head()
    assert (status, {k.lower() for k, _ in headers}, b"".join(exchange.chunks())) == (200, {"content-type"}, b"onetwo")
    [(method, path, got, came)] = pool.entry.asked
    assert (method, path, came) == ("POST", "/v1/messages", body)
    got = {k.lower(): v for k, v in got.items()}
    assert got.pop("host") == f"127.0.0.1:{pool.entry.port}"
    assert got == {"content-type": "application/json", "anthropic-version": "1", "authorization": f"Bearer {KEY}", "content-length": str(len(body))}


def test_a_refusal_of_the_entry_s_comes_as_it_gave_it(pool):
    pool.entry.status, pool.entry.more = 503, {"Retry-After": "7"}
    status, headers = pool.ask(pool.join()).head()
    assert status == 503 and ("Retry-After", "7") in headers


def test_who_may(pool):
    owner = pool.join()
    assert "go" in pool.said(owner, ASKED)
    entry_for(pool.folder, "laptop", False)
    assert pool.said(owner, ASKED)["status"] == 403
    entry_for(pool.folder, "laptop", True)
    assert "go" in pool.said(owner, ASKED)
    lent = pool.join("lent", role="supplier")
    assert pool.said(lent, ASKED)["status"] == 403
    entry_for(pool.folder, "lent", True)  # the role decides, whatever is marked
    assert pool.said(lent, ASKED)["status"] == 403
    asked = len(pool.entry.asked)
    code = invite(pool.folder, "new", "127.0.0.1:1")
    from fjotur.members import decode_invite
    data = decode_invite(code)
    for identity, secret in ((f"j:{data['c']}", data["k"]), ("old", "shared")):
        link = pool.link(identity, secret)
        link.send({**wire.hello_versions(), "entry": ASKED})
        with pytest.raises((TransportError, OSError)):
            assert "go" not in link.receive()
            link.receive()
        link.close()
    remove(pool.folder, "laptop")
    with pytest.raises((TransportError, OSError)):
        pool.said(owner, ASKED)
    assert len(pool.entry.asked) == asked


def test_a_machine_that_joined_before_has_it_off_until_its_owner_turns_it_on(pool):
    """The list as 1.11.0 left it, and an invite 1.11.0 made that is used after the upgrade."""
    code = invite(pool.folder, "laptop", f"127.0.0.1:{pool.point.address[1]}")
    [path] = (pool.folder / "invites").glob("*.json")
    kept = json.loads(path.read_text())
    del kept["entry"]
    path.write_text(json.dumps(kept))
    credential, _ = take_invite(code)
    assert entry_machines(pool.folder) == set() and pool.said(credential, ASKED)["status"] == 403
    entry_for(pool.folder, "laptop", True)
    assert "go" in pool.said(credential, ASKED)


def test_taking_a_machine_out_or_lending_it_again_turns_it_off(pool):
    pool.join()
    remove(pool.folder, "laptop")
    assert entry_machines(pool.folder) == set()
    pool.join()
    assert entry_machines(pool.folder) == {"laptop"}
    pool.join(role="supplier")
    assert entry_machines(pool.folder) == set()


@pytest.mark.parametrize("change", [
    {"path": "/v1/files"}, {"path": "/v1/batches"}, {"path": "/v1/messages?beta=true"}, {"path": "/v1/../v1/messages"}, {"path": "/v1/%6dessages"},
    {"path": "/v1//messages"}, {"path": "\\v1\\messages"}, {"path": "http://site.example/v1/messages"}, {"path": "/v1/messages\r\nX: y"}, {"path": "/v1/messages\0"},
    {"path": ["/v1/messages"]}, {"path": "/api/lend"}, {"method": "DELETE"}, {"method": "GET"}, {"method": "POST\r\n"}, {"method": None}, {"length": -1}, {"length": True},
    {"length": 32 * 2**20 + 1}, {"length": "2"}, {"headers": [["x-fjotur-caller", "batch"]]}, {"headers": [["authorization", "Bearer x"]]},
    {"headers": [["host", "x"]]}, {"headers": [["accept", "a\r\nb: c"]]}, {"headers": [["accept", "a"], ["Accept", "b"]]}, {"headers": {"accept": "a"}},
    {"headers": [["accept", "a" * 20000]]}, {"headers": [["transfer-encoding", "chunked"]]}, {"more": 1}])
def test_what_is_not_on_the_lists_is_refused_before_anything_of_it_is_taken(pool, change):
    said = pool.said(pool.join(), {**ASKED, **change})
    assert set(said) == {"refused", "status", "code", "after"} and 400 <= said["status"] < 500
    assert not pool.entry.asked


def test_the_lists_are_of_what_the_entry_answers():
    from fjotur.entry_anthropic import AnthropicMessages, MOST_BODY as anthropics
    from fjotur.entry_http import LOAD_PATH, MAX_BODY
    from fjotur.entry_ollama import OllamaApi
    from fjotur.entry_responses import MOST_BODY as responses, ResponsesApi
    served = {"/v1/models", "/v1/chat/completions", LOAD_PATH}
    for path, (methods, most) in PATHS.items():
        assert path in served or any(kind.serves(None, path) for kind in (AnthropicMessages, ResponsesApi, OllamaApi)), path
        assert (most == 0) == ("GET" in methods)
    assert PATHS["/v1/chat/completions"][1] == MAX_BODY and PATHS["/v1/messages"][1] == anthropics and PATHS["/v1/responses"][1] == responses
    assert not HEADERS & {"authorization", "x-api-key", "host", "cookie", "x-fjotur-caller", "content-length", "transfer-encoding"}


@pytest.mark.parametrize("pieces", [[b"abc"], [b"a", b"bc"], ["ab"], [b""]])
def test_a_body_of_another_length_than_said_never_reaches_the_entry_whole(pool, pieces):
    credential = pool.join()
    link = pool.link(credential.identity(), credential.secret)
    link.send({**wire.hello_versions(), "entry": ASKED})
    assert "go" in link.receive()
    with pytest.raises((TransportError, OSError)):
        for piece in pieces:
            link.send({"piece": piece})
        said = link.receive()
        assert "refused" in said or "failed" in said, said
        link.receive()
    assert not any(len(body) == 2 for *_, body in pool.entry.asked)


def test_a_piece_larger_than_one_may_be_is_not_held(pool):
    credential = pool.join()
    link = pool.link(credential.identity(), credential.secret)
    link.send({**wire.hello_versions(), "entry": {**ASKED, "length": 2 * PIECE}})
    assert "go" in link.receive()
    with pytest.raises((TransportError, OSError)):
        link.send({"piece": bytes(2 * PIECE)})
        assert "head" not in link.receive()
        link.receive()


@pytest.mark.parametrize("how", ["turned off", "taken out"])
def test_a_right_taken_back_ends_what_runs_and_the_entry_hears_it(pool, how):
    pool.entry.pieces, pool.entry.each = [b"x"] * 10000, 0.01
    credential = pool.join()
    other = pool.ask(pool.join("desk"))
    exchange = pool.ask(credential)
    exchange.head(), other.head()
    chunks, others = exchange.chunks(), other.chunks()
    assert next(chunks) == b"x"
    (remove(pool.folder, "laptop") if how == "taken out" else entry_for(pool.folder, "laptop", False))
    pool.point.drop_revoked()
    with pytest.raises((TransportError, OSError, wire.WireError)):
        for _ in chunks:
            pass
    assert pool.entry.left.wait(5)
    assert next(others) == b"x"  # the other machine's goes on
    other.close()


def test_a_list_that_cannot_be_read_ends_nothing_and_lets_nothing_new_in(pool, monkeypatch):
    pool.entry.pieces, pool.entry.each = [b"x"] * 1000, 0.01
    credential = pool.join()
    exchange = pool.ask(credential)
    exchange.head()

    def unreadable(folder):
        raise PermissionError("now")
    monkeypatch.setattr("fjotur.members.entry_machines", unreadable)
    pool.point.drop_revoked()
    assert next(exchange.chunks()) == b"x"
    assert pool.said(credential, ASKED)["status"] == 403
    exchange.close()


def test_whoever_leaves_while_nothing_is_written_yet_stops_the_job(pool):
    pool.entry.hold.clear()
    exchange = pool.ask(pool.join())
    failed = []

    def wait():
        try:
            exchange.head()
        except Unreachable as error:
            failed.append(error)
    waiting = threading.Thread(target=wait)
    waiting.start()
    assert pool.entry.here.acquire(timeout=5)
    exchange.close()
    waiting.join(5)
    assert failed and not waiting.is_alive()
    pool.entry.pieces, pool.entry.each = [b"x"] * 1000, 0.01
    pool.entry.hold.set()
    assert pool.entry.left.wait(5)


def test_a_long_wait_is_said_to_go_on_and_silence_is_not(tmp_path):
    pool = Pool(tmp_path, wait_every_s=0.1)
    pool.entry.hold.clear()
    credential = pool.join()
    exchange = PoolChannel(lambda: (pool.point.address, credential.identity(), credential.secret)).send("POST", "/v1/messages", [], b"{}")
    exchange._quiet = 0.5  # noqa: SLF001 - a minute, in a test
    threading.Timer(1.5, pool.entry.hold.set).start()
    assert exchange.head()[0] == 200 and b"".join(exchange.chunks()) == b"onetwo"
    pool.point.close()

    slow = Pool(tmp_path / "b", wait_every_s=60)
    slow.entry.hold.clear()
    credential = slow.join()
    exchange = slow.ask(credential)
    exchange._quiet = 0.3  # noqa: SLF001
    with pytest.raises(Unreachable):
        exchange.head()
    slow.entry.hold.set()
    slow.point.close()


def test_an_entry_that_is_not_there_is_said_without_what_this_machine_knows_of_it(pool):
    pool.entry.server.shutdown()
    pool.entry.server.server_close()
    with pytest.raises(Unreachable) as said:
        pool.ask(pool.join()).head()
    assert KEY not in str(said.value) and str(pool.entry.port) not in str(said.value)


def test_an_answer_cut_short_is_not_one_that_ended(pool):
    pool.entry.pieces, pool.entry.each = [b"x"] * 1000, 0.01
    exchange = pool.ask(pool.join())
    exchange.head()
    chunks = exchange.chunks()
    next(chunks)
    pool.side._open = None  # noqa: SLF001
    for link in list(pool.point._asking):  # noqa: SLF001 - the driver's machine goes
        link.abort()
    with pytest.raises((TransportError, OSError)):
        list(chunks)


def test_no_more_at_once_than_let_and_room_again_after(pool):
    pool.entry.hold.clear()
    credential, desk = pool.join(), pool.join("desk")
    held = [pool.ask(credential) for _ in range(AT_ONCE)]
    for exchange in held:
        threading.Thread(target=lambda e=exchange: _quietly(e.head), daemon=True).start()
    for _ in held:
        assert pool.entry.here.acquire(timeout=10)
    with pytest.raises(Refused) as why:
        pool.ask(credential).head()
    assert why.value.status == 429 and why.value.after
    other = pool.ask(desk)
    threading.Thread(target=lambda: _quietly(other.head), daemon=True).start()
    assert pool.entry.here.acquire(timeout=5)  # another machine still has room
    for exchange in [*held, other]:
        exchange.close()
    pool.entry.hold.set()

    def again():
        try:
            return pool.ask(credential).head()[0] == 200
        except Refused:
            return False
    assert wait_for(again)


def _quietly(what):
    try:
        what()
    except Exception:  # noqa: BLE001
        pass


def test_the_gate_counts_a_machine_all_of_them_and_a_minute():
    now = [0.0]
    gate = Gate(at_once=2, in_all=3, a_minute=5, clock=lambda: now[0])
    with gate.one("a"), gate.one("a"), gate.one("b"):
        for machine in ("a", "c"):
            with pytest.raises(Refused), gate.one(machine):
                pass
    for _ in range(2):  # a began two and was turned away once
        with gate.one("a"):
            pass
    with pytest.raises(Refused) as why, gate.one("a"):
        pass
    assert why.value.after == 61 or why.value.after == 60 or 0 < why.value.after <= 61
    now[0] = 60.0
    with gate.one("a"):
        pass


def test_the_machine_s_host_is_told_whether_it_may(pool):
    from fjotur.members import ask_pool
    credential = pool.join()
    address = f"127.0.0.1:{pool.point.address[1]}"
    assert ask_pool(address, credential)["entry"] is True
    entry_for(pool.folder, "laptop", False)
    assert ask_pool(address, credential)["entry"] is False


def test_a_driver_from_before_says_nothing_and_that_is_unreachable(tmp_path):
    """What a meeting point that knows no such request does with it: it closes."""
    pool = Pool(tmp_path)
    pool.point.close()
    point = MeetingPoint(None, members=pool.members)
    credential, _ = take_invite(invite(pool.folder, "laptop", f"127.0.0.1:{point.address[1]}"))
    from fjotur.members import ask_pool
    assert "entry" not in ask_pool(f"127.0.0.1:{point.address[1]}", credential)
    with pytest.raises(Refused) as why:
        PoolChannel(lambda: (point.address, credential.identity(), credential.secret)).send("POST", "/v1/messages", [], b"{}").head()
    assert why.value.status == 409
    point.close()


def test_request_of_takes_what_is_listed():
    assert request_of(ASKED) == ("POST", "/v1/messages", [("content-type", "application/json")], 2)


def test_the_entry_is_told_whose_request_it_is_and_a_member_cannot_say_so_itself(tmp_path):
    """What the pool keeps of a conversation is its caller's: the key the request arrives with is the pool's own."""
    from fjotur.vouched import caller_in, headers_for

    vouching = Pool(tmp_path, vouch=lambda member: headers_for(b"this run's", member))
    try:
        laptop, attic = vouching.join(), vouching.join("attic-pc")
        for credential, claims in ((laptop, ()), (attic, list(headers_for(b"guessed", laptop.identity()).items()))):
            answer = vouching.ask(credential, headers=claims)
            answer.head()
            assert b"".join(answer.chunks()) == b"onetwo"
        assert [caller_in(asked[2], b"this run's") for asked in vouching.entry.asked] == [laptop.identity(), attic.identity()]
    finally:
        vouching.point.close()
        vouching.entry.server.shutdown()
        vouching.entry.server.server_close()
