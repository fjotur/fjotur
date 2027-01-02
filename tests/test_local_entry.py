"""The entry's address on a machine that is not the driver: every format passes as it is, to the driver's real entry."""

import http.client
import json
import pathlib
import socket
import tempfile
import threading
import time
import types
from contextlib import contextmanager

import pytest
from fake_engine import FakeEngine
from test_entry_anthropic import Counted, Seen, wait_for

from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef, Slot
from fjotur.dispatch import HelpTheWaiting
from fjotur.entry import Entry, Model
from fjotur.entry_anthropic import AnthropicMessages
from fjotur.entry_http import EntryServer
from fjotur.entry_ollama import OllamaApi
from fjotur.entry_responses import ResponsesApi
from fjotur.host.local_entry import LocalEntry, key_check
from fjotur.jobs import JobQueue
from fjotur.meet import entry_side
from fjotur.member_entry import AT_ONCE, PoolChannel, Refused, Unreachable
from fjotur.members import Members, create, invite, take_invite
from fjotur.transport import MeetingPoint

WHOLE = ChunkRef("m")
KEY = b"driver-key"  # the driver's entry's own
LOCAL = b"this-machines-key"
HELLO = [{"role": "user", "content": "hello"}]
TOOL = {"type": "function", "function": {"name": "read", "description": "Reads a file.",
                                         "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}


@contextmanager
def driver(engine=None):
    """The driver's entry with every format it answers, its clocks fixed so that two of them answer alike."""
    agent = DeviceAgent("m", engine or FakeEngine(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    line = JobQueue(HelpTheWaiting(), [(agent, WHOLE)], 1)
    ids = iter(f"job-{n}" for n in range(1000))
    entry = Entry({"m": Model(line, Seen(), 2048)}, lambda: next(ids), time.monotonic)
    same = dict(kind="interactive", equivalence="distribution", new_seed=lambda: 4242)
    formats = [AnthropicMessages(entry, ["m"], **same), ResponsesApi(entry, ["m"], **same, clock=lambda: 1_700_000_000.0),
               OllamaApi(entry, ["m"], **same, clock=lambda: 1_700_000_000.0)]
    server = EntryServer(entry, ["m"], KEY, max_tokens=6, clock=lambda: 1_700_000_000.0, formats=formats, vouches=b"this run's", **same)
    try:
        yield server, entry
    finally:
        server.close()


@contextmanager
def member(server, channel=None):
    """Another machine of the pool, joined by an invite, with its own address: by way of a real meeting point."""
    with tempfile.TemporaryDirectory() as folder:
        folder = pathlib.Path(folder) / "pool"
        create(folder)
        point = MeetingPoint(None, members=Members(folder), entry=entry_side(server.address[1], KEY.decode(), b"this run's"))
        credential, _ = take_invite(invite(folder, "laptop", f"127.0.0.1:{point.address[1]}"))
        local = LocalEntry(channel or PoolChannel(lambda: (point.address, credential.identity(), credential.secret)), key_check(lambda: LOCAL))
        try:
            yield local
        finally:
            local.close()
            point.close()


def call(address, method, path, body=None, headers=None, key=None):
    link = http.client.HTTPConnection(*address, timeout=20)
    sent = {"Content-Type": "application/json", **(headers or {})}
    if key is not None:
        sent["Authorization"] = "Bearer " + key.decode()
    link.request(method, path, json.dumps(body).encode() if body is not None else None, sent)
    answer = link.getresponse()
    raw = answer.read()
    link.close()
    return answer.status, answer.getheader("Content-Type"), answer.getheader("Retry-After"), raw


ASKED = [
    ("GET", "/v1/models", None, {}),
    ("POST", "/v1/chat/completions", {"model": "m", "messages": HELLO, "max_tokens": 6}, {}),
    ("POST", "/v1/chat/completions", {"model": "m", "messages": HELLO, "max_tokens": 6, "stream": True,
                                      "stream_options": {"include_usage": True}}, {}),
    ("POST", "/v1/chat/completions", {"model": "m", "messages": HELLO, "max_tokens": 6, "tools": [TOOL]}, {}),
    ("POST", "/v1/messages", {"model": "m", "max_tokens": 6, "messages": HELLO}, {"anthropic-version": "2023-06-01"}),
    ("POST", "/v1/messages", {"model": "m", "max_tokens": 6, "messages": HELLO, "stream": True}, {"anthropic-version": "2023-06-01"}),
    ("POST", "/v1/messages/count_tokens", {"model": "m", "messages": HELLO}, {"anthropic-version": "2023-06-01"}),
    ("POST", "/v1/responses", {"model": "m", "input": "hello", "max_output_tokens": 6}, {}),
    ("POST", "/v1/responses", {"model": "m", "input": "hello", "max_output_tokens": 6, "stream": True}, {}),
    ("GET", "/api/tags", None, {}),
    ("POST", "/api/chat", {"model": "m:latest", "messages": HELLO, "options": {"num_predict": 6}, "stream": False}, {}),
    ("POST", "/api/chat", {"model": "m:latest", "messages": HELLO, "options": {"num_predict": 6}}, {}),  # a stream of lines
    ("POST", "/v1/messages?beta=true", {"model": "m", "max_tokens": 6, "messages": HELLO}, {"anthropic-beta": "x", "anthropic-version": "2023-06-01"}),
    ("POST", "/v1/chat/completions", {"model": "none-such", "messages": HELLO}, {}),
    ("GET", "/", None, {}),
    ("POST", "/api/show", {"model": "m:latest"}, {}),
    ("POST", "/api/generate", {"model": "m", "prompt": "hello", "options": {"num_predict": 6}, "stream": False}, {}),
    ("POST", "/v1/responses/input_tokens", {"model": "m", "input": "hello"}, {}),
]


def without_durations(raw: bytes) -> bytes:
    """Ollama's answers say how long they took: the one thing two runs of the same request do not share."""
    out = []
    for line in raw.splitlines():
        try:
            said = json.loads(line)
        except ValueError:
            out.append(line)
            continue
        if isinstance(said, dict):
            said = {k: v for k, v in said.items() if not k.endswith("_duration")}
        out.append(json.dumps(said).encode())
    return b"\n".join(out)


def test_every_format_comes_back_through_this_machine_as_the_driver_s_entry_gives_it():
    for method, path, body, headers in ASKED:
        with driver() as (server, _):
            direct = call(server.address, method, path, body, headers, KEY)
        with driver() as (server, _), member(server) as local:
            relayed = call(local.address, method, path, body, headers, LOCAL)
        assert relayed[:3] == direct[:3], (method, path, body)
        assert without_durations(relayed[3]) == without_durations(direct[3]), (method, path, body)
        assert direct[0] == 200 or ("none-such" in str(body) and direct[0] != 401), (path, direct)


def test_the_key_here_is_this_machine_s_own_and_the_driver_s_is_not_taken_here():
    with driver() as (server, entry), member(server) as local:
        for key, path in ((None, "/v1/models"), (b"wrong", "/v1/models"), (KEY, "/v1/models"), (KEY, "/v1/messages"), (None, "/api/tags")):
            status, kind, _, raw = call(local.address, "GET" if path != "/v1/messages" else "POST", path,
                                        {} if path == "/v1/messages" else None, key=key)
            assert status == 401 and kind == "application/json", (key, path, status, raw)
        said = json.loads(call(local.address, "POST", "/v1/messages", {}, key=KEY)[3])
        assert said["type"] == "error" and said["error"]["type"] == "authentication_error"  # in Anthropic's shape
        assert "error" in json.loads(call(local.address, "GET", "/api/tags", key=KEY)[3])
        status, *_ = call(local.address, "GET", "/v1/models", headers={"x-api-key": LOCAL.decode()})
        assert status == 200  # Anthropic's way of giving it is taken as well
        assert not entry.records


def test_a_caller_that_leaves_while_its_prompt_is_read_stops_its_job_on_the_driver():
    asked = {"model": "m", "max_tokens": 6, "messages": HELLO}
    for path, body in (("/v1/messages", {**asked, "stream": True}), ("/v1/chat/completions", asked),
                       ("/v1/responses", {"model": "m", "input": "hello", "max_output_tokens": 6, "stream": True})):
        engine = Counted()
        with driver(engine) as (server, entry), member(server) as local:
            link = socket.create_connection(local.address)
            data = json.dumps(body).encode()
            link.sendall(f"POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{local.address[1]}\r\nAuthorization: Bearer {LOCAL.decode()}\r\n"
                         f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
            assert engine.waiting.wait(10)  # the driver's device is reading the prompt, held there
            link.close()
            assert wait_for(lambda: entry.records), f"{path}: nothing was stopped"
            [record] = entry.records
            assert record.outcome == "abandoned" and record.tokens == 0, (path, record)
            engine.let(100)


def test_a_stream_comes_piece_by_piece_before_its_answer_is_written_whole():
    engine = Counted()
    with driver(engine) as (server, _), member(server) as local:
        link = http.client.HTTPConnection(*local.address, timeout=20)
        link.request("POST", "/v1/chat/completions",
                     json.dumps({"model": "m", "messages": HELLO, "max_tokens": 6, "stream": True}).encode(),
                     {"Authorization": "Bearer " + LOCAL.decode(), "Content-Type": "application/json"})
        engine.let(2)  # the prompt read, and one token written: no more until let
        answer = link.getresponse()
        assert answer.status == 200 and "event-stream" in answer.getheader("Content-Type")
        first = answer.read1(65536)
        assert first.startswith(b"data: ")  # here while the device still waits to write the rest
        engine.let(100)
        rest = answer.read()
        assert rest.rstrip().endswith(b"data: [DONE]")
        link.close()


class Failing:
    def __init__(self, error):
        self.error = error

    def send(self, method, path, headers, body):
        error = self.error

        class Exchange:
            def head(self):
                raise error

            def chunks(self):
                return iter(())

            def close(self):
                pass

        return Exchange()


def test_a_driver_that_cannot_be_reached_or_will_not_take_this_machine_is_said_in_the_caller_s_format():
    with driver() as (server, _):
        for error, status in ((Unreachable("the line to the driver broke"), 502), (Refused("this machine was taken back"), 403)):
            with member(server, Failing(error)) as local:
                got, kind, _, raw = call(local.address, "POST", "/v1/chat/completions", {"model": "m", "messages": HELLO}, key=LOCAL)
                assert got == status and json.loads(raw)["error"]["message"] == str(error)
                got, _, _, raw = call(local.address, "POST", "/v1/messages", {"model": "m", "messages": HELLO}, key=LOCAL)
                assert got == status and json.loads(raw)["type"] == "error"
                got, _, _, raw = call(local.address, "POST", "/api/chat", {"model": "m", "messages": HELLO}, key=LOCAL)
                assert got == status and json.loads(raw)["error"] == str(error)


@pytest.mark.parametrize("status, openai, anthropic", [
    (403, "invalid_request_error", "permission_error"), (429, "rate_limit_error", "rate_limit_error"),
    (404, "invalid_request_error", "not_found_error"), (413, "invalid_request_error", "request_too_large"), (502, "server_error", "api_error")])
def test_an_error_said_here_is_of_the_kind_each_format_has_for_it(status, openai, anthropic):
    from fjotur.host.local_entry import error_body

    said = {path: json.loads(error_body(path, status, "why", "code")[1]) for path in ("/v1/chat/completions", "/v1/responses", "/v1/messages", "/api/chat")}
    assert said["/v1/chat/completions"]["error"]["type"] == said["/v1/responses"]["error"]["type"] == openai
    assert said["/v1/messages"] == {"type": "error", "error": {"type": anthropic, "message": "why"}} and said["/api/chat"] == {"error": "why"}


def test_either_header_may_carry_the_key_as_on_the_driver():
    with driver() as (server, _), member(server) as local:
        for address, key in ((server.address, KEY), (local.address, LOCAL)):
            for headers in ({"x-api-key": key.decode()}, {"x-api-key": key.decode(), "Authorization": "Bearer of-another-service"},
                            {"x-api-key": "of-another-service", "Authorization": "Bearer " + key.decode()}):
                assert call(address, "POST", "/v1/messages/count_tokens", {"model": "m", "messages": HELLO}, headers)[0] == 200, headers
            assert call(address, "GET", "/v1/models", headers={"x-api-key": "wrong", "Authorization": "Bearer wrong"})[0] == 401


class Held:
    """A driver that answers a question only when let, and counts what is under way."""

    def __init__(self):
        self.let, self.now, self.most, self.asked, self.lock = threading.Event(), 0, 0, 0, threading.Lock()

    def send(self, method, path, headers, body):
        long = path == "/v1/chat/completions"
        with self.lock:
            self.now += 1
            self.asked += 1
            self.most = max(self.most, self.now)

        def head():
            if long:
                self.let.wait(20)
            return 200, [("Content-Type", "application/json")]

        def close():
            with self.lock:
                self.now -= 1

        return types.SimpleNamespace(head=head, chunks=lambda: iter([b"{}"]), close=close)


def test_more_at_once_than_the_driver_carries_wait_here_and_the_models_are_said_meanwhile():
    held = Held()
    local = LocalEntry(held, key_check(lambda: LOCAL))
    got = []
    try:
        asking = [threading.Thread(target=lambda: got.append(call(local.address, "POST", "/v1/chat/completions", {}, key=LOCAL)[0])) for _ in range(AT_ONCE + 4)]
        for one in asking:
            one.start()
        wait_for(lambda: held.now == AT_ONCE - 1)
        assert call(local.address, "GET", "/v1/models", key=LOCAL)[0] == 200 and not got  # not behind the long ones
        with socket.create_connection(local.address) as leaving:  # one that waits and leaves takes no place
            leaving.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{local.address[1]}\r\nAuthorization: Bearer {LOCAL.decode()}\r\n"
                            "Content-Length: 2\r\n\r\n{}".encode())
        time.sleep(0.7)
        held.let.set()
        for one in asking:
            one.join(20)
        assert got == [200] * (AT_ONCE + 4) and held.most <= AT_ONCE
        assert held.asked == AT_ONCE + 4 + 1  # those, and the models: the one that left was never sent on
        wait_for(lambda: held.now == 0)
    finally:
        held.let.set()
        local.close()


def test_a_request_the_driver_never_took_gives_its_place_back():
    """More of them than there are places: were one kept each time, this machine's programs would wait for good."""
    class Failing(Held):
        broken: Exception | None = None

        def send(self, *given):
            exchange, broken = super().send(*given), self.broken
            if broken:
                def head():
                    raise broken
                exchange.head = head
            return exchange

    failing = Failing()
    failing.let.set()
    local = LocalEntry(failing, key_check(lambda: LOCAL))
    try:
        for failing.broken, status in ((Unreachable("not there"), 502), (Refused("too many", 429, "busy", 1), 429)):
            for path in ("/v1/chat/completions", "/v1/messages/count_tokens"):
                assert [call(local.address, "POST", path, {}, key=LOCAL)[0] for _ in range(AT_ONCE + 1)] == [status] * (AT_ONCE + 1), path
        failing.broken = None
        assert call(local.address, "POST", "/v1/chat/completions", {}, key=LOCAL)[0] == 200
        assert call(local.address, "POST", "/v1/messages/count_tokens", {}, key=LOCAL)[0] == 200
        wait_for(lambda: failing.now == 0)  # and each was closed toward the driver
    finally:
        local.close()


def test_only_the_headers_a_format_needs_go_on_and_this_machine_s_key_never():
    from fjotur.host.local_entry import passed_on

    assert passed_on([("Authorization", "Bearer x"), ("x-api-key", "x"), ("Host", "h"), ("Content-Length", "3"), ("Cookie", "c"),
                      ("X-Fjotur-Caller", "batch"), ("anthropic-version", "2023-06-01"), ("anthropic-beta", "b"),
                      ("Content-Type", "application/json"), ("Connection", "keep-alive")]) == [
        ("anthropic-version", "2023-06-01"), ("anthropic-beta", "b"), ("Content-Type", "application/json")]


def raw(address, text: bytes) -> bytes:
    with socket.create_connection(address, timeout=20) as link:
        link.sendall(text)
        got = b""
        while part := link.recv(65536):
            got += part
    return got


def said_as(address, head: str, body: bytes = b"", path="/v1/chat/completions", method="POST", host=None):
    host = host or f"127.0.0.1:{address[1]}"
    return raw(address, f"{method} {path} HTTP/1.1\r\nHost: {host}\r\nAuthorization: Bearer {LOCAL.decode()}\r\nConnection: close\r\n{head}\r\n".encode() + body)


def test_a_web_page_is_turned_away_before_its_key_is_looked_at():
    with driver() as (server, entry), member(server) as local:
        for head, host in (("Origin: https://site.example\r\n", None), ("Origin: null\r\n", None), ("", "site.example"), ("", f"site.example:{local.address[1]}")):
            assert said_as(local.address, head, method="GET", path="/v1/models", host=host).startswith(b"HTTP/1.1 403"), (head, host)
        assert said_as(local.address, "", method="GET", path="/v1/models", host=f"localhost:{local.address[1]}").startswith(b"HTTP/1.1 200")


def test_a_body_sent_in_chunks_is_the_same_request_and_one_said_two_ways_is_none():
    data = json.dumps({"model": "m", "messages": HELLO, "max_tokens": 6}).encode()
    chunks = b"%x\r\n%s\r\n%X;x=y\r\n%s\r\n0\r\nTrailer: x\r\n\r\n" % (10, data[:10], len(data) - 10, data[10:])
    with driver() as (server, entry), member(server) as local:
        whole = said_as(local.address, f"Content-Length: {len(data)}\r\n", data)
        in_chunks = said_as(local.address, "Transfer-Encoding: chunked\r\n", chunks)
        assert whole.startswith(b"HTTP/1.1 200") and json.loads(whole.split(b"\r\n\r\n", 1)[1])["choices"] == json.loads(in_chunks.split(b"\r\n\r\n", 1)[1])["choices"]
        asked = len(entry.records)
        for head, body in ((f"Content-Length: {len(data)}\r\nTransfer-Encoding: chunked\r\n", chunks), ("Content-Length: 5\r\nContent-Length: 6\r\n", data),
                           ("Content-Length: +5\r\n", data), ("Content-Length: 1_0\r\n", data), ("Transfer-Encoding: gzip\r\n", data),
                           ("Transfer-Encoding: chunked\r\n", b"-5\r\nhello\r\n"), ("Transfer-Encoding: chunked\r\n", b"5\r\nhelloXX0\r\n\r\n"),
                           (f"Content-Length: {4 * 2**20 + 1}\r\n", b""), ("Transfer-Encoding: chunked\r\n", b"400001\r\n")):
            got = said_as(local.address, head, body)
            assert got[9:12] in (b"400", b"413", b"501") and got.count(b"HTTP/1.1") == 1, (head, got[:80])
        assert len(entry.records) == asked


def test_files_and_batches_and_whatever_is_not_listed_are_said_to_be_the_driver_s():
    with driver() as (server, _), member(server) as local:
        for path in ("/v1/files", "/v1/batches", "/v1/batches/b-1", "/v1/fjotur/count", "/api/pull", "/page", "/v1/../api/tags", "/v1/%6dodels", "/v1//models"):
            for method in ("GET", "POST"):
                got = said_as(local.address, "", method=method, path=path)
                assert got.startswith(b"HTTP/1.1 404") and b"driver" in got, (path, got[:60])
                assert (b"driver_only" in got) == path.startswith(("/v1/files", "/v1/batches")), path


def test_it_listens_only_where_this_machine_s_programs_reach_it():
    import pytest

    with pytest.raises(ValueError):
        LocalEntry(Failing(Unreachable()), key_check(lambda: LOCAL), bind="0.0.0.0")
