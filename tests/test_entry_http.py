"""The entry over HTTP, on a line of devices that need no model. The server
listens on the loopback address at a port the system picks, and is closed
at the end of every test."""

import http.client
import json
import socket
import threading
import time
from contextlib import contextmanager

import pytest
from fake_engine import FakeEngine, Stepped

from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef, Slot
from fjotur.coordinate import generate
from fjotur.dispatch import HelpTheWaiting
from fjotur.entry import Entry, Model
from fjotur.entry_http import EntryServer
from fjotur.jobs import JobQueue, LineLost

WHOLE = ChunkRef("m")
KEY = b"test-key"
USER = [{"role": "user", "content": "hello"}]


class Chat:
    """A message becomes its role's first letter and its content, a token per
    character. A token decodes to one letter. ``ends`` are the tokens that
    end an answer."""

    def __init__(self, ends=()):
        self.end_tokens = frozenset(ends)

    def encode(self, prompt):
        if isinstance(prompt, str):
            prompt = [{"role": "user", "content": prompt}]
        return [ord(c) for message in prompt for c in message["role"][0] + message["content"] + "|"]

    def decode(self, tokens):
        return "".join(chr(ord("a") + token % 26) for token in tokens)


def one_device_writes(messages, n, codec):
    agent = DeviceAgent("ref", FakeEngine(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    tokens = list(generate([(agent, WHOLE)], "ref", codec.encode(messages), n, stop=codec.end_tokens))
    return tokens, codec.decode([t for t in tokens if t not in codec.end_tokens])


@contextmanager
def serving(engine=None, codec=None, context=2048, read_in=0, keep=0, **options):
    agent = DeviceAgent("m", engine or FakeEngine(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    line = JobQueue(HelpTheWaiting(), [(agent, WHOLE)], 1, read_in=read_in, keep=keep, **({"keep_least": 1} if keep else {}))
    ids = iter(f"job-{n}" for n in range(1000))
    entry = Entry({"m": Model(line, codec or Chat(), context)}, lambda: next(ids), time.monotonic)
    settings = {"kind": "interactive", "equivalence": "distribution", "max_tokens": 6, "new_seed": lambda: 4242,
                "clock": lambda: 1_700_000_000.0} | options
    server = EntryServer(entry, ["m"], KEY, **settings)
    try:
        yield server, entry, agent
    finally:
        server.close()


def call(server, body=None, *, key=KEY, path="/v1/chat/completions", method="POST"):
    link = http.client.HTTPConnection(*server.address, timeout=10)
    data = None if body is None else json.dumps(body).encode()
    link.request(method, path, data, {"Authorization": "Bearer " + key.decode()})
    response = link.getresponse()
    raw = response.read()
    link.close()
    return response.status, response.getheader("Content-Type"), raw


def test_a_request_is_answered_whole_with_the_text_one_device_writes():
    with serving() as (server, entry, _):
        status, kind, raw = call(server, {"model": "m", "messages": USER, "max_tokens": 9, "temperature": 0})
        body = json.loads(raw)
        tokens, text = one_device_writes(USER, 9, Chat())
        assert status == 200 and kind.startswith("application/json")
        assert body["choices"] == [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "length"}]
        assert body["usage"] == {"prompt_tokens": 7, "completion_tokens": 9, "total_tokens": 16}
        assert body["id"] == "job-0" == entry.records[0].job and body["object"] == "chat.completion"
        assert "seed" not in body  # nothing was drawn


def test_a_conversation_is_read_whole_and_an_answer_that_ends_by_itself_says_so():
    talk = [{"role": "system", "content": "be brief"}, *USER, {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "and then?"}]
    written, _ = one_device_writes(talk, 9, Chat())
    codec = Chat(ends={written[3]})  # the model's fourth token is its end-of-text
    with serving(codec=codec) as (server, entry, _):
        body = json.loads(call(server, {"model": "m", "messages": talk, "max_tokens": 9, "temperature": 0})[2])
        assert body["choices"][0]["finish_reason"] == "stop"
        assert body["choices"][0]["message"]["content"] == codec.decode(written[:3])
        assert body["usage"]["completion_tokens"] == 3 and body["usage"]["prompt_tokens"] == len(codec.encode(talk))


def test_a_stream_gives_the_same_text_in_pieces_and_says_when_it_is_done():
    with serving() as (server, _, _):
        status, kind, raw = call(server, {"model": "m", "messages": USER, "stream": True, "temperature": 0})
        events = [line[6:] for line in raw.decode().split("\n\n") if line.startswith("data: ")]
        assert status == 200 and kind.startswith("text/event-stream") and events[-1] == "[DONE]"
        chunks = [json.loads(event) for event in events[:-1]]
        assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
        assert "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks) == one_device_writes(USER, 6, Chat())[1]
        assert [chunk["choices"][0]["finish_reason"] for chunk in chunks][-1] == "length"
        assert {chunk["id"] for chunk in chunks} == {"job-0"}


def test_a_temperature_an_engine_does_not_sample_with_is_answered_with_its_best_tokens_and_said_so():
    from fjotur.engine import EngineError, NotOffered

    class TakesTheBestOnly(FakeEngine):  # as an engine that does not choose by chance
        def generate(self, ref, job, tokens, max_tokens, sampling=None, *args, **kwargs):
            if sampling is not None and sampling.temperature > 0:
                raise NotOffered("takes the best-scoring token only")
            if job.endswith("-5") or job.endswith("-6"):
                raise EngineError("something inside went wrong")
            yield from super().generate(ref, job, tokens, max_tokens, sampling, *args, **kwargs)

    best = one_device_writes(USER, 6, Chat())[1]
    said = {"temperature_asked": 0.7, "temperature_used": 0, "why": "takes the best-scoring token only"}
    with serving(TakesTheBestOnly()) as (server, _, _):
        status, _, raw = call(server, {"model": "m", "messages": USER, "temperature": 0.7})
        body = json.loads(raw)
        assert status == 200 and body["choices"][0]["message"]["content"] == best
        assert body["sampling"] == said and "seed" not in body  # no seed: nothing was drawn
        status, _, raw = call(server, {"model": "m", "messages": USER, "temperature": 0.7, "stream": True})
        events = [line[6:] for line in raw.decode().split("\n\n") if line.startswith("data: ")]
        assert status == 200 and events[-1] == "[DONE]" and json.loads(events[0])["sampling"] == said
        assert "".join(json.loads(e)["choices"][0]["delta"].get("content", "") for e in events[:-1]) == best
        status, _, raw = call(server, {"model": "m", "messages": USER, "temperature": 0})  # asked as it is done: nothing said
        assert status == 200 and json.loads(raw)["choices"][0]["message"]["content"] == best and "sampling" not in json.loads(raw)
        status, _, raw = call(server, {"model": "m", "messages": USER, "temperature": 0})  # what is nobody's request to change is not told
        assert status == 500 and json.loads(raw)["error"] == {"message": "request job-5 failed", "type": "server_error"}
        _, _, raw = call(server, {"model": "m", "messages": USER, "temperature": 0, "stream": True})
        last = json.loads([line[6:] for line in raw.decode().split("\n\n") if line.startswith("data: ")][-1])
        assert last["error"]["message"] == "request job-6 failed"
        assert last["id"] == "job-6" and "total_tokens" in last["usage"]  # what was used, as a stream that could not go on says it


def test_what_the_request_leaves_out_is_filled_in_the_way_the_server_was_told():
    with serving(kind="batch", max_tokens=4) as (server, entry, _):
        body = json.loads(call(server, {"model": "m", "messages": USER})[2])
        assert body["usage"]["completion_tokens"] == 4
        assert "seed" not in body  # no temperature means 0: the best tokens, nothing drawn
        again = json.loads(call(server, {"model": "m", "messages": USER, "kind": "interactive", "temperature": 1, "seed": 7})[2])
        assert again["seed"] == 7
        assert [(record.kind, record.equivalence) for record in entry.records] == [
            ("batch", "distribution"), ("interactive", "distribution")]


def test_without_the_key_nothing_is_taken():
    with serving() as (server, entry, _):
        assert call(server, {"model": "m", "messages": USER}, key=b"wrong")[0] == 401
        assert call(server, path="/v1/models", method="GET", key=b"")[0] == 401
        assert entry.records == []
        status, _, raw = call(server, path="/v1/models", method="GET")
        assert status == 200 and [m["id"] for m in json.loads(raw)["data"]] == ["m"]


@pytest.mark.parametrize("change, said", [
    ({"n": 2}, "n is not built"),
    ({"tools": [{"type": "function"}]}, "tools is a list of functions"),
    ({"tools": [{"type": "function", "function": {"name": "f"}}]}, "how it calls tools is not read here"),
    ({"tool_choice": "required"}, "tool_choice required needs tools"),
    ({"tool_choice": "sometimes"}, "tool_choice is auto, required"),
    ({"tool_choice": {"type": "function", "function": {"name": "f"}}}, "not among the tools"),
    ({"messages": [{"role": "tool", "content": "x", "tool_call_id": "c1", "extra": 1}]}, "which is not read here"),
    ({"stop": []}, "stop is a string"),
    ({"stop": ["a", "b", "c", "d", "e"]}, "stop is a string"),
    ({"stop": [""]}, "stop is a string"),
    ({"stream_options": {"include_usage": "yes"}}, "stream_options"),
    ({"stream_options": {"continuous_usage_stats": True}}, "stream_options"),
    ({"top_p": 0}, "top_p must be above 0"),
    ({"top_p": 1.5}, "top_p must be above 0"),
    ({"top_k": -2}, "top_k must be"),
    ({"top_k": 2.5}, "top_k must be"),
    ({"presence_penalty": 2.5}, "presence_penalty must be"),
    ({"frequency_penalty": "1"}, "frequency_penalty must be"),
    ({"presence_penalty": 1.5}, "do not draw with top_k, top_p or penalties"),  # the fake engine does not say it does
    ({"temperature": 0.7, "top_k": 20}, "do not draw with top_k, top_p or penalties"),
    ({"surprise": 1}, "fields not known here"),
    ({"model": "other"}, "no model called"),
    ({"messages": []}, "list of messages"),
    ({"messages": [{"role": "assistant", "content": "hi"}]}, "last message must be the user's"),
    ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}, "'image_url' is not read here"),
    ({"messages": [{"role": "user", "content": ["hi"]}]}, "'str' is not read here"),
    ({"messages": [{"role": "assistant", "content": "a", "refusal": "no"}, {"role": "user", "content": "hi"}]}, "refusal"),
    ({"messages": [{"role": "robot", "content": "hi"}]}, "unknown role"),
    ({"temperature": -1}, "temperature"),
    ({"max_tokens": 0}, "at least 1"),
    ({"max_tokens": 5, "max_completion_tokens": 5}, "not both"),
    ({"kind": "urgent"}, "unknown kind"),
    ({"kind": "training"}, "training is not built"),
    ({"stream": "yes"}, "stream must be"),
])
def test_what_is_not_built_is_refused_not_ignored(change, said):
    with serving() as (server, entry, agent):
        status, _, raw = call(server, {"model": "m", "messages": USER} | change)
        assert status == 400 and said in json.loads(raw)["error"]["message"]
        assert entry.records == [] and not agent.live()["running"]


def test_what_openais_clients_send_is_read_as_the_same_conversation_said_plainly():
    """A text in parts, the newer name of the system's role, an answer sent back as the library held it, and an empty
    list of tools: each is the plain conversation."""
    plain = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi there"},
             {"role": "assistant", "content": "yes"}, {"role": "user", "content": "go on"}]
    sent = [{"role": "developer", "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": "hi "}, {"type": "text", "text": "there"}]},
            {"role": "assistant", "content": "yes", "refusal": None, "annotations": [], "audio": None, "function_call": None,
             "tool_calls": None, "reasoning_content": None},
            {"role": "user", "content": "go on"}]
    seen = []

    class Seen(Chat):
        def encode(self, prompt, **asked):
            seen.append(([dict(m) for m in prompt], asked))
            return super().encode(prompt)

    with serving(codec=Seen()) as (server, _, _):
        assert call(server, {"model": "m", "messages": plain})[0] == 200
        status, _, raw = call(server, {"model": "m", "messages": sent, "tools": []})
        assert status == 200, raw
        assert seen[1] == seen[0] == (plain, {})
        status, _, raw = call(server, {"requests": [{"model": "m", "messages": sent, "tools": []}]}, path="/v1/fjotur/count")
        assert status == 200 and "prompt_tokens" in json.loads(raw)["counts"][0]


def test_a_fault_of_ours_is_said_as_one_and_not_a_connection_that_ends_with_nothing_said(capsys):
    class Breaks(Chat):
        def encode(self, prompt, **asked):
            raise AttributeError("'list' object has no attribute 'items'")

    with serving(codec=Breaks()) as (server, _, _):
        for more in ({}, {"stream": True}):
            status, _, raw = call(server, {"model": "m", "messages": USER, **more})
            assert status == 500 and json.loads(raw)["error"]["type"] == "server_error"
            assert "items" not in json.loads(raw)["error"]["message"]  # what went wrong is for the front's log
        assert call(server, method="GET", path="/v1/models")[0] == 200  # and the next is answered
    assert "AttributeError" in capsys.readouterr().out


def test_a_body_that_is_not_a_request_and_a_path_that_is_not_served():
    with serving() as (server, _, _):
        link = http.client.HTTPConnection(*server.address, timeout=10)
        link.request("POST", "/v1/chat/completions", b"not json", {"Authorization": "Bearer " + KEY.decode()})
        assert link.getresponse().status == 400
        link.close()
        assert call(server, {"model": "m"}, path="/v1/completions")[0] == 404


def test_a_caller_that_goes_away_mid_stream_stops_the_job_and_frees_the_seat():
    main = Stepped()
    with serving(main, max_tokens=5000) as (server, entry, agent):
        link = http.client.HTTPConnection(*server.address, timeout=10)
        link.request("POST", "/v1/chat/completions", json.dumps({"model": "m", "messages": USER, "stream": True,
                                                                  "temperature": 0}).encode(),
                     {"Authorization": "Bearer " + KEY.decode()})
        main.let(2)
        response = link.getresponse()
        seen = b""
        while seen.count(b"data: ") < 2:  # the opening event and one piece of text
            seen += response.read1(1024)
        link.close()
        response.close()
        # The server learns of it when a write fails, which may take several. Each pass the
        # device is let do gives it one more piece to send; the answer is far longer than that.
        for _ in range(1000):
            if entry.records and not agent.live()["running"]:
                break
            main.let(1)
            time.sleep(0.005)
        assert [record.outcome for record in entry.records] == ["abandoned"]
        live = agent.live()
        assert not live["running"] and not live["job_memory_bytes"].get(WHOLE)
        # The seat is free: the next request is answered.
        main.let(100)
        assert call(server, {"model": "m", "messages": USER, "max_tokens": 3, "temperature": 0})[0] == 200


def test_it_listens_on_the_loopback_address_and_needs_a_key():
    entry = Entry({}, lambda: "job", time.monotonic)
    settings = {"kind": "interactive", "equivalence": "distribution", "max_tokens": 6, "new_seed": lambda: 1,
                "clock": time.time}
    with pytest.raises(ValueError, match="without a key"):
        EntryServer(entry, [], b"", **settings)
    with pytest.raises(ValueError, match="not a loopback address"):
        EntryServer(entry, [], KEY, bind="0.0.0.0", **settings)


def test_a_line_that_can_take_no_more_work_is_said_so_not_left_unanswered():
    from fjotur.jobs import LineLost

    class Lost:
        def submit(self, *args, **kwargs):
            raise LineLost("the main line has no usable seat left")

    entry = Entry({"m": Model(Lost(), Chat(), 2048)}, lambda: "job", time.monotonic)
    server = EntryServer(entry, ["m"], KEY, kind="interactive", equivalence="distribution", max_tokens=6,
                         new_seed=lambda: 1, clock=time.time)
    try:
        status, _, raw = call(server, {"model": "m", "messages": USER})
        assert status == 503 and "cannot take work" in json.loads(raw)["error"]["message"]
    finally:
        server.close()


def test_a_line_whose_seats_are_taken_for_too_long_says_when_to_come_back():
    from fjotur.jobs import Busy

    class Full:
        def submit(self, *args, **kwargs):
            raise Busy("every seat of m is taken, and the wait for one is reckoned at 300 s", retry_after=300)

    entry = Entry({"m": Model(Full(), Chat(), 2048)}, lambda: "job", time.monotonic)
    server = EntryServer(entry, ["m"], KEY, kind="interactive", equivalence="distribution", max_tokens=6,
                         new_seed=lambda: 1, clock=time.time)
    try:
        link = http.client.HTTPConnection(*server.address, timeout=10)
        link.request("POST", "/v1/chat/completions", json.dumps({"model": "m", "messages": USER}).encode(),
                     {"Authorization": "Bearer " + KEY.decode()})
        response = link.getresponse()
        error = json.loads(response.read())["error"]
        link.close()
        assert response.status == 503 and response.getheader("Retry-After") == "300"
        assert error["code"] == "busy" and "300 s" in error["message"]
    finally:
        server.close()


def test_a_refusal_closes_the_connection_so_an_unread_body_is_never_taken_for_a_request():
    with serving() as (server, entry, _):
        link = http.client.HTTPConnection(*server.address, timeout=10)
        body = json.dumps({"model": "m", "messages": USER}).encode()
        link.request("POST", "/v1/chat/completions", body, {"Authorization": "Bearer wrong"})
        response = link.getresponse()
        assert response.status == 401 and response.getheader("Connection") == "close"
        response.read()
        link.close()
        assert entry.records == []


def test_a_seed_too_large_to_be_carried_is_refused_with_a_reason_and_the_largest_is_taken():
    with serving(max_tokens=4) as (server, _, __):
        status, _, raw = call(server, {"model": "m", "messages": USER, "temperature": 0.7, "seed": 2**53})
        assert status == 400 and "below 2**53" in json.loads(raw)["error"]["message"]
        status, _, raw = call(server, {"model": "m", "messages": USER, "temperature": 0.7, "seed": 2**53 - 1})
        assert status == 200 and json.loads(raw)["seed"] == 2**53 - 1


# -- encrypted

def certificate(folder):
    """A certificate for 127.0.0.1 that only this test trusts."""
    import shutil
    import subprocess

    if shutil.which("openssl") is None:
        pytest.skip("no openssl to make a certificate with")
    cert, key = folder / "cert.pem", folder / "key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes", "-days", "1",
                    "-subj", "/CN=127.0.0.1", "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", str(key), "-out", str(cert)],
                   check=True, capture_output=True)
    return cert, key


def test_with_a_certificate_the_entry_is_https_and_plain_http_gets_nothing(tmp_path):
    import http.client
    import socket
    import ssl

    cert, key = certificate(tmp_path)
    ours = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ours.load_cert_chain(cert, key)
    with serving(tls=ours) as (server, _, __):
        trusting = ssl.create_default_context(cafile=str(cert))
        link = http.client.HTTPSConnection("127.0.0.1", server.address[1], context=trusting, timeout=10)
        link.request("POST", "/v1/chat/completions", json.dumps({"model": "m", "messages": USER, "temperature": 0}),
                     {"Authorization": "Bearer " + KEY.decode(), "Content-Type": "application/json"})
        answer = link.getresponse()
        assert answer.status == 200 and json.loads(answer.read())["choices"][0]["message"]["content"] == one_device_writes(USER, 6, Chat())[1]
        link.close()
        # one that does not trust the certificate does not get as far as sending its key
        wary = http.client.HTTPSConnection("127.0.0.1", server.address[1], context=ssl.create_default_context(), timeout=10)
        with pytest.raises(ssl.SSLError):
            wary.request("GET", "/v1/models", headers={"Authorization": "Bearer " + KEY.decode()})
        # plain HTTP is not answered, and does not keep the next one out
        plain = socket.create_connection(("127.0.0.1", server.address[1]), timeout=5)
        plain.sendall(b"GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n")
        try:
            assert b"200" not in plain.recv(4096)
        except ConnectionError:
            pass  # hung up on: that is not being answered too
        plain.close()
        silent = socket.create_connection(("127.0.0.1", server.address[1]), timeout=5)  # comes and says nothing
        again = http.client.HTTPSConnection("127.0.0.1", server.address[1], context=trusting, timeout=10)
        again.request("GET", "/v1/models", headers={"Authorization": "Bearer " + KEY.decode()})
        assert again.getresponse().status == 200
        again.close()
        silent.close()


def test_the_entry_does_not_listen_beyond_this_machine_unencrypted():
    agent = DeviceAgent("m", FakeEngine(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    entry = Entry({"m": Model(JobQueue(HelpTheWaiting(), [(agent, WHOLE)], 1), Chat(), 2048)}, lambda: "job", time.monotonic)
    settings = {"kind": "interactive", "equivalence": "distribution", "max_tokens": 6, "new_seed": lambda: 1, "clock": time.time}
    with pytest.raises(ValueError, match="say so explicitly"):
        EntryServer(entry, ["m"], KEY, bind="0.0.0.0", **settings)
    with pytest.raises(ValueError, match="unencrypted"):
        EntryServer(entry, ["m"], KEY, bind="0.0.0.0", allow_non_loopback=True, **settings)


def test_many_who_ask_at_the_same_moment_are_all_answered():
    """Connections that arrive together wait their turn to be taken; none is turned away for arriving in a crowd."""
    import threading

    with serving() as (server, _, _):
        together, answers = threading.Barrier(48), []

        def ask():
            together.wait()
            try:
                answers.append(call(server, {"model": "m", "messages": USER, "max_tokens": 2, "temperature": 0})[0])
            except OSError as error:
                answers.append(type(error).__name__)

        crowd = [threading.Thread(target=ask) for _ in range(48)]
        for one in crowd:
            one.start()
        for one in crowd:
            one.join(timeout=30)
        assert answers == [200] * 48, sorted(map(str, answers))


class CutShort(FakeEngine):
    """Every device of the model goes (paused by its owner) three tokens in; at once for a job whose id ends "-2"."""

    def generate(self, ref, job, tokens, max_tokens, sampling=None, *args, **kwargs):
        from fjotur.front import Interrupted

        for n, token in enumerate(super().generate(ref, job, tokens, max_tokens, sampling, *args, **kwargs)):
            if n == 3 or job.endswith("-2"):
                raise Interrupted("no device that serves this model is here", {"mini": "the owner paused it"})
            yield token


CUT_SHORT = {"why": "no device that serves this model is here", "held": {"mini": "the owner paused it"}, "held_for": {}}


def test_an_answer_that_cannot_go_on_is_an_error_that_says_why_and_carries_what_was_written():
    with serving(CutShort()) as (server, _, _):
        status, _, raw = call(server, {"model": "m", "messages": USER, "temperature": 0})
        body = json.loads(raw)
        assert status == 503 and body["error"]["code"] == "interrupted" and body["interrupted"] == CUT_SHORT
        assert body["written"]["content"] == one_device_writes(USER, 3, Chat())[1] and "choices" not in body
        assert body["usage"]["completion_tokens"] == 3 and body["model"] == "m"
        status, _, raw = call(server, {"model": "m", "messages": USER, "temperature": 0, "stream": True})
        events = [line[6:] for line in raw.decode().split("\n\n") if line.startswith("data: ")]
        # no "[DONE]", and no piece that says the answer finished: a client cannot take half an answer for a whole one
        assert "[DONE]" not in events
        assert not any((json.loads(e).get("choices") or [{}])[0].get("finish_reason") for e in events)
        last = json.loads(events[-1])
        assert last["error"]["code"] == "interrupted" and last["interrupted"] == CUT_SHORT and last["usage"]["completion_tokens"] == 3
        written = "".join((json.loads(e).get("choices") or [{}])[0].get("delta", {}).get("content") or "" for e in events[:-1])
        assert written == one_device_writes(USER, 3, Chat())[1]
        status, _, raw = call(server, {"model": "m", "messages": USER, "temperature": 0})  # nothing written yet: the same, with none
        body = json.loads(raw)
        assert status == 503 and body["interrupted"] == CUT_SHORT and "written" not in body


def test_a_prompt_longer_than_the_context_is_refused_with_both_numbers_and_a_long_answer_is_cut_where_it_ends():
    with serving(context=7) as (server, entry, agent):  # USER is 7 tokens
        status, _, raw = call(server, {"model": "m", "messages": USER})
        assert status == 400 and "the prompt is 7 tokens; 'm' is served here for at most 7" in json.loads(raw)["error"]["message"]
        assert json.loads(raw)["error"]["code"] == "context_length_exceeded"  # what a client compacts its conversation on
        assert entry.records == [] and not agent.live()["running"]
    with serving(context=9) as (server, entry, _):
        status, _, raw = call(server, {"model": "m", "messages": USER, "max_tokens": 50, "temperature": 0})
        body = json.loads(raw)
        assert status == 200 and body["choices"][0]["finish_reason"] == "length" and body["usage"]["completion_tokens"] == 2


class Thinker(Chat):
    """A model that thinks before it answers, as the Qwen3 templates have it: the prompt opens the thinking (``OPEN``),
    unless the thinking is turned off, when the prompt closes it again at once. ``close`` is the token that ends the
    thinking when the model writes it."""

    OPEN = 2000

    def __init__(self, close, thinking="optional"):
        from fjotur.thinking import ThinkTags

        super().__init__()
        self.tags, self.thinking, self.asked = ThinkTags(self.OPEN, close, lambda token: False), thinking, []
        self.efforts, self.hard = (), []

    def encode(self, prompt, thinking=None, effort=None):
        self.asked.append(thinking)
        self.hard.append(effort)
        return [*super().encode(prompt), self.OPEN, *([self.tags.closes] if thinking is False else [])]

    def sorting(self, prompt):
        return self.tags.sorting(prompt)

    def decode(self, tokens):
        assert not set(tokens) & {self.OPEN}, "a mark is never decoded as text"
        return super().decode(tokens)


def thought_and_answer(n=9, after=3):
    """What one device writes for USER read with the thinking open, and a codec for which its token number ``after``
    (from 0) closes the thinking."""
    agent = DeviceAgent("ref", FakeEngine(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    prompt = [*Chat().encode(USER), Thinker.OPEN]
    written = list(generate([(agent, WHOLE)], "ref", prompt, n))
    assert written[after] not in written[:after]
    return written, Thinker(close=written[after])


def test_a_model_that_thinks_gives_its_thinking_apart_from_its_answer_whole_and_in_a_stream():
    written, codec = thought_and_answer()
    thought, answer = Chat().decode(written[:3]), Chat().decode(written[4:])
    with serving(codec=codec) as (server, _, _):
        body = json.loads(call(server, {"model": "m", "messages": USER, "max_tokens": 9, "temperature": 0})[2])
        assert body["choices"][0]["message"] == {"role": "assistant", "content": answer, "reasoning_content": thought}
        assert body["usage"]["completion_tokens"] == 9  # the thinking and its mark are written tokens too
        assert body["usage"]["completion_tokens_details"] == {"reasoning_tokens": 3}  # and of them, the thinking
        history = [*USER, {"role": "assistant", "content": answer, "reasoning_content": thought}, *USER]
        assert call(server, {"model": "m", "messages": history, "max_tokens": 2})[0] == 200  # given back as it was given
        status, _, raw = call(server, {"model": "m", "messages": [*USER, {"role": "assistant", "content": "x",
                                                                          "reasoning_content": 3}, *USER]})
        assert status == 400 and "reasoning_content" in json.loads(raw)["error"]["message"]
        _, _, raw = call(server, {"model": "m", "messages": USER, "max_tokens": 9, "temperature": 0, "stream": True})
        deltas = [json.loads(line[6:])["choices"][0]["delta"] for line in raw.decode().split("\n\n")
                  if line.startswith("data: ") and line != "data: [DONE]"]
        assert "".join(d.get("reasoning_content", "") for d in deltas) == thought
        assert "".join(d.get("content", "") for d in deltas) == answer
        first_answer = next(i for i, d in enumerate(deltas) if d.get("content"))
        assert all("reasoning_content" not in d for d in deltas[first_answer:])  # all of the thinking comes first


def test_how_hard_to_think_is_asked_only_of_a_model_that_takes_the_word():
    written, codec = thought_and_answer()
    codec.efforts = ("low", "high")
    ask = {"model": "m", "messages": USER, "max_tokens": 4, "temperature": 0}
    with serving(codec=codec) as (server, _, _):
        assert call(server, ask)[0] == 200 and codec.hard[-1] is None
        assert call(server, {**ask, "reasoning_effort": "low"})[0] == 200 and codec.hard[-1] == "low"
        for bad, said in (("max", "low, high"), (3, "a word")):
            status, _, raw = call(server, {**ask, "reasoning_effort": bad})
            assert status == 400 and said in json.loads(raw)["error"]["message"]
    with serving(codec=Thinker(close=written[3])) as (server, _, _):
        status, _, raw = call(server, {**ask, "reasoning_effort": "low"})
        assert status == 400 and "without reasoning_effort" in json.loads(raw)["error"]["message"]


def test_the_thinking_is_turned_off_only_where_the_model_can_and_the_field_carries_nothing_else():
    written, codec = thought_and_answer()
    with serving(codec=codec) as (server, _, _):
        ask = {"model": "m", "messages": USER, "max_tokens": 4, "temperature": 0}
        body = json.loads(call(server, {**ask, "chat_template_kwargs": {"enable_thinking": False}})[2])
        assert "reasoning_content" not in body["choices"][0]["message"] and codec.asked[-1] is False
        call(server, ask)
        assert codec.asked[-1] is None  # not asked: the model's own default
        for bad in ({"enable_thinking": "no"}, {"enable_thinking": False, "add_generation_prompt": False}, ["enable_thinking"]):
            status, _, raw = call(server, {**ask, "chat_template_kwargs": bad})
            assert status == 400 and "enable_thinking" in json.loads(raw)["error"]["message"]
    always = Thinker(close=written[3], thinking="always")
    with serving(codec=always) as (server, _, _):
        status, _, raw = call(server, {**ask, "chat_template_kwargs": {"enable_thinking": False}})
        assert status == 400 and "cannot be turned off" in json.loads(raw)["error"]["message"]
        assert call(server, {**ask, "chat_template_kwargs": {"enable_thinking": True}})[0] == 200
        assert always.asked[-1] is None  # nothing to ask of its template: it thinks anyway
    with serving() as (server, _, _):  # a model that does not think: not thinking is what it does; thinking is refused
        assert call(server, {**ask, "chat_template_kwargs": {"enable_thinking": False}})[0] == 200
        status, _, raw = call(server, {**ask, "chat_template_kwargs": {"enable_thinking": True}})
        assert status == 400 and "does not think" in json.loads(raw)["error"]["message"]


def test_a_long_prompt_read_in_pieces_is_followed_in_the_stream_before_the_answer_and_the_answer_is_the_same():
    talk = [{"role": "user", "content": "a prompt of some length"}]  # 25 positions: read 8 at a time, three pieces first
    with serving() as (server, _, _):
        whole = json.loads(call(server, {"model": "m", "messages": talk, "temperature": 0})[2])["choices"][0]["message"]
    with serving(read_in=8) as (server, _, _):
        assert json.loads(call(server, {"model": "m", "messages": talk, "temperature": 0})[2])["choices"][0]["message"] == whole
        _, _, raw = call(server, {"model": "m", "messages": talk, "temperature": 0, "stream": True})
        chunks = [json.loads(line[6:]) for line in raw.decode().split("\n\n") if line.startswith("data: ") and line != "data: [DONE]"]
        readings = [chunk["reading"] for chunk in chunks if "reading" in chunk]
        assert readings == [{"done": 8, "total": 25}, {"done": 16, "total": 25}, {"done": 24, "total": 25}]
        assert all(chunk["choices"] == [] and chunk["object"] == "chat.completion.chunk" for chunk in chunks if "reading" in chunk)
        last_reading = max(i for i, chunk in enumerate(chunks) if "reading" in chunk)
        # Nothing with choices before the prompt is read, not even the role: that is what timing tools take for the first token.
        assert all(not chunk["choices"] for chunk in chunks[:last_reading + 1])
        assert chunks[last_reading + 1]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
        assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]) == whole["content"]


def test_a_device_that_will_not_sample_says_so_before_a_prompt_in_pieces_is_followed_so_its_best_tokens_are_given():
    from fjotur.engine import NotOffered

    class TakesTheBestOnly(FakeEngine):  # refuses a choice by chance at any pass, as an old phone app does
        def run(self, ref, job, **kwargs):
            if kwargs.get("sampling") is not None and kwargs["sampling"].temperature > 0:
                raise NotOffered("takes the best-scoring token only")
            return super().run(ref, job, **kwargs)

        def generate(self, ref, job, tokens, max_tokens, sampling=None, *args, **kwargs):
            if sampling is not None and sampling.temperature > 0:
                raise NotOffered("takes the best-scoring token only")
            yield from super().generate(ref, job, tokens, max_tokens, sampling, *args, **kwargs)

    talk = [{"role": "user", "content": "a prompt of some length"}]
    with serving(read_in=8) as (server, _, _):
        best = json.loads(call(server, {"model": "m", "messages": talk, "temperature": 0})[2])["choices"][0]["message"]["content"]
    with serving(TakesTheBestOnly(), read_in=8) as (server, _, _):
        _, _, raw = call(server, {"model": "m", "messages": talk, "temperature": 0.7, "stream": True})
        chunks = [json.loads(line[6:]) for line in raw.decode().split("\n\n") if line.startswith("data: ") and line != "data: [DONE]"]
        assert chunks[0]["sampling"]["temperature_used"] == 0 and sum("reading" in chunk for chunk in chunks) == 3
        assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]) == best


def test_how_much_of_a_batch_is_behind_a_request_is_taken_for_batch_work_only():
    with serving() as (server, _, _):
        ask = {"model": "m", "messages": USER, "max_tokens": 3, "temperature": 0}
        assert call(server, {**ask, "kind": "batch", "behind": 120})[0] == 200
        for bad in (-1, 1.5, True, "9"):
            status, _, raw = call(server, {**ask, "kind": "batch", "behind": bad})
            assert status == 400 and "behind" in json.loads(raw)["error"]["message"]
        status, _, raw = call(server, {**ask, "behind": 5})  # interactive: it is never given to a slower device
        assert status == 400 and "batch work only" in json.loads(raw)["error"]["message"]


def test_prompts_are_counted_as_the_model_reads_them_without_computing_anything():
    written, codec = thought_and_answer()
    with serving(codec=codec, context=40) as (server, entry, _):
        talk = [{"role": "user", "content": "hello"}]
        status, _, raw = call(server, {"requests": [{"model": "m", "messages": talk},
                                                    {"model": "m", "messages": talk, "chat_template_kwargs": {"enable_thinking": False}},
                                                    {"model": "nope", "messages": talk}]}, path="/v1/fjotur/count")
        counts = json.loads(raw)["counts"]
        assert status == 200 and counts[0] == {"prompt_tokens": len(codec.encode(talk)), "context": 40}
        assert counts[1]["prompt_tokens"] == counts[0]["prompt_tokens"] + 1  # the thinking closed at once: one mark more
        assert "nope" in counts[2]["error"] and entry.records == []  # nothing was run
        for bad in ({}, {"requests": []}, {"requests": [{"model": "m"}]}):
            assert call(server, bad, path="/v1/fjotur/count")[0] == 400
        assert call(server, {"requests": []}, path="/v1/fjotur/count", key=b"wrong")[0] == 401


def test_a_prompt_with_tools_is_counted_with_them_as_its_completion_would_be_read():
    class Longer(Scripted):  # each tool written into the prompt takes ten positions
        def encode(self, prompt, tools=None):
            return super().encode(prompt, tools) + [0] * (10 * len(tools or ()))

    with serving(codec=Longer("ok"), context=4096) as (server, entry, _):
        talk = [{"role": "user", "content": "hello"}]
        alone = {"model": "m", "messages": talk}
        status, _, raw = call(server, {"requests": [alone, {**alone, "tools": WEATHER},
                                                    {**alone, "tools": WEATHER, "tool_choice": "none"},
                                                    {**alone, "tools": [{"type": "function"}]}]}, path="/v1/fjotur/count")
        counts = json.loads(raw)["counts"]
        assert status == 200 and counts[1]["prompt_tokens"] == counts[0]["prompt_tokens"] + 10
        assert counts[2] == counts[0]  # not told of them, as a completion with tool_choice none is not
        assert "tools is a list of functions" in counts[3]["error"] and entry.records == []
        status, _, raw = call(server, {**alone, "tools": WEATHER, "max_tokens": 2, "stream": False})
        assert json.loads(raw)["usage"]["prompt_tokens"] == counts[1]["prompt_tokens"]  # what the completion read


def test_the_batch_apis_paths_are_handed_on_after_the_key_is_checked_and_are_not_here_without_a_keeper():
    handed = []

    def batches(method, path, kind, body):
        handed.append((method, path, kind, body))
        return 201, "application/jsonl", b'{"ok": true}\n'

    with serving(batches=batches) as (server, _, _):
        link = http.client.HTTPConnection(*server.address, timeout=10)
        link.request("POST", "/v1/files?x=1", b"--b\r\n", {"Authorization": "Bearer " + KEY.decode(), "Content-Type": "multipart/form-data; boundary=b"})
        answer = link.getresponse()
        assert (answer.status, answer.getheader("Content-Type"), answer.read()) == (201, "application/jsonl", b'{"ok": true}\n')
        link.close()
        assert call(server, None, path="/v1/batches/batch_1", method="GET")[0] == 201
        assert call(server, None, path="/v1/files/file-1", method="DELETE")[0] == 201
        assert [(m, p) for m, p, _, _ in handed] == [("POST", "/v1/files?x=1"), ("GET", "/v1/batches/batch_1"), ("DELETE", "/v1/files/file-1")]
        assert call(server, None, path="/v1/batches", method="GET", key=b"wrong")[0] == 401 and len(handed) == 3
        assert call(server, None, path="/v1/models", method="DELETE")[0] == 404
    with serving() as (server, _, _):
        assert call(server, None, path="/v1/batches", method="GET")[0] == 404


def test_a_request_may_say_which_machines_its_content_may_go_to_and_waits_while_the_line_goes_elsewhere():
    with serving() as (server, _, _):
        ask = {"model": "m", "messages": USER, "max_tokens": 3, "temperature": 0}
        assert call(server, {**ask, "machines": ["m"]})[0] == 200  # the line's one device is the machine "m"
        status, _, raw = call(server, {**ask, "machines": ["pc"]})
        said = json.loads(raw)["error"]
        assert status == 503 and said["code"] == "outside" and "beyond where this work may go" in said["message"]
        for bad in ([], "pc", [""], [3]):
            assert call(server, {**ask, "machines": bad})[0] == 400


def test_an_answer_ends_at_the_first_stop_string_whole_and_in_a_stream_and_the_string_is_not_given():
    _, text = one_device_writes(USER, 9, Chat())
    stop = text[4:6]
    cut = text.find(stop)
    with serving() as (server, entry, agent):
        body = json.loads(call(server, {"model": "m", "messages": USER, "max_tokens": 9, "temperature": 0,
                                        "stop": ["never", stop]})[2])
        assert body["choices"][0]["message"]["content"] == text[:cut] and body["choices"][0]["finish_reason"] == "stop"
        raw = call(server, {"model": "m", "messages": USER, "max_tokens": 9, "temperature": 0, "stop": stop, "stream": True})[2]
        chunks = [json.loads(line[6:]) for line in raw.decode().split("\n\n") if line.startswith("data: {")]
        assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]) == text[:cut]
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        for _ in range(500):  # the answer ends at the stop string; the device's work ends on its own thread after it
            if not agent.live()["running"]:
                break
            time.sleep(0.01)
        assert not agent.live()["running"]  # nothing is left running here once the answer has ended
    with serving() as (server, entry, agent):  # a stop string never written: the whole answer, cut at max_tokens
        body = json.loads(call(server, {"model": "m", "messages": USER, "max_tokens": 9, "temperature": 0, "stop": "~~"})[2])
        assert body["choices"][0]["message"]["content"] == text and body["choices"][0]["finish_reason"] == "length"


def test_a_device_is_stopped_at_the_stop_string_and_does_not_write_on_to_the_most_it_was_asked_for():
    """The answer ending at a stop string ends the device's writing too. A device that writes faster than its
    tokens are read could have written them all by then, which shows nothing: this one waits before every token
    past the one the string ends in, until the answer is out. Its work then ends as stopped, short of the most."""
    written, text = one_device_writes(USER, 9, Chat())
    stop = text[4:6]
    enough = next(n for n in range(1, len(written) + 1) if stop in Chat().decode(written[:n]))
    assert enough < len(written) - 1
    answered = threading.Event()

    class WaitsPastTheString(FakeEngine):
        def generate(self, *given, **said):
            for n, token in enumerate(super().generate(*given, **said)):
                if n >= enough:
                    answered.wait(10)
                yield token

    with serving(engine=WaitsPastTheString()) as (server, entry, agent):
        body = json.loads(call(server, {"model": "m", "messages": USER, "max_tokens": 9, "temperature": 0, "stop": stop})[2])
        assert body["choices"][0]["message"]["content"] == text[:text.find(stop)] and body["choices"][0]["finish_reason"] == "stop"
        # (the writing is ended by the thread that answers, before it answers: by now the device's work has ended
        # or is marked to end after the token it is on, so letting the engine go on decides nothing)
        with agent._lock:
            assert agent.settled or all(work.cancelled for work in agent._working.values())
        answered.set()
        for _ in range(1000):  # (the device's work ends on its own thread)
            if agent.settled and not agent.live()["running"]:
                break
            time.sleep(0.01)
        (work,) = agent.settled
        assert (work.outcome, work.kind) == ("cancelled", "generate") and enough <= work.tokens < 9


def test_each_piece_of_a_stream_says_how_many_tokens_are_written_so_far():
    """The tokens the device has written so far, the thinking among them: never fewer than the pieces sent, and all
    of them by the last. (A piece may hold several, held back at a possible stop string; here the fake device has
    written them all before the first piece goes.)"""
    _, text = one_device_writes(USER, 9, Chat())
    with serving() as (server, _, _):
        for stop in ([], [text[4:6] + "~"]):
            raw = call(server, {"model": "m", "messages": USER, "max_tokens": 9, "temperature": 0, "stream": True,
                                **({"stop": stop} if stop else {})})[2]
            chunks = [json.loads(line[6:]) for line in raw.decode().split("\n\n") if line.startswith("data: {")]
            counts = [c["written_tokens"] for c in chunks if c["choices"] and c["choices"][0]["delta"].get("content")]
            assert counts == sorted(counts) and counts[-1] == 9
            assert all(count >= sent for sent, count in enumerate(counts, 1))


def test_usage_comes_in_a_chunk_of_its_own_after_the_last_piece_when_asked():
    with serving() as (server, _, _):
        raw = call(server, {"model": "m", "messages": USER, "stream": True, "temperature": 0,
                            "stream_options": {"include_usage": True}})[2]
        chunks = [json.loads(line[6:]) for line in raw.decode().split("\n\n") if line.startswith("data: {")]
        assert chunks[-1]["choices"] == [] and chunks[-1]["usage"] == {"prompt_tokens": 7, "completion_tokens": 6, "total_tokens": 13}
        assert all("usage" not in c for c in chunks[:-1]) and chunks[-2]["choices"][0]["finish_reason"] == "length"


class Scripted(Chat):
    """The answer is ``script``, a character a token, whatever the tokens; it calls tools the Qwen way."""

    def __init__(self, script):
        super().__init__()
        from fjotur.tool_calls import ToolCallTags

        self.script, self.calls = script, ToolCallTags()

    def encode(self, prompt, tools=None):
        self.tools = tools
        return super().encode([{"role": m["role"], "content": m.get("content") or ""} for m in prompt]
                              if not isinstance(prompt, str) else prompt)

    def decode(self, tokens):
        return self.script[:len(tokens)]


WEATHER = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]


def test_a_call_to_a_tool_comes_back_as_tool_calls_whole_and_in_a_stream_and_the_answer_to_it_is_read():
    script = 'Let me look. <tool_call>\n{"name": "get_weather", "arguments": {"city": "Taipei"}}\n</tool_call>'
    codec = Scripted(script)
    with serving(codec=codec, max_tokens=len(script)) as (server, entry, agent):
        body = json.loads(call(server, {"model": "m", "messages": USER, "tools": WEATHER})[2])
        [choice] = body["choices"]
        assert choice["finish_reason"] == "tool_calls" and choice["message"]["content"] == "Let me look. "
        [made] = choice["message"]["tool_calls"]
        assert made["type"] == "function" and made["id"].startswith("call_")
        assert made["function"] == {"name": "get_weather", "arguments": '{"city": "Taipei"}'}
        assert codec.tools == WEATHER  # given to the template
        raw = call(server, {"model": "m", "messages": USER, "tools": WEATHER, "stream": True})[2]
        chunks = [json.loads(line[6:]) for line in raw.decode().split("\n\n") if line.startswith("data: {")]
        said = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
        calls = [d for c in chunks if c["choices"] for d in c["choices"][0]["delta"].get("tool_calls", [])]
        assert said == "Let me look. " and calls[0]["index"] == 0 and calls[0]["function"]["name"] == "get_weather"
        assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
        talk = [*USER, {"role": "assistant", "content": None, "tool_calls": [made]},
                {"role": "tool", "tool_call_id": made["id"], "content": '{"temp": 20}'}]
        status, _, raw = call(server, {"model": "m", "messages": talk, "tools": WEATHER})
        assert status == 200, raw  # a conversation that goes on after the call is taken


def test_calls_that_cannot_be_read_are_given_as_the_text_they_were_and_tool_choice_none_gives_no_tools():
    script = "Sure <tool_call>not json</tool_call>"
    codec = Scripted(script)
    with serving(codec=codec, max_tokens=len(script)) as (server, entry, agent):
        body = json.loads(call(server, {"model": "m", "messages": USER, "tools": WEATHER})[2])
        assert body["choices"][0]["message"]["content"] == script and "tool_calls" not in body["choices"][0]["message"]
        call(server, {"model": "m", "messages": USER, "tools": WEATHER, "tool_choice": "none"})
        assert codec.tools is None


class Narrowed(FakeEngine):
    """Says it draws with top_k, top_p and penalties, and keeps what it was asked to draw with."""

    draws_narrowed = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.asked = []

    def generate(self, ref, job, tokens, max_tokens, sampling=None, *args, **kwargs):
        self.asked.append(sampling)
        yield from super().generate(ref, job, tokens, max_tokens, sampling, *args, **kwargs)


def test_what_a_draw_is_asked_beyond_a_temperature_is_taken_in_whole_numbers_and_counted_from_the_answer():
    from fjotur.contract import Sampling

    engine = Narrowed()
    with serving(engine) as (server, entry, _):
        status, _, _ = call(server, {"model": "m", "messages": USER, "temperature": 1.0, "seed": 7, "top_k": 20,
                                     "top_p": 0.95, "presence_penalty": 1.5, "frequency_penalty": -0.25})
        assert status == 200
        prompt = entry.records[-1].prompt_tokens
        assert engine.asked[-1] == Sampling(1.0, 7, top_k=20, top_p=62259, presence=6144, frequency=-1024,
                                            counted_from=prompt)
        # What changes nothing is left out: the draw is the one asked with a temperature alone.
        status, _, _ = call(server, {"model": "m", "messages": USER, "temperature": 0.7, "seed": 7, "top_k": -1,
                                     "top_p": 1, "presence_penalty": 0, "frequency_penalty": 0.0})
        assert status == 200 and engine.asked[-1] == Sampling(0.7, 7)
        # With no temperature the best is taken: top_k and top_p change nothing, a penalty still does.
        status, _, _ = call(server, {"model": "m", "messages": USER, "top_k": 5, "top_p": 0.5, "presence_penalty": 1})
        assert status == 200 and engine.asked[-1] == Sampling(presence=4096, counted_from=prompt)


def test_a_draw_a_device_will_not_make_is_refused_not_made_without_what_was_asked():
    from fjotur.engine import NotOffered

    class SaysButWillNot(Narrowed):
        def generate(self, ref, job, tokens, max_tokens, sampling=None, *args, **kwargs):
            if sampling is not None and sampling.narrowed:
                raise NotOffered("draws with a temperature only")
            yield from super().generate(ref, job, tokens, max_tokens, sampling, *args, **kwargs)

    with serving(SaysButWillNot()) as (server, _, _):
        status, _, raw = call(server, {"model": "m", "messages": USER, "temperature": 0.7, "top_p": 0.9})
        assert status != 200 and "sampling" not in json.loads(raw)  # not answered with its best tokens instead


def test_a_draw_asked_while_no_layout_stands_is_not_yet_served_rather_than_refused():
    from fjotur.jobs import LineLost

    class NothingStands:  # as a pool whose layout is being made again: nothing can be said of what it draws
        def draws_narrowed(self):
            raise LineLost("no layout of m stands: no device is here")

    ids = iter(f"job-{n}" for n in range(10))
    entry = Entry({"m": Model(NothingStands(), Chat(), 2048)}, lambda: next(ids), time.monotonic)
    server = EntryServer(entry, ["m"], KEY, kind="interactive", equivalence="distribution", max_tokens=6,
                         new_seed=lambda: 1, clock=lambda: 1_700_000_000.0)
    try:
        status, _, raw = call(server, {"model": "m", "messages": USER, "temperature": 0.7, "top_p": 0.9})
        assert status == 503 and "cannot take work right now" in json.loads(raw)["error"]["message"]
    finally:
        server.close()


def test_a_request_for_a_model_nothing_serves_is_told_so_with_why_apart_from_a_line_lost():
    """A caller told only that the model "cannot take work right now" asks again, as for a line lost under a job;
    where no layout of the model stands the answer stays the same until the pool's devices or settings change. It
    is told so, by a code and with the kind of cause and how much: a request as it comes (to a pool no layout
    stands for, whole and in a stream), and one that asks first how the pool draws. The pool's own words are not
    sent: they name its machines and what each holds, and a key may have been handed to another program or person."""
    from fjotur.assemble import NotAssembled
    from fjotur.front import Pool, not_served_briefly
    from fjotur.jobs import NotServed
    from fjotur.place import NoPlacement

    why = "m does not fit on these devices however it is cut; pc.card: whole, 17.96 GiB of weights, against 90% of 11.00 GiB free"
    error = NoPlacement(why, missing={"lend_more": {"pc.card": 9 << 30}, "another_machine": 7 << 30})
    pool = Pool("m", 4, [[1, 2]] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=2048)
    with pytest.raises(NotServed, match="no layout of m stands: no device has come yet") as told:  # a pool as it begins
        pool.draws_narrowed()
    assert told.value.brief == "no device is in the pool"
    with pytest.raises(NotAssembled, match="no device is here"):  # laid out again with none there, as when the last one has left
        pool.lay_out()
    with pytest.raises(NotServed, match="no layout of m stands: no device is here") as told:
        pool.draws_narrowed()
    assert told.value.brief == "no device is in the pool"
    # (as a pool whose devices do not hold the model: nothing is laid out)
    pool.why_not, pool.why_not_briefly = why, not_served_briefly(error, 2048)
    with pytest.raises(NotServed, match="no layout of m stands: m does not fit") as told:  # whole, for the log and the owner
        pool.draws_narrowed()
    assert told.value.brief == "the pool's devices do not have the memory for it: about 7.0 GiB short"
    ids = iter(f"job-{n}" for n in range(10))
    entry = Entry({"m": Model(pool, Chat(), 2048)}, lambda: next(ids), time.monotonic)
    server = EntryServer(entry, ["m"], KEY, kind="interactive", equivalence="distribution", max_tokens=6,
                         new_seed=lambda: 1, clock=lambda: 1_700_000_000.0)
    try:
        for asked in ({}, {"stream": True}, {"temperature": 0.7, "top_p": 0.9}):
            status, _, raw = call(server, {"model": "m", "messages": USER, **asked})
            text = raw.decode() if isinstance(raw, bytes) else raw
            assert status == 503 and '"not_served"' in text, (asked, text)
            assert "this model is not served right now (the pool's devices do not have the memory for it: about 7.0 GiB short)" in text, (asked, text)
            assert "pc.card" not in text and "17.96" not in text and "11.00" not in text, (asked, text)  # no machine, nor what one holds
    finally:
        server.close()


def test_whoever_asks_a_model_stopped_for_its_owners_memory_is_told_that_and_when_it_is_tried_again_and_no_machine():
    from fjotur.front import Pool, aside_briefly
    from fjotur.jobs import NotServed

    pool = Pool("m", 4, [[1, 2]] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=2048)
    held = {"pc": {"why": "short of memory", "for": "memory", "back_after_s": 500, "lacks_gib": 1.3},
            "mini": {"why": "the owner paused it", "for": "paused"}}
    pool.held_machines = lambda: held
    with pytest.raises(NotServed, match="no layout of m stands") as told:
        pool.draws_narrowed()
    assert "leave its machine's owner enough memory" in told.value.brief and "in about 9 min" in told.value.brief
    assert "pc" not in told.value.brief and "1.3" not in told.value.brief
    for not_a_time in ("soon", None, True, -5, float("nan"), 10**9):  # a machine's own word: not taken for a time
        held["pc"]["back_after_s"] = not_a_time
        assert aside_briefly(held).endswith("in a while")
    held["pc"] |= {"back_after_s": 0, "lacks_gib": 1.3}  # its time is over, and there is no room still: no time is said
    assert "not enough free yet" in aside_briefly(held) and " min" not in aside_briefly(held)
    held["pc"] |= {"lacks_gib": 0.0, "short": {"code": "pressure", "level": "warn"}}  # enough is free, and the system says it is tight
    assert "not enough free yet" in aside_briefly(held)
    held["other"] = {"for": "memory", "back_after_s": 300, "lacks_gib": 0.0}
    assert "in about 5 min" in aside_briefly(held)
    del held["other"], held["pc"]
    with pytest.raises(NotServed) as told:
        pool.draws_narrowed()
    assert told.value.brief == "no device is in the pool"

    def unreachable():
        raise OSError("gone")
    pool.held_machines = unreachable
    with pytest.raises(NotServed) as told:
        pool.draws_narrowed()
    assert told.value.brief == "no device is in the pool"


def test_a_model_that_waits_for_memory_to_start_is_refused_at_once_with_what_would_let_it_start():
    from fjotur.front import Pool
    from fjotur.jobs import NOT_STARTED

    pool = Pool("m", 4, [[1, 2]] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=2048)
    pool.held_machines = lambda: {"pc": {"why": "short of memory", "for": "memory", "back_after_s": 0, "lacks_gib": 1.3, "not_started": True}}
    ids = iter(f"job-{n}" for n in range(10))
    entry = Entry({"m": Model(pool, Chat(), 2048)}, lambda: next(ids), time.monotonic)
    server = EntryServer(entry, ["m"], KEY, kind="interactive", equivalence="distribution", max_tokens=6,
                         new_seed=lambda: 1, clock=lambda: 1_700_000_000.0)
    try:
        for asked in ({}, {"stream": True}):
            began = time.monotonic()
            status, _, raw = call(server, {"model": "m", "messages": USER, **asked})
            text = raw.decode() if isinstance(raw, bytes) else raw
            assert status == 503 and '"not_served"' in text and time.monotonic() - began < 5
            assert f'"{NOT_STARTED}"' in text and "pc" not in text.replace(NOT_STARTED, "") and "1.3" not in text, (asked, text)
    finally:
        server.close()


def test_why_nothing_serves_a_model_is_said_briefly_by_its_kind_and_names_no_machine():
    from fjotur.assemble import NotAssembled
    from fjotur.front import not_served_briefly
    from fjotur.place import NoPlacement

    assert not_served_briefly(None, 8192) == "no device is in the pool"
    assert not_served_briefly(NoPlacement("m does not fit; mini: 3 GiB"), 8192) == "the pool's devices do not have the memory for it"  # how much was not worked out
    assert not_served_briefly(NoPlacement("m", missing={"lend_more": {"mini": 3 << 29, "pc.card": 1 << 30}}), 8192).endswith("about 1.0 GiB short")  # the least that would do
    long = NotAssembled("m's file on mini reads 4096 positions")
    long.file_positions = 4096
    assert not_served_briefly(long, 8192) == "the context set, 8192 positions, is longer than the model's file reads, 4096"
    assert not_served_briefly(NotAssembled("pc.card will not take its table"), 8192) == ""  # of no such kind: nothing is added
    assert not_served_briefly(RuntimeError("anything else"), 8192) == ""



def test_the_usage_says_how_much_of_the_prompt_was_not_read_again():
    with serving(keep=2) as (server, _, _):
        status, _, raw = call(server, {"model": "m", "messages": USER, "max_tokens": 4})
        first = json.loads(raw)
        assert status == 200 and "prompt_tokens_details" not in first["usage"]
        history = [*USER, {"role": "assistant", "content": first["choices"][0]["message"]["content"]}, *USER]
        second = json.loads(call(server, {"model": "m", "messages": history, "max_tokens": 4})[2])
        assert 0 < second["usage"]["prompt_tokens_details"]["cached_tokens"] < second["usage"]["prompt_tokens"]


def test_a_call_is_not_said_to_be_required_where_it_cannot_be_written_within_its_grammar():
    script = "Sure <tool_call>not json</tool_call>"
    with serving(codec=Scripted(script), max_tokens=len(script)) as (server, entry, agent):
        for choice in ("required", {"type": "function", "function": {"name": "get_weather"}}):
            status, _, raw = call(server, {"model": "m", "messages": USER, "tools": WEATHER, "tool_choice": choice})
            assert status == 400 and b"a call cannot be required here" in raw


def test_with_no_length_said_by_the_request_or_the_server_an_answer_runs_until_the_context_ends():
    with serving(context=40, max_tokens=None) as (server, entry, agent):
        status, _, raw = call(server, {"model": "m", "messages": USER, "temperature": 0})
        answer = json.loads(raw)
        assert status == 200
        assert answer["usage"]["prompt_tokens"] + answer["usage"]["completion_tokens"] == 40
        assert answer["choices"][0]["finish_reason"] == "length"
    with serving(context=40) as (server, entry, agent):  # the server's own limit, 6, for one left out or null
        for body in ({}, {"max_tokens": None}):
            answer = json.loads(call(server, {"model": "m", "messages": USER, "temperature": 0, **body})[2])
            assert answer["usage"]["completion_tokens"] == 6


class Loading:
    """A line whose model was let go: a job put in waits until ``loaded`` is set, and meanwhile the line says how
    far its devices have come, as a pool's ``Warmth`` does."""

    def __init__(self, line, refused=None):
        self._line, self._refused = line, refused
        self.loaded = threading.Event()
        self.warmth = self

    def said(self):
        return {"state": "warming", "devices": {"a": {"done": 63, "total": 100, "ready": False},
                                                "b": {"done": None, "total": 50, "ready": True}}}

    def submit(self, *args, **kwargs):
        assert self.loaded.wait(10)
        if self._refused is not None:
            raise self._refused
        return self._line.submit(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._line, name)


@contextmanager
def serving_cold(refused=None, formats=lambda entry: []):
    agent = DeviceAgent("m", FakeEngine(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    line = Loading(JobQueue(HelpTheWaiting(), [(agent, WHOLE)], 1), refused)
    ids = iter(f"job-{n}" for n in range(1000))
    entry = Entry({"m": Model(line, Chat(), 2048)}, lambda: next(ids), time.monotonic)
    server = EntryServer(entry, ["m"], KEY, kind="interactive", equivalence="distribution", max_tokens=6,
                         new_seed=lambda: 4242, clock=lambda: 1_700_000_000.0, formats=formats(entry))
    try:
        yield server, line
    finally:
        line.loaded.set()
        server.close()


def streamed_while_loading(server, line, path="/v1/chat/completions", body=None):
    link = socket.create_connection(server.address, timeout=10)
    data = json.dumps(body or {"model": "m", "messages": USER, "stream": True}).encode()
    link.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {KEY.decode()}\r\n"
                 f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
    seen = b""
    while seen.count(b": warming") < 2:
        seen += link.recv(4096)
    line.loaded.set()
    while not seen.endswith(b"0\r\n\r\n"):
        seen += link.recv(4096)
    link.close()
    return seen


def test_a_stream_waiting_for_its_model_to_load_is_begun_and_told_how_far_the_loading_has_come(monkeypatch):
    from fjotur import entry_http

    monkeypatch.setattr(entry_http, "WATCH_EVERY", 0.02)
    monkeypatch.setattr(entry_http, "KEEP_ALIVE", 0.05)
    with serving_cold() as (server, line):
        seen = streamed_while_loading(server, line)
    assert seen.startswith(b"HTTP/1.1 200 OK") and seen.count(b"HTTP/1.1") == 1  # begun once, before the model was loaded
    assert b": warming 75%" in seen  # of 150 bytes, 63 of one device's and all 50 of the other's, which is ready
    assert seen.index(b": warming") < seen.index(b"data: {") and b"data: [DONE]" in seen


def test_a_refusal_after_a_stream_was_begun_for_the_loading_is_said_in_it(monkeypatch):
    from fjotur import entry_http

    monkeypatch.setattr(entry_http, "WATCH_EVERY", 0.02)
    monkeypatch.setattr(entry_http, "KEEP_ALIVE", 0.05)
    with serving_cold(refused=LineLost("pc.card could not be loaded")) as (server, line):
        seen = streamed_while_loading(server, line)
    assert seen.count(b"HTTP/1.1") == 1 and b"[DONE]" not in seen
    assert b"event: error\ndata: {" in seen and b"server_error" in seen


def test_a_fault_of_ours_after_a_stream_was_begun_is_said_in_it(monkeypatch, capsys):
    """The connection ended with nothing said: one version of OpenCode showed nothing at all."""
    from fjotur import entry_http

    monkeypatch.setattr(entry_http, "WATCH_EVERY", 0.02)
    monkeypatch.setattr(entry_http, "KEEP_ALIVE", 0.05)
    with serving_cold(refused=RuntimeError("no such thing")) as (server, line):
        seen = streamed_while_loading(server, line)
    assert seen.count(b"HTTP/1.1") == 1 and b"[DONE]" not in seen
    assert b"event: error\ndata: {" in seen and b"this request failed here" in seen and b"no such thing" not in seen
    assert "no such thing" in capsys.readouterr().out


def test_a_refusal_after_a_stream_was_begun_is_said_as_each_api_s_clients_read_a_failed_stream(monkeypatch):
    from fjotur import entry_http
    from fjotur.entry_anthropic import AnthropicMessages
    from fjotur.entry_responses import ResponsesApi

    monkeypatch.setattr(entry_http, "WATCH_EVERY", 0.02)
    monkeypatch.setattr(entry_http, "KEEP_ALIVE", 0.05)
    same = dict(kind="interactive", equivalence="distribution", new_seed=lambda: 4242)
    formats = lambda entry: [AnthropicMessages(entry, ["m"], **same), ResponsesApi(entry, ["m"], **same, clock=lambda: 1.0)]  # noqa: E731
    with serving_cold(refused=LineLost("pc.card could not be loaded"), formats=formats) as (server, line):
        seen = streamed_while_loading(server, line, "/v1/messages", {"model": "m", "max_tokens": 6, "messages": USER, "stream": True})
    # as Anthropic's API ends a stream it cannot finish
    assert b'event: error\ndata: {"type": "error", "error": {"type": "overloaded_error"' in seen
    with serving_cold(refused=LineLost("pc.card could not be loaded"), formats=formats) as (server, line):
        seen = streamed_while_loading(server, line, "/v1/responses", {"model": "m", "input": "hi", "stream": True})
    # Codex reads a failed stream from response.failed alone, and by its code says the model is at capacity
    event = seen[seen.index(b"event: response.failed"):].split(b"\r\n")[0]
    said = json.loads(event.split(b"data: ", 1)[1])
    assert said["response"]["status"] == "failed" and said["response"]["error"]["code"] == "server_is_overloaded"
    assert b"event: error" not in seen and b"[DONE]" not in seen


class Behind:
    """A line whose jobs wait behind others: an answer's first piece is not there before ``turn`` is set, and then it is that
    job's own, or ``fails`` in its place."""

    def __init__(self, line, fails=()):
        self._line, self._fails = line, list(fails)
        self.turn, self.put, self.closed = threading.Event(), [], threading.Event()

    def submit(self, *args, **kwargs):
        reply, fails, behind = self._line.submit(*args, **kwargs), self._fails.pop(0) if self._fails else None, self
        self.put.append(reply)

        class Waits:
            def __next__(self):
                assert behind.turn.wait(10)
                if fails is not None:
                    raise fails
                return next(reply)

            def close(self):
                behind.closed.set()
                reply.close()

            def __getattr__(self, name):
                return getattr(reply, name)
        return Waits()

    def __getattr__(self, name):
        return getattr(self._line, name)


@contextmanager
def serving_behind(monkeypatch, fails=()):
    from fjotur import entry_http

    monkeypatch.setattr(entry_http, "WATCH_EVERY", 0.02)
    monkeypatch.setattr(entry_http, "KEEP_ALIVE", 0.05)
    with serving_cold() as (server, line):
        line.loaded.set()
        behind = Behind(line._line, fails)
        line.submit = behind.submit
        try:
            yield server, behind
        finally:
            behind.turn.set()


def asked(server, body=None):
    link = socket.create_connection(server.address, timeout=10)
    data = json.dumps(body or {"model": "m", "messages": USER, "stream": True}).encode()
    link.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {KEY.decode()}\r\n"
                 f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
    return link


def until(link, seen, found):
    while not found(seen):
        more = link.recv(4096)
        assert more, seen
        seen += more
    return seen


def test_a_stream_whose_turn_has_not_come_is_begun_and_kept_until_it_does(monkeypatch):
    """OpenCode, told nothing for 300 seconds, gave up behind an answer that took 360 and asked again."""
    with serving_behind(monkeypatch) as (server, behind):
        link = asked(server)
        seen = until(link, b"", lambda b: b.count(b": keep-alive") >= 2)
        assert seen.startswith(b"HTTP/1.1 200 OK") and b": waiting" in seen and b"data:" not in seen
        behind.turn.set()
        seen = until(link, seen, lambda b: b.endswith(b"0\r\n\r\n"))
        link.close()
    assert seen.count(b"HTTP/1.1") == 1 and seen.count(b": waiting") == 1 and b"data: [DONE]" in seen


def test_what_fails_once_a_waiting_stream_was_begun_is_said_in_it_as_openai_says_it(monkeypatch):
    with serving_behind(monkeypatch, [LineLost("pc.card went away")]) as (server, behind):
        link = asked(server)
        seen = until(link, b"", lambda b: b": waiting" in b)
        behind.turn.set()
        seen = until(link, seen, lambda b: b.endswith(b"0\r\n\r\n"))
        link.close()
    said = json.loads(seen[seen.index(b"data: ") + 6:].split(b"\n\n")[0])
    assert "pc.card went away" in said["error"]["message"] and said["error"]["type"] == "server_error" and b"[DONE]" not in seen
    assert seen.count(b"HTTP/1.1") == 1


def test_what_is_refused_at_once_keeps_its_own_status_though_a_stream_was_asked_for(monkeypatch):
    with serving_behind(monkeypatch) as (server, behind):
        assert call(server, {"model": "m", "messages": USER, "stream": True, "max_tokens": 0})[0] == 400
        assert call(server, {"model": "none", "messages": USER, "stream": True})[0] in (400, 404)


def test_a_request_put_again_without_drawing_goes_on_in_the_stream_begun_for_it(monkeypatch):
    from fjotur.engine import NotOffered

    with serving_behind(monkeypatch, [NotOffered("it does not sample")]) as (server, behind):
        link = asked(server, {"model": "m", "messages": USER, "stream": True, "temperature": 0.7})
        seen = until(link, b"", lambda b: b": waiting" in b)
        behind.turn.set()
        seen = until(link, seen, lambda b: b.endswith(b"0\r\n\r\n"))
        link.close()
    assert len(behind.put) == 2 and seen.count(b"HTTP/1.1") == 1 and b'"temperature_used": 0' in seen and b"data: [DONE]" in seen


@pytest.mark.parametrize("told", [False, True])
def test_a_caller_that_goes_away_while_its_turn_has_not_come_leaves_the_line(monkeypatch, told):
    with serving_behind(monkeypatch) as (server, behind):
        link = asked(server)
        if told:  # the stream was begun for it already
            until(link, b"", lambda b: b": waiting" in b)
        link.close()
        assert behind.closed.wait(5)


def test_a_whole_answer_whose_turn_has_not_come_says_nothing_before_it(monkeypatch):
    with serving_behind(monkeypatch) as (server, behind):
        threading.Timer(0.3, behind.turn.set).start()
        status, kind, raw = call(server, {"model": "m", "messages": USER})
    assert status == 200 and kind.startswith("application/json") and json.loads(raw)["choices"]


def test_a_whole_answer_waiting_for_its_model_says_nothing_until_it_is_written(monkeypatch):
    from fjotur import entry_http

    monkeypatch.setattr(entry_http, "WATCH_EVERY", 0.02)
    monkeypatch.setattr(entry_http, "KEEP_ALIVE", 0.05)
    with serving_cold() as (server, line):
        threading.Timer(0.3, line.loaded.set).start()
        status, kind, raw = call(server, {"model": "m", "messages": USER})
    assert status == 200 and kind.startswith("application/json") and json.loads(raw)["choices"]


@pytest.mark.parametrize(("warmth", "said"), [
    (None, b": waiting\n\n"),
    ({"state": "warm"}, b": waiting\n\n"),
    ({"state": "warming", "devices": {"a": {"done": None, "total": None, "ready": False}}}, b": warming\n\n"),
    ({"state": "warming", "devices": {"a": {"done": 1, "total": 4, "ready": False}}}, b": warming 25%\n\n"),
])
def test_how_far_the_loading_has_come_is_said_where_the_devices_say(warmth, said):
    from fjotur.entry_http import warming_said

    assert warming_said(warmth) == said


class NoRoomAtAll(FakeEngine):
    """No device of the line has room for any job past its first token: as the front tells a job it gave up on."""

    def generate(self, ref, job, tokens, max_tokens, sampling=None, *args, **kwargs):
        from fjotur.jobs import NoRoomHere

        raise NoRoomHere("no device had room for this request within 60 s: the card has no memory of its own left for a job "
                         "to remember 4096 positions (it stands at 2048 tokens read)", 4096, 2048)
        yield  # (a generator, as an engine's is)


def test_a_request_no_device_had_room_for_says_so_and_how_many_positions_it_needed():
    with serving(NoRoomAtAll()) as (server, _, _):
        status, _, raw = call(server, {"model": "m", "messages": USER, "temperature": 0})
        body = json.loads(raw)
        # One sentence for the person (a client shows it as it is); the device's reckoning stays whole beside it.
        short = "request job-0: no device had room to remember 4096 positions for this request (it stopped after reading 2048 tokens of it)"
        assert status == 503 and body["error"]["code"] == "no_room" and body["error"]["message"] == short
        assert "memory of its own" in body["interrupted"]["why"]
        assert body["interrupted"]["no_room"] == {"positions": 4096, "read": 2048} and body["interrupted"]["held"] == {}
        status, _, raw = call(server, {"model": "m", "messages": USER, "temperature": 0, "stream": True})
        datas = [line[6:] for line in raw.decode().split("\n\n") if line.startswith("data: ")]
        last = json.loads(datas[-1])
        assert status == 200 and last["error"]["code"] == "no_room" and last["interrupted"]["no_room"]["positions"] == 4096
        assert "[DONE]" not in datas and last["error"]["message"].replace("job-1", "job-0") == short


def test_a_model_about_to_be_asked_is_loaded_by_its_name_alone_a_few_times_a_minute_whatever_the_models():
    from fjotur.entry_http import LOADS_A_MINUTE

    class Line:
        def __init__(self):
            self.ahead = 0

        def load_ahead(self):
            self.ahead += 1
            return "warming"

    lines = {f"m{n}": Line() for n in range(LOADS_A_MINUTE + 3)}
    entry = Entry({name: Model(line, Chat(), 2048) for name, line in lines.items()}, lambda: "job", time.monotonic)
    server = EntryServer(entry, list(lines), KEY, kind="interactive", equivalence="distribution", max_tokens=6, new_seed=lambda: 1, clock=time.time)
    load = "/v1/models/load"
    try:
        status, _, raw = call(server, {"model": "m0"}, path=load, key=b"another")
        assert status == 401 and b"warm" not in raw and not lines["m0"].ahead  # nor does it say what is in memory
        said = [call(server, {"model": name}, path=load) for name in lines]
        assert [s for s, _, _ in said] == [202] * LOADS_A_MINUTE + [429] * 3
        assert json.loads(said[0][2]) == {"model": "m0", "state": "warming"} and b"warm" not in said[-1][2]
        assert [line.ahead for line in lines.values()] == [1] * LOADS_A_MINUTE + [0] * 3
        assert not entry.records  # no request, and nothing of it written down
        server._loads.clear()
        for more in ({"model": "m0", "messages": []}, {"model": "m0", "text": "what I ty"}, {"model": 3}, {}):
            assert call(server, more, path=load)[0] == 400
        assert call(server, {"model": "none"}, path=load)[0] == 400
        assert lines["m0"].ahead == 1
    finally:
        server.close()
    with serving() as (server, _, _):  # a line that is always loaded says no more
        assert json.loads(call(server, {"model": "m"}, path=load)[2]) == {"model": "m", "state": None}
