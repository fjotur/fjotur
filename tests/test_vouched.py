"""A member's conversations are kept as that member's: how its name, proved at the meeting point, reaches what keeps
them (``vouched``), that nobody else can give it, and that nothing is kept once the machine is taken out."""

import json
import threading
import time

import pytest

from fjotur import members
from fjotur.front import said_to_front
from fjotur.host.asks import AskFailed, Asks, entry_stream
from fjotur.host.taken_out import TakenOut
from fjotur.vouched import KEY_HOLDER, MARK_HEADER, MEMBER_HEADER, PAGE, NotVouched, caller_in, headers_for
from test_entry_http import KEY, serving

SECRET = b"this run's"


def test_the_key_alone_is_its_holder_and_a_member_is_who_the_host_names():
    assert caller_in({}, SECRET) == caller_in({}, None) == KEY_HOLDER
    assert caller_in(headers_for(SECRET, "m:ada1"), SECRET) == "m:ada1"


@pytest.mark.parametrize("headers, secret", [
    ({MEMBER_HEADER: "m:ada1"}, SECRET),  # a name and nothing else
    ({MEMBER_HEADER: "m:ada1", MARK_HEADER: "0" * 64}, SECRET),
    ({**headers_for(SECRET, "m:bo2"), MEMBER_HEADER: "m:ada1"}, SECRET),  # another member's mark
    (headers_for(b"another run's", "m:ada1"), SECRET),
    (headers_for(SECRET, "m:ada1", PAGE), SECRET),  # made for the page, shown to the entry
    (headers_for(b"", "m:ada1"), None),  # a front no host started vouches for nobody
    ({MEMBER_HEADER: "", MARK_HEADER: ""}, SECRET),
    (headers_for(SECRET, KEY_HOLDER), SECRET),  # whatever the host says, only a member is named so
    ({MEMBER_HEADER: "m:ada1", MARK_HEADER: "é"}, SECRET),
])
def test_a_name_nobody_vouches_for_is_refused_and_not_taken_for_the_key_s_holder(headers, secret):
    with pytest.raises(NotVouched):
        caller_in(headers, secret)


def asked_as(server, headers):
    import http.client

    link = http.client.HTTPConnection(*server.address, timeout=10)
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hello there"}], "max_tokens": 2, "temperature": 0})
    link.request("POST", "/v1/chat/completions", body, {"Authorization": "Bearer " + KEY.decode(), "Content-Type": "application/json", **headers})
    answer = link.getresponse()
    return answer.status, json.loads(answer.read())


def callers_of(entry):
    """Who each job put in the line was for."""
    line, seen = entry._models["m"].line, []
    submit = line.submit
    line.submit = lambda *args, **more: seen.append(more.get("caller")) or submit(*args, **more)
    return seen


def test_the_line_is_told_who_asks_and_a_forged_name_never_reaches_it():
    with serving(vouches=SECRET) as (server, entry, _):
        seen = callers_of(entry)
        assert asked_as(server, {})[0] == 200
        assert asked_as(server, {"X-Fjotur-Caller": "m:ada1"})[0] == 200  # what a program calls itself is no proof
        assert asked_as(server, headers_for(SECRET, "m:ada1"))[0] == 200
        status, said = asked_as(server, {MEMBER_HEADER: "m:ada1", MARK_HEADER: "forged"})
        assert status == 403 and "own host" in said["error"]["message"]
        assert seen == [KEY_HOLDER, KEY_HOLDER, "m:ada1"]


@pytest.mark.parametrize("path, body", [
    ("/v1/messages", {"model": "m", "max_tokens": 2, "messages": [{"role": "user", "content": "hello"}]}),
    ("/v1/responses", {"model": "m", "max_output_tokens": 2, "input": "hello"}),
    ("/api/chat", {"model": "m", "stream": False, "messages": [{"role": "user", "content": "hello"}]}),
])
def test_every_way_in_asks_who_it_is_before_it_reads_a_request(path, body):
    import http.client

    with serving(vouches=SECRET) as (server, entry, _):
        link = http.client.HTTPConnection(*server.address, timeout=10)
        link.request("POST", path, json.dumps(body), {"Authorization": "Bearer " + KEY.decode(), "Content-Type": "application/json", MEMBER_HEADER: "m:ada1"})
        assert link.getresponse().status == 403


def done(asks, caller, job):
    said = asks.status(caller, job["job_id"], wait=10)
    while said["state"] in ("queued", "running"):
        said = asks.status(caller, job["job_id"], wait=10)
    return said["state"]


ASK = {"model": "m", "prompt": "hello there", "max_tokens": 2}


def test_the_host_names_the_member_an_ask_came_from_and_nobody_for_its_own_whatever_they_are_called(tmp_path):
    with serving(vouches=SECRET) as (server, entry, _):
        seen = callers_of(entry)
        asks = Asks(tmp_path, entry_stream(server.address[1], KEY.decode, vouches=SECRET))
        for caller, member in (("study-mac.owner", "m:ada1"), ("owner", None), ("study-mac.owner", None)):
            assert done(asks, caller, asks.start(caller, ASK, None, member)) == "done"
        assert seen == ["m:ada1", KEY_HOLDER, KEY_HOLDER]  # a caller here with a machine's name in its own is still from here
        with pytest.raises(AskFailed):
            asks.start("owner", ASK, None, "key")


def test_what_waits_or_runs_for_a_member_taken_out_is_stopped_and_what_still_comes_is_not_asked(tmp_path):
    begun, let = [], threading.Event()

    def stream(body, stopped, member=""):
        begun.append(member)
        while not stopped() and not let.is_set():
            time.sleep(0.005)
        yield {"choices": [{"delta": {"content": "x"}, "finish_reason": "stop"}]}

    asks = Asks(tmp_path, stream)
    hers, his, own = (asks.start(c, ASK, None, m) for c, m in (("ada1.owner", "m:ada1"), ("bo2.owner", "m:bo2"), ("owner", None)))
    while len(begun) < 3:
        time.sleep(0.005)
    assert asks.member_gone("m:ada1") == 1
    late = asks.start("ada1.owner", ASK, None, "m:ada1")  # it had left the machine before that one was taken out
    let.set()
    assert [done(asks, "bo2.owner", his), done(asks, "owner", own)] == ["done", "done"]
    until = time.monotonic() + 5
    while asks._stops and time.monotonic() < until:
        time.sleep(0.01)
    assert begun.count("m:ada1") == 1
    for job in (hers, late):  # and nothing of what it asked stays, once all of it has stopped
        with pytest.raises(AskFailed):
            asks.status("ada1.owner", job["job_id"])
    assert sorted(path.parent.name for path in tmp_path.glob("*/ask-*.json")) == ["bo2.owner", "owner"]


def pool_of(folder, *machines):
    """A members' folder, and who each machine is in it."""
    members.create(folder)
    return members.Members(folder), {machine: joined(folder, machine) for machine in machines}


def joined(folder, machine):
    code = members.invite(folder, machine, "192.0.2.7:47311")
    return members.Members(folder).join(f"j:{members.decode_invite(code)['c']}").identity()


def test_a_member_taken_out_is_said_once_and_the_same_machine_joined_again_is_another(tmp_path):
    gone, (pool, who) = [], pool_of(tmp_path, "study-mac", "attic-pc")
    out = TakenOut(pool.identities, gone.append)
    out.look()
    assert gone == []
    members.remove(tmp_path, "study-mac")
    out.look()
    out.look()
    assert gone == [[who["study-mac"]]]
    again = joined(tmp_path, "study-mac")
    out.look()
    assert again != who["study-mac"] and len(gone) == 1
    members.remove(tmp_path, "study-mac")
    joined(tmp_path, "study-mac")  # out and in again between two looks
    out.look()
    assert gone[1:] == [[again]]


def test_a_list_of_members_that_cannot_be_read_takes_nobody_out(tmp_path):
    gone, (pool, who) = [], pool_of(tmp_path, "study-mac")
    out = TakenOut(pool.identities, gone.append)
    out.look()
    kept = (tmp_path / "members.json").read_text()
    for broken in ("{", "", '{"members": {}}'):
        (tmp_path / "members.json").write_text(broken)
        out.look()
    (tmp_path / "members.json").unlink()
    out.look()
    (tmp_path / "members.json").write_text(kept)
    out.look()
    assert gone == []
    members.remove(tmp_path, "study-mac")
    out.look()
    assert gone == [[who["study-mac"]]]


def test_the_front_lets_go_in_every_pool_of_whom_it_is_told_and_takes_nothing_more_from_them():
    class Pool:
        def __init__(self, kept):
            self.kept, self.asked = kept, []

        def forget_caller(self, caller):
            self.asked.append(caller)
            return self.kept

    pools = {"a": Pool(2), "b": Pool(1)}
    with serving(vouches=SECRET) as (server, entry, _):
        seen = callers_of(entry)
        assert said_to_front('{"forget": ["m:ada1"]}', pools, entry) == "FORGOT m:ada1: 3 kept states let go"
        assert all(pool.asked == ["m:ada1"] for pool in pools.values())
        status, said = asked_as(server, headers_for(SECRET, "m:ada1"))
        assert status == 403 and "taken out" in said["error"]["message"]
        assert asked_as(server, headers_for(SECRET, "m:bo2"))[0] == asked_as(server, {})[0] == 200 and seen == ["m:bo2", KEY_HOLDER]
        for wrong in ('{"forget": "m:x"}', '{"forget": [1]}', '{"forget": []}', '{"forget": [""]}'):
            assert said_to_front(wrong, pools, entry).startswith("NOT DONE")


def test_the_meeting_point_s_word_on_whose_an_ask_is_is_taken_from_it_alone(tmp_path):
    import http.client

    from fjotur.host.page import PageServer
    from fjotur.meet import page_relay
    from test_host_page import Fake

    class Asking(Fake):
        def __init__(self):
            super().__init__()
            self.whose = []

        def start_ask(self, caller, ask, client, member=None):
            self.whose.append((caller, member))
            return {"job_id": "ask-1", "state": "queued"}

        def list_asks(self, caller, state=None):
            self.whose.append(caller)
            return []

    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "index.html").write_text("<html></html>")
    actions = Asking()
    server = PageServer(actions, tmp_path / "web", "the page's token", port=0, vouches=SECRET)
    try:
        (tmp_path / "token.json").write_text(json.dumps({"token": "the page's token", "port": server.port}))
        relay = page_relay(tmp_path / "token.json", SECRET)
        assert relay("study-mac.owner", "POST", "/api/asks", ASK, "m:ada1")[0] == 200
        assert relay("study-mac.owner", "GET", "/api/asks", None, "m:ada2")[0] == 200  # the same name, given to another machine
        assert actions.whose == [("ada1.owner", "m:ada1"), "ada2.owner"]
        link = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
        link.request("POST", "/api/asks", json.dumps(ASK), {"X-Fjotur-Token": "the page's token", MEMBER_HEADER: "m:ada1", "Content-Type": "application/json"})
        assert link.getresponse().status == 403 and len(actions.whose) == 2  # a program here that holds the page's token
    finally:
        server.close()
