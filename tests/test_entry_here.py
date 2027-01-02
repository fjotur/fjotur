"""The pool's API at another machine's own address: there while the driver lets that machine ask, with a key of its own;
and the switch for it on the driver."""

import http.client
import json
import socket
import threading
import time
import types

import pytest

from fjotur import members
from fjotur.host.actions import HostActions
from fjotur.host.entry_here import WHY, EntryHere
from fjotur.host.page import PageError
from fjotur.meet import entry_side


@pytest.fixture(autouse=True)
def with_it(monkeypatch):
    """What this file holds is held whether or not the version that goes out has it (``members.API_ELSEWHERE``)."""
    monkeypatch.setattr(members, "API_ELSEWHERE", True)


class Answers:
    def send(self, method, path, headers, body):
        return types.SimpleNamespace(head=lambda: (200, [("Content-Type", "application/json")]), chunks=lambda: iter([b"{}"]), close=lambda: None)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def asked(port, key):
    link = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        link.request("GET", "/v1/models", headers={"Authorization": f"Bearer {key}"})
        return link.getresponse().status
    finally:
        link.close()


@pytest.fixture
def here(tmp_path):
    said = []
    made = EntryHere(Answers(), tmp_path / "secrets" / "entry-key.json", free_port(), said.append)
    made.said = said
    yield made
    made.close()


def test_it_is_there_only_while_the_driver_says_so(here):
    assert here.why == "not_told"
    with pytest.raises(OSError):
        asked(here._port, "x")
    here.told({"models": []})
    assert here.why == "driver_older"
    here.told({"entry": True})
    here.told({"entry": True})
    assert here.why is None and asked(here._port, here.key()) == 200 and len(here.said) == 1
    here.told({"entry": False})
    assert here.why == "off"
    with pytest.raises(OSError):
        asked(here._port, here.key())
    here.told({"entry": False, "role": "supplier"})  # not a switch anyone could turn on
    assert here.why == "lends_only"
    here.told({"entry": False, "role": "owner"})
    assert here.why == "off"
    here.told({"entry": "yes"})  # nothing but True is a yes
    assert here.why == "off"
    here.told({"entry": True})
    assert asked(here._port, here.key()) == 200


def test_a_port_another_program_has_is_said_once_and_taken_once_it_is_free(here):
    with socket.socket() as other:
        other.bind(("127.0.0.1", here._port))
        other.listen()
        for _ in range(3):
            here.told({"entry": True})
        assert here.why == "port_taken" and len(here.said) == 1
    here.told({"entry": True})
    assert here.why is None


def test_the_key_stays_until_a_new_one_which_ends_the_old_at_once(here):
    here.told({"entry": True})
    old = here.key()
    assert old == here.key() and (here._key_file.stat().st_mode & 0o77 == 0 or __import__("os").name == "nt")
    new = here.new_key()
    assert new != old and asked(here._port, old) == 401 and asked(here._port, new) == 200


def test_an_answer_read_slowly_is_not_kept_here_whole(tmp_path):
    given = []

    class Endless:
        def send(self, *asked):
            def chunks():
                for n in range(10**6):
                    given.append(n)
                    yield bytes(65536)
            return types.SimpleNamespace(head=lambda: (200, []), chunks=chunks, close=lambda: None)
    here = EntryHere(Endless(), tmp_path / "key.json", free_port(), lambda line: None)
    here.told({"entry": True})
    with socket.create_connection(("127.0.0.1", here._port)) as link:
        link.sendall(f"GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1:{here._port}\r\nAuthorization: Bearer {here.key()}\r\n\r\n".encode())
        before = -1
        while len(given) != before:  # it stops by itself: only what the system holds for a connection has gone
            before = len(given)
            time.sleep(0.5)
        assert 0 < before < 1000
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and any(t.name == "local-entry-exchange" for t in threading.enumerate()):
        time.sleep(0.05)
    assert not any(t.name == "local-entry-exchange" for t in threading.enumerate())
    here.close()


def actions(folder, *, driver, entry_here=None):
    settings = types.SimpleNamespace(front=types.SimpleNamespace(http_port=1) if driver else None, machine="desk", join="desk.example:47311",
                                     pool=types.SimpleNamespace(folder="pool", home_network=True) if driver else None, key_file=None)
    made = HostActions(folder / "host.toml", settings, catalog_text=str, pause_file=folder / "p", restart=lambda why: None)
    made.entry_here = entry_here
    return made


def test_a_member_s_endpoint_is_its_own_or_why_there_is_none(tmp_path, here):
    member = actions(tmp_path, driver=False, entry_here=here)
    for answer, why in ((None, "not_told"), ({}, "driver_older"), ({"entry": False}, "off")):
        if answer is not None:
            here.told(answer)
        for call in (member.endpoint, member.new_key):
            with pytest.raises(PageError) as error:
                call()
            assert (error.value.code, error.value.more["why"], str(error.value)) == ("api_not_here", why, WHY[why])
    here.told({"entry": False, "role": "supplier"})  # nothing to turn on: said in words, and to the page as before
    with pytest.raises(PageError) as error:
        member.endpoint()
    assert error.value.more["why"] == "off" and "only lends" in str(error.value) and "turn it on" not in str(error.value)
    here.told({"entry": True})
    said = member.endpoint()
    assert said == {"url": f"http://127.0.0.1:{here._port}/v1", "key": here.key()}
    assert member.new_key()["key"] != said["key"]


def test_the_owner_turns_it_on_and_off_for_a_machine_on_the_driver(tmp_path):
    folder = tmp_path / "pool"
    members.create(folder)
    kept = members.Members(folder)
    for machine, role in (("laptop", "owner"), ("lent", "supplier")):
        kept.join("j:" + members.decode_invite(members.invite(folder, machine, "desk.example:1", role=role))["c"])
    driver = actions(tmp_path, driver=True)
    assert driver.pool()["api_on"] == ["laptop"]
    assert driver.let_ask("laptop", {"on": False}) == {"machine": "laptop", "on": False} and driver.pool()["api_on"] == []
    driver.let_ask("laptop", {"on": True})
    assert driver.pool()["api_on"] == ["laptop"]
    for machine, given, status in (("lent", {"on": True}, 403), ("none", {"on": True}, 404), ("laptop", {"on": 1}, 400), ("laptop", {}, 400)):
        with pytest.raises(PageError) as error:
            driver.let_ask(machine, given)
        assert error.value.status == status, machine
    members.remove(folder, "laptop")
    with pytest.raises(PageError):
        driver.let_ask("laptop", {"on": True})
    with pytest.raises(PageError):
        actions(tmp_path, driver=False).let_ask("laptop", {"on": True})
    assert json.dumps(driver.pool()["api_on"]) == "[]"


def test_one_word_takes_all_of_it_out(tmp_path, monkeypatch):
    """A version that goes out without it: nobody has it, one who had it neither, and nothing shows a switch."""
    folder = tmp_path / "pool"
    members.create(folder)
    kept = members.Members(folder)

    def joined(machine):
        kept.join("j:" + (code := members.decode_invite(members.invite(folder, machine, "desk.example:1"))["c"]))
        [identity] = ["m:" + i for i, m in kept._members().items() if m["machine"] == machine]
        return identity

    before = joined("before")
    assert kept.may_use_entry(before)
    monkeypatch.setattr(members, "API_ELSEWHERE", False)
    after = joined("after")
    assert not kept.may_use_entry(before) and not kept.may_use_entry(after) and members.entry_machines(folder) == {"before"}
    driver = actions(tmp_path, driver=True)
    assert "api_on" not in driver.pool()
    assert entry_side(1, "key", b"vouches") is None  # so the driver says nothing of it to a machine
    with pytest.raises(PageError) as error:
        driver.let_ask("after", {"on": True})
    assert error.value.status == 404
    monkeypatch.setattr(members, "API_ELSEWHERE", True)  # the next version has it: who joined meanwhile has it off, as one that joined before
    assert kept.may_use_entry(before) and not kept.may_use_entry(after) and driver.pool()["api_on"] == ["before"]
