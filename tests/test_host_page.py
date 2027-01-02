import http.client
import json
import os
import pathlib
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from fjotur.host.actions import HostActions, set_in_section
from fjotur.host.page import PageError, PageServer
from fjotur.host.plan import read_settings

TOKEN = "t0ken"


class Fake:
    def __init__(self, entry=None):
        self.done, self._entry = [], entry

    def status(self):
        return {"machine": "m"}

    def pool(self):
        raise PageError("not_driver", "h:1", 404)

    def catalog(self):
        return {"models": {}}

    def endpoint(self):
        return {"url": "u", "key": "k"}

    def pause(self):
        self.done.append("pause")

    def resume(self):
        self.done.append("resume")

    def set_yield(self, given):
        self.done.append(("yield", given))
        return {"yield": given}

    def set_lend(self, given):
        return given

    def invite(self, name):
        return {"join": f"fjotur join for {name}", "expires_at": 1}

    def add_model(self, name):
        self.done.append(("add", name))
        return {"models": [name]}

    def delete_files(self, name):
        self.done.append(("delete files", name))
        return {"asked": ["mini"], "not_asked": []}

    def files_gone_seen(self):
        self.done.append("seen")
        return {"files_gone": []}

    def remove_model(self, name):
        return {"models": []}

    def new_key(self):
        return {}

    def leave(self, purge):
        return {}

    def entry(self):
        return self._entry

    def device_report(self, caller):
        self.done.append(("report", caller))
        if caller == "busy":
            raise PageError("yielded", "the test was cut short", 409, next="run it again")
        return {"format": 1, "answer_sha256": "ab"}


@pytest.fixture
def page(tmp_path):
    files = tmp_path / "web"
    files.mkdir()
    (files / "index.html").write_text('<html><body>hi</body></html>')
    (files / "app.js").write_text("ok()")
    (tmp_path / "secret.txt").write_text("not for the page")
    actions = Fake()
    server = PageServer(actions, files, TOKEN, port=0)
    yield server, actions
    server.close()


def ask(server, method, path, body=None, headers=None):
    link = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    data = None if body is None else json.dumps(body).encode()
    link.request(method, path, data, {"Host": f"127.0.0.1:{server.port}", **(headers or {})})
    answer = link.getresponse()
    raw = answer.read()
    link.close()
    return answer.status, raw


def test_the_page_carries_no_token_and_nothing_outside_its_folder_is_served(page):
    server, _ = page
    status, raw = ask(server, "GET", "/")
    assert status == 200 and b"hi" in raw and TOKEN.encode() not in raw
    assert ask(server, "GET", "/app.js") == (200, b"ok()")
    assert ask(server, "GET", "/../secret.txt")[0] == 404
    assert ask(server, "GET", "/%2e%2e/secret.txt")[0] == 404


def test_the_card_is_read_and_the_pool_named_only_with_the_pages_token(tmp_path):
    from fjotur import snapshot
    from fjotur.host.record_state import RecordState

    path = tmp_path / "host.toml"
    path.write_text(SETTINGS)
    actions = HostActions(path, read_settings(SETTINGS), catalog_text=lambda: '{"models": {}}', pause_file=tmp_path / "pause", restart=lambda why: None,
                          record_state=RecordState(tmp_path / "record.json", lambda: 1e9, lambda: 1e9))
    snapshot.write(tmp_path / "status.json", {"machine": "m", "hardware": {"m.cpu": {"kind": "mac"}}})
    snapshot.write(tmp_path / "pool.json", {"front": "f", "did": {"x": {"m.cpu": 40}}, "models": {}})
    server = PageServer(actions, tmp_path, TOKEN, port=0)
    try:
        with_token = {"X-Fjotur-Token": TOKEN}
        assert ask(server, "GET", "/api/record/card")[0] == 403 and ask(server, "PUT", "/api/record/name", {"name": "a"})[0] == 403
        status, raw = ask(server, "PUT", "/api/record/name", {"name": " 深夜食堂 "}, with_token)
        assert status == 200 and json.loads(raw)["card"]["name"] == "深夜食堂"
        shown = json.loads(ask(server, "GET", "/api/record/card", headers=with_token)[1])["card"]
        assert [list(m["work"].values()) for m in shown["months"]] == [[40]] and shown["computers"][0]["kind"] == "mac"
        for bad in ("a" * 41, "a\nb", "a\u202eb", "\u3164", 3):
            status, raw = ask(server, "PUT", "/api/record/name", {"name": bad}, with_token)
            assert (status, json.loads(raw)["code"]) == (400, "bad_name")
        assert json.loads(ask(server, "PUT", "/api/record/name", {"name": None}, with_token)[1])["card"]["name"] is None
        assert ask(server, "GET", "/api/record/backup")[0] == 403 and ask(server, "PUT", "/api/record/backup", {})[0] == 403
        saved = json.loads(ask(server, "GET", "/api/record/backup", headers=with_token)[1])
        looked = json.loads(ask(server, "POST", "/api/record/backup/look", saved, with_token)[1])
        assert looked["adds"] is False and looked["found"]["card"]["months"] == shown["months"]
        assert json.loads(ask(server, "PUT", "/api/record/backup", saved, with_token)[1])["card"]["months"] == shown["months"]
        for method, where in (("POST", "/api/record/backup/look"), ("PUT", "/api/record/backup")):
            status, raw = ask(server, method, where, {**saved, "version": 2}, with_token)
            assert (status, json.loads(raw)["code"]) == (400, "bad_backup")
        # What is read without the token says neither the name nor what was done in which month.
        for open_to_all in ("/api/record", "/api/pool"):
            said = json.loads(ask(server, "GET", open_to_all)[1])
            assert not {"did", "front", "months", "name", "card"} & set(said)
    finally:
        server.close()


def test_reads_answer_in_json_and_a_fixed_code_says_what_went_wrong(page):
    server, _ = page
    status, raw = ask(server, "GET", "/api/status", headers={"X-Fjotur-Token": TOKEN})
    assert status == 200 and json.loads(raw) == {"machine": "m"}
    status, raw = ask(server, "GET", "/api/pool", headers={"X-Fjotur-Token": TOKEN})
    assert status == 404 and json.loads(raw) == {"error": "h:1", "code": "not_driver"}


def test_whoever_asks_without_the_token_is_told_nothing_of_this_machine(page):
    server, actions = page
    for path in ("status", "pool", "catalog", "models", "usage", "record", "setup", "jobs", "endpoint", "asks", "batches", "plans/x", "nothing"):
        status, raw = ask(server, "GET", f"/api/{path}")
        assert status == 403 and json.loads(raw)["code"] == "bad_token", path
        assert ask(server, "GET", f"/api/{path}", headers={"X-Fjotur-Token": "guessed"})[0] == 403, path
    assert actions.done == []


def test_another_site_can_neither_change_anything_nor_read_the_key(page):
    server, actions = page
    assert json.loads(ask(server, "POST", "/api/pause")[1])["code"] == "bad_token"
    assert json.loads(ask(server, "GET", "/api/endpoint")[1])["code"] == "bad_token"
    status, raw = ask(server, "POST", "/api/pause", headers={"X-Fjotur-Token": TOKEN, "Origin": "https://evil.example"})
    assert status == 403 and json.loads(raw)["code"] == "bad_origin"
    status, raw = ask(server, "GET", "/api/status", headers={"Host": "evil.example:47315"})  # a name pointed at 127.0.0.1
    assert status == 403 and json.loads(raw)["code"] == "bad_host"
    assert actions.done == []
    status, raw = ask(server, "POST", "/api/pause", headers={"X-Fjotur-Token": TOKEN, "Origin": f"http://127.0.0.1:{server.port}"})
    assert status == 200 and actions.done == ["pause"]
    ask(server, "POST", "/api/models/Qwen%2FQwen2.5-0.5B-Instruct/download", {}, {"X-Fjotur-Token": TOKEN})
    assert actions.done[-1] == ("add", "Qwen/Qwen2.5-0.5B-Instruct")
    assert "access-control-allow-origin" not in str(ask(server, "GET", "/api/status")).lower()


class Entry(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    seen = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Entry.seen.append(self.headers["Authorization"])
        if body.get("busy"):  # every seat taken for too long: told when to come back
            data = json.dumps({"error": {"message": "every seat is taken", "type": "server_error", "code": "busy"}}).encode()
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Retry-After", "240")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for piece in (b"data: {\"a\": 1}\n\n", b"data: [DONE]\n\n"):
                self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
            self.wfile.write(b"0\r\n\r\n")
        else:
            data = json.dumps({"choices": [{"message": {"content": "Paris"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)


def test_the_page_asks_the_entry_through_this_server_which_adds_the_key(tmp_path):
    entry = ThreadingHTTPServer(("127.0.0.1", 0), Entry)
    threading.Thread(target=entry.serve_forever, daemon=True).start()
    (tmp_path / "web").mkdir()
    server = PageServer(Fake(entry=(entry.server_address[1], "the-key")), tmp_path / "web", TOKEN, port=0)
    try:
        status, raw = ask(server, "POST", "/v1/chat/completions", {"messages": []}, {"X-Fjotur-Token": TOKEN})
        assert status == 200 and json.loads(raw)["choices"][0]["message"]["content"] == "Paris"
        status, raw = ask(server, "POST", "/v1/chat/completions", {"stream": True}, {"X-Fjotur-Token": TOKEN})
        assert status == 200 and raw.endswith(b"data: [DONE]\n\n")
        assert Entry.seen == ["Bearer the-key", "Bearer the-key"]
        assert json.loads(ask(server, "POST", "/v1/chat/completions", {})[1])["code"] == "bad_token"
    finally:
        server.close()
        entry.shutdown()


def test_a_busy_entry_is_passed_on_with_when_to_come_back(tmp_path):
    entry = ThreadingHTTPServer(("127.0.0.1", 0), Entry)
    threading.Thread(target=entry.serve_forever, daemon=True).start()
    (tmp_path / "web").mkdir()
    server = PageServer(Fake(entry=(entry.server_address[1], "the-key")), tmp_path / "web", TOKEN, port=0)
    try:
        link = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
        link.request("POST", "/v1/chat/completions", json.dumps({"busy": True}).encode(),
                     {"Host": f"127.0.0.1:{server.port}", "X-Fjotur-Token": TOKEN})
        answer = link.getresponse()
        assert answer.status == 503 and answer.getheader("Retry-After") == "240"
        assert json.loads(answer.read())["error"]["code"] == "busy"
        link.close()
    finally:
        server.close()
        entry.shutdown()


SETTINGS = '''# the driver
machine = "mini"
key_file = "secrets/key"

[front]
model = "Qwen/Qwen2.5-1.5B-Instruct"
layers = 28
meet_port = 47311
http_port = 47312
args = ["--anyone"]   # everyone with a credential

[[unit]]
name = "cpu"
engine = "whole"
memory_gib = 4

[[unit]]
name = "card"
engine = "whole"
device = "cuda"
memory_gib = 8
'''


def actions_on(tmp_path, restarts):
    path = tmp_path / "host.toml"
    path.write_text(SETTINGS)
    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / "key").write_text("k1\n")
    catalog = json.dumps({"models": {"Qwen/Qwen2.5-0.5B-Instruct": {"layers": 24}, "Qwen/Qwen2.5-1.5B-Instruct": {"layers": 28}}})
    return HostActions(path, read_settings(SETTINGS), catalog_text=lambda: catalog, pause_file=tmp_path / "pause", restart=restarts.append), path


def test_a_host_started_with_its_key_in_the_environment_gives_that_key_to_its_page_and_says_it_cannot_make_a_new_one(tmp_path):
    """Settings that name no ``key_file``: the key is the one the host was started with. The page shows it and what
    calls the entry uses it; a new key is not made from the page, since there is no file to write it to, and that
    is said."""
    from fjotur.host.actions import PageError

    path = tmp_path / "host.toml"
    path.write_text(SETTINGS.replace('key_file = "secrets/key"\n', ""))
    settings = read_settings(path.read_text())
    assert settings.key_file is None and settings.front is not None
    restarts = []
    actions = HostActions(path, settings, catalog_text=lambda: "{}", pause_file=tmp_path / "pause", restart=restarts.append,
                          entry_key=lambda: "from the environment")
    assert actions.entry() == (settings.front.http_port, "from the environment")
    assert actions.endpoint()["key"] == "from the environment"
    with pytest.raises(PageError, match="where the host is started"):
        actions.new_key()
    assert restarts == []
    # (without that, as before: the file the settings name, and none is said)
    plain = HostActions(path, settings, catalog_text=lambda: "{}", pause_file=tmp_path / "pause", restart=restarts.append)
    with pytest.raises(PageError, match="name no file"):
        plain.entry()


def test_a_change_from_the_page_is_written_into_the_settings_as_the_owner_would(tmp_path):
    restarts = []
    actions, path = actions_on(tmp_path, restarts)
    actions.set_yield({"away_minutes": 5})
    assert read_settings(path.read_text()).yield_away_s == 300 and restarts == []
    actions.set_yield({"full_screen": False})
    assert not read_settings(path.read_text()).yield_full_screen and restarts == ["how this machine yields changed"]
    actions.set_lend({"units": {"card": {"memory_gib": 10}}})
    units = {u.name: u.memory_gib for u in read_settings(path.read_text()).units}
    assert units == {"cpu": 4.0, "card": 10.0} and "# the driver" in path.read_text()
    with pytest.raises(PageError):
        actions.set_lend({"units": {"phone": {"memory_gib": 1}}})
    with pytest.raises(PageError):
        actions.set_yield({"colour": "blue"})
    actions._set_models([("Qwen/Qwen2.5-1.5B-Instruct", 28), ("Qwen/Qwen2.5-0.5B-Instruct", 24)])
    front = read_settings(path.read_text()).front
    assert front.model == "Qwen/Qwen2.5-1.5B-Instruct" and front.args == ("--anyone", "--also", "Qwen/Qwen2.5-0.5B-Instruct:24")
    actions.remove_model("Qwen/Qwen2.5-1.5B-Instruct")
    front = read_settings(path.read_text()).front
    assert (front.model, front.layers, front.args) == ("Qwen/Qwen2.5-0.5B-Instruct", 24, ("--anyone",))
    with pytest.raises(PageError, match="at least one"):
        actions.remove_model("Qwen/Qwen2.5-0.5B-Instruct")
    old = actions.endpoint()["key"]
    assert actions.new_key()["key"] != old and len(restarts) == 4
    assert (tmp_path / "host.toml.before-page").exists()


def test_a_table_is_added_where_it_is_not_and_keys_are_set_where_they_are():
    text = set_in_section('machine = "m"\n', "[yield]", {"input": False, "away_minutes": 5})
    assert text.endswith("[yield]\ninput = false\naway_minutes = 5\n")
    assert set_in_section(text, "[yield]", {"input": True}).count("input") == 1


def test_the_settings_files_are_found_beside_the_settings_wherever_the_host_starts(tmp_path):
    from fjotur.host.__main__ import with_paths_from

    settings = with_paths_from(read_settings(SETTINGS), tmp_path)
    assert settings.key_file == str((tmp_path / "secrets" / "key").resolve())


def test_the_page_lends_a_unit_the_machine_does_not_lend_yet_and_lends_nothing_of_one_set_to_zero(tmp_path):
    from fjotur.host.plan import Unit

    restarts = []
    actions, path = actions_on(tmp_path, restarts)
    actions.lendable = {"gpu": Unit("gpu", "whole", device="cuda", memory_gib=11.0)}
    actions.set_lend({"units": {"gpu": {"memory_gib": 6}}})
    units = {u.name: (u.engine, u.device, u.memory_gib) for u in read_settings(path.read_text()).units}
    assert units["gpu"] == ("whole", "cuda", 6.0)
    path.write_text(path.read_text() + 'memory_gib_worked_out = 6\n')  # (the last table is the card's just lent)
    assert not next(u for u in read_settings(path.read_text()).units if u.name == "gpu").owner_set
    actions.set_lend({"units": {"gpu": {"memory_gib": 6}}})  # the same amount, said by its owner
    assert next(u for u in read_settings(path.read_text()).units if u.name == "gpu").owner_set
    restarts.pop()
    actions.set_lend({"units": {"cpu": {"memory_gib": 0}}})
    assert [u.name for u in read_settings(path.read_text()).units] == ["card", "gpu"] and len(restarts) == 2
    with pytest.raises(PageError):
        actions.set_lend({"units": {"phone": {"memory_gib": 1}}})


def test_a_member_shows_the_pool_its_host_keeps_and_says_when_it_is_old_or_not_allowed(tmp_path):
    from fjotur import snapshot

    path = tmp_path / "host.toml"
    path.write_text('machine = "mbp"\njoin = "100.64.0.1:47311"\nweights = []\n')
    role, now = ["owner"], [1000.0]
    actions = HostActions(path, read_settings(path.read_text()), catalog_text=lambda: "{}", pause_file=tmp_path / "pause",
                          restart=lambda why: None, role=lambda: role[0], clock=lambda: now[0])
    with pytest.raises(PageError) as raised:
        actions.pool()
    assert raised.value.code == "driver_unreachable"
    snapshot.write(tmp_path / "pool.json", {"models": {}, "via": "mini"})
    now[0] = __import__("time").time()
    assert actions.pool()["via"] == "mini" and actions.pool()["stale"] is False
    assert "lent_most" not in actions.pool()  # no machine is said yet
    snapshot.write(tmp_path / "pool.json", {"models": {}, "via": "mini", "machines": {
        "pc": {"reported_at": now[0], "units": {"pc.cpu": {"does": "model", "memory_bytes": 5}}}}})
    now[0] = __import__("time").time()
    assert actions.pool()["lent_most"] == {"bytes": 5, "from": None, "until": None}
    now[0] += 60
    assert actions.pool()["stale"] is True
    with pytest.raises(PageError) as raised:
        actions.invite("pc")
    assert raised.value.code == "not_driver" and raised.value.more == {"driver": "mini"}
    role[0] = "supplier"
    with pytest.raises(PageError) as raised:
        actions.pool()
    assert raised.value.code == "not_allowed" and raised.value.status == 403


def test_a_page_whose_port_is_held_is_opened_once_the_port_is_free_and_said_once():
    from fjotur.host.page import OpenWhenFree

    now, tries, said = [0.0], [], []

    class Opened:
        url = "http://127.0.0.1:47315/"

    def open_():
        tries.append(now[0])
        if len(tries) < 3:
            raise PermissionError(10013, "An attempt was made to access a socket in a way forbidden")
        return Opened()

    page = OpenWhenFree(open_, lambda: now[0], every=10.0, say=said.append)
    assert page.look() is None and tries == [0.0]
    now[0] = 5.0
    assert page.look() is None and tries == [0.0]  # not before its time
    now[0] = 10.0
    assert page.look() is None and tries == [0.0, 10.0]
    now[0] = 20.0
    assert page.look() is not None and tries == [0.0, 10.0, 20.0]
    now[0] = 30.0
    assert page.look() is not None and len(tries) == 3  # opened: not tried again
    assert len(said) == 2 and "trying again every 10 s" in said[0] and said[1] == "PAGE http://127.0.0.1:47315/"


def test_the_device_catalogs_report_is_run_by_the_owner_and_a_test_cut_short_says_why(page):
    server, actions = page
    signed = {"X-Fjotur-Token": TOKEN}
    status, raw = ask(server, "POST", "/api/catalog/report", {}, signed)
    assert status == 200 and json.loads(raw)["answer_sha256"] == "ab" and ("report", "owner") in actions.done
    assert ask(server, "POST", "/api/catalog/report", {})[0] == 403  # not this page's: it runs a test on the pool
    status, raw = ask(server, "POST", "/api/catalog/report", {}, {**signed, "X-Fjotur-Caller": "busy"})
    assert status == 409 and json.loads(raw)["code"] == "yielded" and json.loads(raw)["next"]


def test_a_snapshot_is_written_when_it_changes_and_every_few_seconds_otherwise(tmp_path):
    from fjotur.snapshot import WhenChanged

    now, written = [0.0], []
    status = WhenChanged(tmp_path / "status.json", stable=lambda d: {**d, "free": None}, heartbeat=10.0, clock=lambda: now[0],
                         writer=lambda path, data: written.append(dict(data)))
    assert status({"state": "running", "free": 1})
    now[0] = 1.0
    assert not status({"state": "running", "free": 2})  # only a figure that moves all the time changed
    assert status({"state": "held", "free": 2})  # what it says changed
    now[0] = 12.0
    assert status({"state": "held", "free": 3})  # nothing changed, but it is time to say it is still current
    assert [w["state"] for w in written] == ["running", "held", "held"]

def test_how_long_a_model_stays_loaded_is_set_from_the_page_and_reaches_the_front(tmp_path):
    from fjotur.host.plan import front_args

    restarts = []
    actions, path = actions_on(tmp_path, restarts)
    assert read_settings(path.read_text()).front.idle_minutes is None  # the front's own default
    assert actions.set_idle({"minutes": 15}) == {"idle_minutes": 15, "restarting": True} and len(restarts) == 1
    front = read_settings(path.read_text()).front
    assert front.idle_minutes == 15 and "--idle-after" in front_args(front) and "900" in front_args(front)
    actions.set_idle({"minutes": 0})
    words = front_args(read_settings(path.read_text()).front)
    assert words[words.index("--idle-after") + 1] == "0"  # let go as soon as it has answered
    for bad in ({"minutes": -1}, {"minutes": "five"}, {"minutes": True}, {}):
        with pytest.raises(PageError):
            actions.set_idle(bad)


def test_a_models_context_is_set_from_the_page_told_to_the_running_front_and_kept_in_the_settings(tmp_path):
    from fjotur.host.plan import front_args

    restarts, told = [], []
    actions, path = actions_on(tmp_path, restarts)
    model = read_settings(path.read_text()).front.model
    actions._tell_front = lambda line: told.append(json.loads(line)) or True
    assert actions.set_context({"model": model, "tokens": 32768}) == {"model": model, "tokens": 32768, "restarting": False}
    assert told == [{"context": {model: 32768}}] and restarts == []
    actions.set_context({"model": model, "tokens": 8192})  # the choice before is replaced, not added to
    words = front_args(read_settings(path.read_text()).front)
    assert words.count("--context-of") == 1 and words[words.index("--context-of") + 1] == f"{model}=8192"
    actions._tell_front = lambda line: False  # no front running to tell: the host starts again, and the front reads it
    assert actions.set_context({"model": model, "tokens": 16384})["restarting"] is True and len(restarts) == 1
    for bad in ({"model": model, "tokens": 5000}, {"model": model, "tokens": True}, {"model": "Qwen/Other", "tokens": 8192},
                {"model": model}, {"tokens": 8192, "other": 1}):
        with pytest.raises(PageError):
            actions.set_context(bad)


def test_how_many_at_once_a_model_takes_is_set_from_the_page_and_one_that_does_not_fit_is_refused(tmp_path):
    from fjotur import snapshot
    from fjotur.host.plan import front_args

    restarts, told = [], []
    actions, path = actions_on(tmp_path, restarts)
    model = read_settings(path.read_text()).front.model
    actions._tell_front = lambda line: told.append(json.loads(line)) or True
    seats_said = lambda: [w for i, w in enumerate(words) if i and words[i - 1] == "--seats-of"]  # noqa: E731
    assert actions.set_seats({"model": model, "seats": 2}) == {"model": model, "seats": 2, "restarting": False} and told == [{"seats": {model: 2}}]
    actions.set_context({"model": model, "tokens": 8192})
    assert actions.set_seats({"model": model, "seats": 1})["restarting"] is False and restarts == []
    words = front_args(read_settings(path.read_text()).front)
    assert seats_said() == [f"{model}=1"] and f"{model}=8192" in words  # in place of the one before, and beside the context
    assert actions.set_seats({"model": model, "seats": None}) == {"model": model, "seats": None, "restarting": True} and len(restarts) == 1
    words = front_args(read_settings(path.read_text()).front)
    assert seats_said() == [f"{model}=auto"]
    snapshot.write(path.parent / "pool.json", {"models": {model: {"seat_choices": {"3": {"fits": False, "why": "no room", "missing": {"pc.card": 5}}, "4": {"fits": True, "kept": 0}}}}})
    as_it_was = path.read_text()
    with pytest.raises(PageError) as refused:
        actions.set_seats({"model": model, "seats": 3})
    assert (refused.value.code, refused.value.status, refused.value.more) == ("does_not_fit", 409, {"missing": {"pc.card": 5}}) and path.read_text() == as_it_was
    for bad in ({"model": model, "seats": 5}, {"model": model, "seats": True}, {"model": model, "seats": 2.0}, {"model": model, "seats": "2"}, {"model": model, "seats": 0}, {"model": "Qwen/Other", "seats": 1}, {"model": model}, {"seats": 1}):
        with pytest.raises(PageError):
            actions.set_seats(bad)


def test_a_batch_is_handed_in_followed_exported_retried_and_deleted_through_the_page(tmp_path):
    import base64

    from fjotur.batch.desk import Desk
    from fjotur.batch.ledger import Ledger
    from fjotur.batch.schedule import Scheduler, Seats, Sent

    actions, _ = actions_on(tmp_path, [])
    model = "Qwen/Qwen2.5-1.5B-Instruct"
    status, raw = ask_page_as(actions, tmp_path, "GET", "/api/batches")
    assert status == 409 and json.loads(raw)["code"] == "not_driver"  # a host that runs no batches says where they are

    def send(body, behind, stopped):
        ok = "王" in body["messages"][-1]["content"]
        content = json.dumps({"甲方": "王", "金額": 1}, ensure_ascii=False) if ok else "?"
        return Sent(200, {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}, ("pc.card",))

    book = Ledger(str(tmp_path / "batches.db"), lambda: 1000.0)
    runs = Scheduler(book, send, lambda: {model: Seats(8)}, clock=lambda: 1000.0, start=lambda run: run())
    actions.batches = Desk(book, runs, lambda requests: None, lambda m: None)
    csv_file = base64.b64encode("甲方,金額\n王,1\n李,2\n".encode()).decode()
    hand = {"model": model, "instruction": "抽出", "shape": {"kind": "fields", "names": ["甲方", "金額"]},
            "files": [{"name": "list.csv", "data": csv_file}]}
    status, raw = ask_page_as(actions, tmp_path, "POST", "/api/batches", hand)
    batch = json.loads(raw)["id"]
    assert status == 200 and json.loads(raw)["counts"]["total"] == 2
    runs.round()
    status, raw = ask_page_as(actions, tmp_path, "GET", f"/api/batches/{batch}")
    assert json.loads(raw)["counts"]["done"] == 1 and json.loads(raw)["counts"]["failed"] == 1
    status, raw = ask_page_as(actions, tmp_path, "GET", f"/api/batches/{batch}/results")
    assert [p["state"] for p in json.loads(raw)["pieces"]] == ["done", "failed"]
    status, raw = ask_page_as(actions, tmp_path, "GET", f"/api/batches/{batch}/export")
    assert status == 200 and raw.decode("utf-8-sig").splitlines()[1].startswith("\"list.csv, row 2\",done,王,1,,plan_")
    pieces = json.loads(ask_page_as(actions, tmp_path, "GET", f"/api/batches/{batch}/results")[1])["pieces"]
    assert [p["code"] for p in pieces] == [None, "not_json"]
    assert all("usage" in p for p in pieces) and pieces[0]["usage"]["seconds"] == 0.0  # what computing each took, through the page
    files = tmp_path / "web"
    server = PageServer(actions, files, TOKEN, port=0)
    try:  # a download by an ordinary link: no headers, the token in the link; without it, refused
        assert ask(server, "GET", f"/api/batches/{batch}/export?token={TOKEN}")[0] == 200
        assert ask(server, "GET", f"/api/batches/{batch}/export?token=wrong")[0] == 403
        assert ask(server, "GET", f"/api/batches/{batch}/export")[0] == 403
        assert ask(server, "GET", f"/api/batches/{batch}?token={TOKEN}")[0] == 403  # only the export is taken by link
    finally:
        server.close()
    assert ask_page_as(actions, tmp_path, "POST", f"/api/batches/{batch}/retry", {"instruction": "抽出,只回 JSON"})[0] == 400
    status, raw = ask_page_as(actions, tmp_path, "POST", f"/api/batches/{batch}/retry", {"instruction": "抽出,只回 JSON", "draft": True})
    draft = json.loads(raw)
    assert status == 200 and draft["diff"]["instruction"] == ["抽出", "抽出,只回 JSON"]
    assert ask_page_as(actions, tmp_path, "GET", f"/api/plans/{draft['plan']}")[0] == 200
    status, raw = ask_page_as(actions, tmp_path, "POST", f"/api/plans/{draft['plan']}/start", {"intent": "redo-1"})
    assert status == 200 and json.loads(raw)["counts"]["waiting"] == 1
    assert json.loads(ask_page_as(actions, tmp_path, "GET", "/api/batches")[1])["batches"][0]["id"] == batch
    assert ask_page_as(actions, tmp_path, "GET", f"/api/batches/{batch}", caller="someone")[0] == 404
    assert ask_page_as(actions, tmp_path, "POST", "/api/batches", {**hand, "model": "other"})[0] == 404
    assert ask_page_as(actions, tmp_path, "POST", "/api/batches", {**hand, "files": [{"name": "a", "data": "@@"}]})[0] == 400
    assert json.loads(ask_page_as(actions, tmp_path, "POST", f"/api/batches/{batch}/cancel")[1])["state"] == "cancelled"
    assert ask_page_as(actions, tmp_path, "DELETE", f"/api/batches/{batch}")[0] == 200
    assert ask_page_as(actions, tmp_path, "GET", f"/api/batches/{batch}")[0] == 404


def ask_page_as(actions, tmp_path, method, path, body=None, caller="owner"):
    files = tmp_path / "web"
    files.mkdir(exist_ok=True)
    server = PageServer(actions, files, TOKEN, port=0)
    try:
        return ask(server, method, path, body, {"X-Fjotur-Token": TOKEN, "X-Fjotur-Caller": caller})
    finally:
        server.close()


def test_command_batches_are_listed_beside_batches_of_asks_and_read_through_the_page(tmp_path):
    from fjotur.batch.desk import Desk
    from fjotur.batch.ledger import Ledger
    from fjotur.batch.schedule import Scheduler, Seats

    class Commands:
        def listed(self, caller):
            return [{"id": "run-abc", "kind": "command", "created_at": 2000.0, "state": "done"}]

        def progress(self, caller, batch):
            from fjotur.job.batches import NotFound
            if batch != "run-abc":
                raise NotFound(f"no batch {batch} of yours")
            return {"id": batch, "kind": "command"}

        def results(self, caller, batch):
            return [{"n": 1, "label": "data/a.txt", "state": "done"}]

    actions, _ = actions_on(tmp_path, [])
    actions.command_batches = Commands()
    status, raw = ask_page_as(actions, tmp_path, "GET", "/api/batches")  # a machine that runs command jobs but no asks
    assert status == 200 and [b["id"] for b in json.loads(raw)["batches"]] == ["run-abc"]
    book = Ledger(str(tmp_path / "batches.db"), lambda: 1000.0)
    runs = Scheduler(book, lambda *a: None, lambda: {"m": Seats(1)}, clock=lambda: 1000.0, start=lambda run: None)
    actions.batches = Desk(book, runs, lambda requests: None, lambda m: None)
    book.create("owner", "m", "x", {"kind": "text"}, {}, [("a", "a")], source="web")
    listed = json.loads(ask_page_as(actions, tmp_path, "GET", "/api/batches")[1])["batches"]
    assert [b["kind"] for b in listed] == ["command", "ask"]  # the newest first
    assert json.loads(ask_page_as(actions, tmp_path, "GET", "/api/batches/run-abc")[1])["kind"] == "command"
    assert json.loads(ask_page_as(actions, tmp_path, "GET", "/api/batches/run-abc/results")[1])["pieces"][0]["label"] == "data/a.txt"
    assert ask_page_as(actions, tmp_path, "GET", "/api/batches/run-nope")[0] == 404
    status, raw = ask_page_as(actions, tmp_path, "POST", "/api/batches/run-abc/retry", {})
    assert status == 400 and "command jobs" in json.loads(raw)["error"]


class Asking(Fake):
    """A machine that is not the driver: its page's questions become asks there, and this one is cut short."""

    asks = object()
    CUT = {"why": "no device that serves this model is here", "held": {"pc": "the owner paused it"}, "held_for": {"pc": "pause"}}

    def start_ask(self, caller, ask, client):
        return {"job_id": "ask-1", "state": "queued"}

    def ask_status(self, caller, job_id, wait, from_char=None, from_thought=None):
        return {"job_id": job_id, "state": "done", **({"text": "Par"[from_char:]} if from_char is not None else {})}

    def ask_result(self, caller, job_id):
        return {"text": "Par", "model": "m", "finish_reason": "interrupted", "interrupted": self.CUT,
                "metrics": {"input_tokens": 7, "output_tokens": 3}}

    def cancel_ask(self, caller, job_id):
        return {}


class Thinking(Asking):
    """The same, and the model thought before it answered."""

    def __init__(self):
        super().__init__()
        self.asked = []

    def start_ask(self, caller, ask, client):
        self.asked.append(ask)
        return super().start_ask(caller, ask, client)

    def ask_status(self, caller, job_id, wait, from_char=None, from_thought=None):
        return {**super().ask_status(caller, job_id, wait, from_char),
                **({"thinking": "Hmm"[from_thought:]} if from_thought is not None else {})}

    def ask_result(self, caller, job_id):
        return {"text": "Par", "thinking": "Hmm", "model": "m", "finish_reason": "stop", "metrics": {"input_tokens": 7, "output_tokens": 6}}


def test_an_ask_cut_short_comes_back_through_the_page_as_the_entry_says_one(tmp_path):
    (tmp_path / "web").mkdir()
    server = PageServer(Asking(), tmp_path / "web", TOKEN, port=0)
    try:
        status, raw = ask(server, "POST", "/v1/chat/completions", {"model": "m", "messages": []}, {"X-Fjotur-Token": TOKEN})
        body = json.loads(raw)
        assert status == 503 and body["error"]["code"] == "interrupted" and body["interrupted"] == Asking.CUT
        assert body["written"] == {"content": "Par"} and body["usage"]["completion_tokens"] == 3
        status, raw = ask(server, "POST", "/v1/chat/completions", {"model": "m", "messages": [], "stream": True},
                          {"X-Fjotur-Token": TOKEN})
        events = [line[6:] for line in raw.decode().split("\n\n") if line.startswith("data: ")]
        assert status == 200 and "[DONE]" not in events and json.loads(events[0])["choices"][0]["delta"]["content"] == "Par"
        assert json.loads(events[-1])["error"]["code"] == "interrupted" and json.loads(events[-1])["interrupted"] == Asking.CUT
    finally:
        server.close()


def test_a_page_that_is_not_on_the_driver_passes_the_thinking_switch_on_and_streams_the_thinking_apart(tmp_path):
    (tmp_path / "web").mkdir()
    actions = Thinking()
    server = PageServer(actions, tmp_path / "web", TOKEN, port=0)
    try:
        status, raw = ask(server, "POST", "/v1/chat/completions", {"model": "m", "messages": [], "stream": True,
                                                                   "chat_template_kwargs": {"enable_thinking": True}},
                          {"X-Fjotur-Token": TOKEN})
        deltas = [json.loads(line[6:])["choices"][0]["delta"] for line in raw.decode().split("\n\n")
                  if line.startswith("data: {") and "choices" in line]
        assert status == 200 and deltas[:2] == [{"reasoning_content": "Hmm"}, {"content": "Par"}]
        status, raw = ask(server, "POST", "/v1/chat/completions", {"model": "m", "messages": []}, {"X-Fjotur-Token": TOKEN})
        assert json.loads(raw)["choices"][0]["message"] == {"role": "assistant", "content": "Par", "reasoning_content": "Hmm"}
        assert [a.get("thinking") for a in actions.asked] == [True, None]
    finally:
        server.close()


class OnTheDriver(Fake):
    """A machine that is not the driver, before the driver's own asks: what crosses between them is the ask as it stands."""

    def __init__(self, asks):
        super().__init__()
        self.asks, self.crossed = asks, []

    def start_ask(self, caller, ask, client):
        self.crossed.append(json.loads(json.dumps(ask)))
        return self.asks.start(caller, self.crossed[-1], client)

    def ask_status(self, caller, job_id, wait, from_char=None, from_thought=None):
        return self.asks.status(caller, job_id, wait, from_char, from_thought)

    def ask_result(self, caller, job_id):
        return self.asks.result(caller, job_id)


@pytest.mark.parametrize("streamed", [True, False])
def test_a_long_answer_asked_from_another_machine_is_whole_with_the_thinking_on(tmp_path, streamed):
    from fjotur.host.asks import Asks

    def entry(body, stopped):  # as the entry does: no limit given, as far as the context goes; here 2,000 thought, 500 answered
        most = body.get("max_tokens", 8192)
        for n in range(min(2500, most)):
            yield {"choices": [{"delta": {"reasoning_content": "h"} if n < 2000 else {"content": "a"}, "finish_reason": None}]}
        yield {"choices": [{"delta": {}, "finish_reason": "stop" if most >= 2500 else "length"}],
               "usage": {"prompt_tokens": 7, "completion_tokens": min(2500, most)}}
    (tmp_path / "web").mkdir()
    actions = OnTheDriver(Asks(tmp_path / "asks", entry))
    server = PageServer(actions, tmp_path / "web", TOKEN, port=0)

    def asked(**more):
        raw = ask(server, "POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "a hard one"}], "stream": streamed,
                                                           "chat_template_kwargs": {"enable_thinking": True}, **more}, {"X-Fjotur-Token": TOKEN})[1]
        if not streamed:
            choice = json.loads(raw)["choices"][0]
            return len(choice["message"].get("reasoning_content", "")), len(choice["message"]["content"]), choice["finish_reason"]
        choices = [json.loads(line[6:])["choices"][0] for line in raw.decode().split("\n\n") if line.startswith("data: {")]
        return (sum(len(c["delta"].get("reasoning_content", "")) for c in choices), sum(len(c["delta"].get("content", "")) for c in choices),
                choices[-1]["finish_reason"])
    try:
        assert asked() == (2000, 500, "stop")
        assert asked(max_tokens=None) == (2000, 500, "stop")
        assert asked(max_tokens=300) == asked(max_completion_tokens=300) == (300, 0, "length")  # one that is asked for holds
        # None given: none is said, not a null, which a driver of an earlier version refuses.
        assert [a.get("max_tokens", "none said") for a in actions.crossed] == ["none said", "none said", 300, 300]
    finally:
        server.close()


class Writing(Asking):
    """An ask on the driver that goes on writing until it is cancelled."""

    def __init__(self):
        super().__init__()
        self.cancelled = threading.Event()

    def ask_status(self, caller, job_id, wait, from_char=None, from_thought=None):
        self.cancelled.wait(0.02)
        return {"job_id": job_id, "state": "cancelled" if self.cancelled.is_set() else "running", "text": "x"}

    def cancel_ask(self, caller, job_id):
        self.cancelled.set()
        return {}


def test_a_page_that_is_not_on_the_driver_stops_the_ask_when_its_reader_goes_away(tmp_path):
    (tmp_path / "web").mkdir()
    actions = Writing()
    server = PageServer(actions, tmp_path / "web", TOKEN, port=0)
    try:
        link = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
        link.request("POST", "/v1/chat/completions", json.dumps({"model": "m", "messages": [], "stream": True}).encode(),
                     {"Host": f"127.0.0.1:{server.port}", "X-Fjotur-Token": TOKEN})
        answer = link.getresponse()
        assert b"data: " in answer.read1(4096)  # it writes
        link.close()  # the page's stop: it goes away
        assert actions.cancelled.wait(10)
    finally:
        server.close()


def test_a_machine_is_renamed_from_its_own_page_by_way_of_the_pools_meeting_point(tmp_path):
    import dataclasses

    from fjotur import members
    from fjotur.host.page import PageError
    from fjotur.members import Members
    from fjotur.transport import MeetingPoint

    folder = tmp_path / "pool"
    members.create(folder)
    point = MeetingPoint(None, members=Members(folder))
    try:
        at = f"127.0.0.1:{point.address[1]}"
        credential, _ = members.take_invite(members.invite(folder, "mbp", at))
        (tmp_path / "credential.json").write_text(json.dumps(credential.to_json()))
        actions, _ = actions_on(tmp_path, [])
        actions.settings = dataclasses.replace(actions.settings, join=at, credential_file="credential.json")
        renamed = []
        actions._renamed = lambda: renamed.append(True)
        assert actions.rename("mbp", {"display_name": "書房的 Mac"}) == {"machine": "mbp", "display_name": "書房的 Mac"}
        assert Members(folder).names() == {"mbp": "書房的 Mac"} and renamed == [True]  # the pool is asked again at once
        for body, code in (({"name": "x"}, "bad_request"), ({"display_name": "a\tb"}, "bad_request")):
            with pytest.raises(PageError) as raised:
                actions.rename("mbp", body)
            assert raised.value.code == code
        with pytest.raises(PageError) as raised:
            actions.rename("nobody", {"display_name": "x"})
        assert raised.value.code == "refused"
    finally:
        point.close()
    with pytest.raises(PageError) as raised:  # the driver cannot be reached: said, and nothing changes
        actions.rename("mbp", {"display_name": "y"})
    assert raised.value.code == "unreachable" and Members(folder).names() == {"mbp": "書房的 Mac"}


def test_the_drivers_owner_renames_any_machine_and_the_driver_itself_from_the_drivers_page(tmp_path):
    import dataclasses

    from fjotur import members
    from fjotur.host.page import PageError
    from fjotur.host.plan import PoolSettings
    from fjotur.members import Members

    members.create(tmp_path / "pool")
    text = members.invite(tmp_path / "pool", "mbp", "127.0.0.1:1")
    Members(tmp_path / "pool").join("j:" + members.decode_invite(text)["c"])  # mbp is a member; the driver has no credential
    actions, _ = actions_on(tmp_path, [])
    actions.settings = dataclasses.replace(actions.settings, machine="mini", pool=PoolSettings(folder="pool"))
    assert actions.rename("mini", {"display_name": "客廳的 mini"}) == {"machine": "mini", "display_name": "客廳的 mini"}
    assert actions.rename("mbp", {"display_name": "書房的 Mac"})["display_name"] == "書房的 Mac"
    assert Members(tmp_path / "pool").names() == {"mini": "客廳的 mini", "mbp": "書房的 Mac"}
    with pytest.raises(PageError) as raised:
        actions.rename("nobody", {"display_name": "x"})
    assert raised.value.code == "refused"


def test_a_machine_taken_out_is_told_so_and_not_shown_the_pool_as_it_was(tmp_path):
    import dataclasses

    from fjotur import snapshot
    from fjotur.app import status_lines
    from fjotur.host.page import PageError

    actions, path = actions_on(tmp_path, [])
    actions.settings = dataclasses.replace(actions.settings, front=None, join="mini:47311")
    snapshot.write(tmp_path / "pool.json", {"models": {}, "machines": {"mini": {}}, "via": "mini"})
    status = {"machine": "mbp", "join": "mini:47311", "driver": False, "taken_out": True}
    snapshot.write(tmp_path / "status.json", status)
    with pytest.raises(PageError) as raised:
        actions.pool()
    assert (raised.value.code, raised.value.status, raised.value.more) == ("taken_out", 409, {"driver": "mini"})
    assert any("taken out of its pool" in line and "fjotur invite" in line for line in status_lines(status, 1.0, path))
    snapshot.write(tmp_path / "status.json", {**status, "taken_out": False})  # known again
    assert actions.pool()["via"] == "mini"
    assert not any("taken out" in line for line in status_lines({**status, "taken_out": False}, 1.0, path))


def test_the_drivers_owner_takes_a_machine_out_from_the_page_and_never_the_driver(tmp_path):
    import dataclasses

    from fjotur import members
    from fjotur.host.page import PageError
    from fjotur.host.plan import Front, PoolSettings
    from fjotur.members import Members

    members.create(tmp_path / "pool")
    text = members.invite(tmp_path / "pool", "mbp", "127.0.0.1:1")
    credential = Members(tmp_path / "pool").join("j:" + members.decode_invite(text)["c"])
    actions, _ = actions_on(tmp_path, [])
    actions.settings = dataclasses.replace(actions.settings, machine="mini", pool=PoolSettings(folder="pool"), front=None, join="mini:47311")
    with pytest.raises(PageError) as raised:  # asked of a machine that does not drive the pool
        actions.remove_machine("mbp")
    assert raised.value.code == "not_driver" and Members(tmp_path / "pool").machines() == {"mbp"}
    actions.settings = dataclasses.replace(actions.settings, front=Front(model="m", layers=2, meet_port=1, http_port=2), join=None)
    for name, code in (("mini", "is_driver"), ("nobody", "not_found")):
        with pytest.raises(PageError) as raised:
            actions.remove_machine(name)
        assert raised.value.code == code
    assert actions.remove_machine("mbp") == {"machine": "mbp", "removed": True} and credential
    assert Members(tmp_path / "pool").machines() == set()
    with pytest.raises(PageError) as raised:  # twice
        actions.remove_machine("mbp")
    assert raised.value.code == "not_found"


def test_how_much_memory_the_owner_keeps_and_who_gives_way_first_are_set_from_the_page_at_once(tmp_path):
    from fjotur.host.page import PageError

    class Memory:
        changed = {}

        def change(self, **values):
            self.changed.update(values)

    restarts = []
    actions, path = actions_on(tmp_path, restarts)
    actions.memory = memory = Memory()
    answer = actions.set_yield({"keep_free_gib": 8, "lend_at_most_gib": 30, "short_of_memory": "stop_commands"})
    assert answer["restarting"] is False and restarts == []
    settings = read_settings(path.read_text())
    assert (settings.keep_free_gib, settings.lend_at_most_gib, settings.short_of_memory) == (8.0, 30.0, "stop_commands")
    assert memory.changed == {"keep_free_gib": 8, "lend_at_most_gib": 30, "short_of_memory": "stop_commands"}
    assert actions.set_yield({"lend_at_most_gib": None})["yield"] == {"lend_at_most_gib": None}
    assert read_settings(path.read_text()).lend_at_most_gib is None and memory.changed["lend_at_most_gib"] is None
    for body in ({"short_of_memory": "sometimes"}, {"keep_free_gib": -1}, {"keep_free_gib": "8"}, {"keep_free_gib": float("nan")},
                 {"lend_at_most_gib": float("inf")}):
        with pytest.raises(PageError) as raised:
            actions.set_yield(body)
        assert raised.value.code == "bad_request"
    # Not all the machine has or more, which would lend nothing and say no word of it.
    memory.reading, before = types.SimpleNamespace(total_bytes=16 * 2**30), path.read_text()
    for keep in (16, 1600):
        with pytest.raises(PageError, match="all of this machine's memory"):
            actions.set_yield({"keep_free_gib": keep})
    assert path.read_text() == before and actions.set_yield({"keep_free_gib": 15.5}) and read_settings(path.read_text()).keep_free_gib == 15.5


def test_settings_say_what_the_owner_keeps_or_leave_it_to_the_machine():
    from fjotur.host.plan import keep_free_default

    assert read_settings(SETTINGS).keep_free_gib is None and read_settings(SETTINGS).short_of_memory == "by_busy"
    assert keep_free_default(16 * 2**30) == 4.0 and keep_free_default(64 * 2**30) == 12.8
    with pytest.raises(ValueError):
        read_settings(SETTINGS + '\n[yield]\nshort_of_memory = "never"\n')


class TooBusy(Asking):
    """A machine that is not the driver, whose ask the pool was too busy to take."""

    def ask_result(self, caller, job_id):
        raise PageError("busy", "every seat is taken", 503, retry_after=240)


def test_an_ask_the_pool_was_too_busy_for_says_through_the_page_when_to_send_it_again(tmp_path):
    (tmp_path / "web").mkdir()
    server = PageServer(TooBusy(), tmp_path / "web", TOKEN, port=0)
    try:
        link = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
        link.request("POST", "/v1/chat/completions", json.dumps({"model": "m", "messages": []}).encode(),
                     {"Host": f"127.0.0.1:{server.port}", "X-Fjotur-Token": TOKEN})
        answer = link.getresponse()
        body = json.loads(answer.read())
        link.close()
        assert answer.status == 503 and answer.getheader("Retry-After") == "240"
        assert body["code"] == "busy" and body["retry_after"] == 240
        status, raw = ask(server, "POST", "/v1/chat/completions", {"model": "m", "messages": [], "stream": True},
                          {"X-Fjotur-Token": TOKEN})
        events = [line[6:] for line in raw.decode().split("\n\n") if line.startswith("data: ")]
        last = json.loads(events[-1])["error"]
        assert last["code"] == "busy" and last["retry_after"] == 240
    finally:
        server.close()



class Counting(Asking):
    """A machine that is not the driver, whose ask has written three tokens by the time the page looks."""

    def ask_status(self, caller, job_id, wait, from_char=None, from_thought=None):
        return {**super().ask_status(caller, job_id, wait, from_char), "written_tokens": 3}

    def ask_result(self, caller, job_id):
        return {"text": "Par", "model": "m", "finish_reason": "stop", "metrics": {"input_tokens": 7, "output_tokens": 3}}


def test_each_piece_passed_on_from_an_ask_says_how_many_tokens_are_written_so_far(tmp_path):
    (tmp_path / "web").mkdir()
    server = PageServer(Counting(), tmp_path / "web", TOKEN, port=0)
    try:
        status, raw = ask(server, "POST", "/v1/chat/completions", {"model": "m", "messages": [], "stream": True},
                          {"X-Fjotur-Token": TOKEN})
        events = [json.loads(line[6:]) for line in raw.decode().split("\n\n") if line.startswith("data: {")]
        piece = next(e for e in events if e.get("choices") and e["choices"][0]["delta"].get("content"))
        assert status == 200 and piece["choices"][0]["delta"]["content"] == "Par" and piece["written_tokens"] == 3
    finally:
        server.close()


def test_the_batches_token_opens_only_the_batches_and_only_under_the_names_its_program_gives(tmp_path):
    import base64

    from fjotur.batch.desk import Desk
    from fjotur.batch.ledger import Ledger
    from fjotur.batch.schedule import Scheduler, Seats

    actions, _ = actions_on(tmp_path, [])
    model = "Qwen/Qwen2.5-1.5B-Instruct"
    book = Ledger(str(tmp_path / "batches.db"), lambda: 1000.0)
    runs = Scheduler(book, lambda body, behind, stopped: None, lambda: {model: Seats(8)}, clock=lambda: 1000.0, start=lambda run: None)
    actions.batches = Desk(book, runs, lambda requests: None, lambda m: None)
    hand = {"model": model, "instruction": "整理", "shape": {"kind": "text"},
            "files": [{"name": "a.txt", "data": base64.b64encode("一份".encode()).decode()}]}
    files = tmp_path / "web"
    files.mkdir(exist_ok=True)
    server = PageServer(actions, files, TOKEN, port=0, batches_token="b4tches")
    try:
        def as_program(method, path, body=None, caller="alice"):
            return ask(server, method, path, body, {"X-Fjotur-Token": "b4tches", **({"X-Fjotur-Caller": caller} if caller else {})})

        status, raw = as_program("POST", "/api/batches", hand)
        assert status == 200
        hers = json.loads(raw)["id"]
        mine = json.loads(ask(server, "POST", "/api/batches", hand, {"X-Fjotur-Token": TOKEN})[1])["id"]  # the owner's own, from the page
        # each name the program gives is a caller of its own, apart from the owner and from every machine of the pool
        assert [b["id"] for b in json.loads(as_program("GET", "/api/batches")[1])["batches"]] == [hers]
        assert as_program("GET", f"/api/batches/{mine}")[0] == 404
        assert as_program("GET", f"/api/batches/{hers}", caller="bob")[0] == 404
        assert ask(server, "GET", f"/api/batches/{hers}", None, {"X-Fjotur-Token": TOKEN})[0] == 404  # the owner's page lists its own
        assert ask(server, "GET", f"/api/batches/{hers}", None, {"X-Fjotur-Token": TOKEN, "X-Fjotur-Caller": "local:alice"})[0] == 200
        # it names who every request is for, in a name that cannot pass for the owner or a machine's member
        for caller in (None, "owner.x", "local:alice", "", "a" * 41):
            status, raw = as_program("GET", "/api/batches", caller=caller)
            assert status == 400 and json.loads(raw)["code"] == "bad_caller"
        assert as_program("GET", "/api/batches", caller="owner")[0] == 200  # "local:owner", not the owner
        assert json.loads(as_program("GET", "/api/batches", caller="owner")[1])["batches"] == []
        # nothing but the batches and their plans: not the key, the entry, the asks, a setting or the pool's membership
        for method, path in (("GET", "/api/endpoint"), ("POST", "/api/endpoint/key"), ("POST", "/v1/chat/completions"),
                             ("GET", "/api/asks"), ("POST", "/api/asks"), ("POST", "/api/pause"), ("PUT", "/api/idle"),
                             ("POST", "/api/invite"), ("POST", "/api/leave"), ("POST", "/api/catalog/report"),
                             ("GET", "/api/batchesX"), ("POST", "/api/plansX/start")):
            status, raw = as_program(method, path, {})
            assert status == 403 and json.loads(raw)["code"] == "bad_token", (method, path)
        assert ask(server, "GET", f"/api/batches/{hers}/export?token=b4tches")[0] == 403  # a link opens with the page's token only
        # what the program proposes and approves is recorded as the name it gave, never as the owner's
        approved = json.loads(as_program("GET", f"/api/plans/{json.loads(as_program('GET', f'/api/batches/{hers}')[1])['plan']}")[1])
        assert approved["proposed_by"] == "local:alice"
        assert book._read("SELECT by_ FROM approvals WHERE batch = ?", (hers,))[0]["by_"] == "local:alice"
        assert as_program("POST", f"/api/batches/{hers}/cancel")[0] == 200
        status, raw = as_program("DELETE", f"/api/batches/{hers}")
        assert status == 403 and json.loads(raw)["code"] == "bad_token"  # the record stays: deleting is the owner's
    finally:
        server.close()
    without = PageServer(actions, files, TOKEN, port=0)  # a host with no batches' token: it opens nothing
    try:
        assert ask(without, "GET", "/api/batches", None, {"X-Fjotur-Token": "", "X-Fjotur-Caller": "alice"})[0] == 403
    finally:
        without.close()


def test_the_models_list_names_only_the_served_models_and_how_loaded_each_is_and_nothing_of_the_machines(tmp_path):
    from fjotur import snapshot

    actions, _ = actions_on(tmp_path, [])
    snapshot.write(tmp_path / "pool.json", {
        "machines": [{"name": "pc", "units": ["pc.card"]}],
        "models": {"Qwen/Qwen2.5-1.5B-Instruct": {"warmth": {"state": "warm", "idle_after_s": 900}, "devices": ["pc.card"],
                                                  "context": 8192, "served": {"pc.card": 1}},
                   "Someone/else": {"warmth": {"state": "cold"}}}})
    # the catalog's other model is not served, nor is one the pool view still names: only what the pool serves
    assert actions.models() == {"models": [{"id": "Qwen/Qwen2.5-1.5B-Instruct", "state": "warm"}]}
    (tmp_path / "pool.json").unlink()
    assert actions.models() == {"models": [{"id": "Qwen/Qwen2.5-1.5B-Instruct", "state": None}]}  # before the front said


def _serving_pool(tmp_path, *, working=False, lent_gib=12.0, file_bytes=None):
    """The pool's view and this machine's status as a switch reads them: a model answering or not, the machines' units
    lending ``lent_gib`` together, and the 0.5B file in the whole-number folder (``file_bytes``: None, none there)."""
    whole = tmp_path / "whole"
    whole.mkdir(exist_ok=True)
    if file_bytes is not None:
        (whole / "small.npz").write_bytes(b"x" * file_bytes)
    (tmp_path / "status.json").write_text(json.dumps({"whole_folder": str(whole)}))
    (tmp_path / "pool.json").write_text(json.dumps({
        "models": {"Qwen/Qwen2.5-1.5B-Instruct": {"working": working}},
        "machines": {"mini": {"units": {"mini.cpu": {"does": "model", "memory_bytes": int(lent_gib * 2**30)},
                                        "mini.commands": {"does": "commands", "memory_bytes": 2**40}}}}}))


def serving_actions(tmp_path, restarts, size=1000):
    from fjotur.host.serving import ServeChange

    actions, path = actions_on(tmp_path, restarts)
    catalog = json.dumps({"models": {"Qwen/Qwen2.5-0.5B-Instruct": {"layers": 24, "whole": {"path": "small.npz", "size": size}},
                                     "Qwen/Qwen2.5-1.5B-Instruct": {"layers": 28}}})
    actions._catalog = lambda: catalog
    clock = [1000.0]
    actions.serve_change = ServeChange(tmp_path / "serve_change.json", lambda: clock[0])
    return actions, path, clock


def test_a_pool_on_one_machine_does_not_switch_to_a_model_its_host_would_stop_for_the_owners_memory(tmp_path):
    from fjotur.host.memory import GIB, Lending
    from fjotur.host.memory_now import Reading

    class Free:
        available = 8.2  # a 16 GiB machine at rest: 4 kept, and a model of 4.5 GiB looked to need 5.5

        def now(self):
            return Reading(16 * GIB, int(self.available * GIB), "normal")

        def holds(self, pid):
            return int(0.3 * GIB)  # what the model served now has of its own: given back as it goes

    restarts, free = [], Free()
    actions, path, _ = serving_actions(tmp_path, restarts, size=int(4.5 * GIB))
    actions.memory = Lending(free, {"mini.cpu": 6 * GIB}, (), lambda *_: True, lambda _: 1, say=lambda line: None)
    before = path.read_text()
    _serving_pool(tmp_path, lent_gib=6.0)
    with open(tmp_path / "whole" / "small.npz", "wb") as f:
        f.truncate(int(4.5 * GIB))
    actions.memory.look()
    with pytest.raises(PageError) as refused:
        actions.serve({"model": "Qwen/Qwen2.5-0.5B-Instruct"})
    assert refused.value.code == "does_not_fit" and refused.value.more["short_gib"] == 1.5 and restarts == []  # 5.5 + 4 + 0.5 - 8.5
    pool = json.loads((tmp_path / "pool.json").read_text())
    pool["machines"]["pc"] = {"units": {"pc.card": {"does": "model", "memory_bytes": 8 * GIB}}}
    (tmp_path / "pool.json").write_text(json.dumps(pool))
    assert actions.serve({"model": "Qwen/Qwen2.5-0.5B-Instruct"})["restarting"]  # another machine lends too: it may hold it
    _serving_pool(tmp_path, lent_gib=6.0)
    free.available = 9.8
    actions.memory.look()
    assert actions.memory.lacks_for({"m": int(4.5 * GIB), "larger": int(5.5 * GIB)}) == {"m": 0.0, "larger": 0.4}  # (no more than is lent: 6)
    assert actions.status()["would_lack_gib"] == {"Qwen/Qwen2.5-0.5B-Instruct": 0.0}  # as a switch to it would be weighed
    path.write_text(before)  # the model before is served again
    actions.memory.out["mini.cpu"] = 0.0  # out for memory, so not in the front's view: it is this machine's all the same
    (tmp_path / "pool.json").write_text(json.dumps({"machines": {}, "models": {}}))
    free.available = 8.2
    actions.memory.look()
    assert actions.status()["would_lack_gib"] == {"Qwen/Qwen2.5-0.5B-Instruct": 1.8}  # (it holds nothing to give back)
    with pytest.raises(PageError) as refused:
        actions.serve({"model": "Qwen/Qwen2.5-0.5B-Instruct"})
    assert refused.value.more == {"needs_gib": 5.0, "lent_gib": 6.0, "short_gib": 1.8, "can_anyway": True}


SMALL, BEFORE = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"


def switched_anyway(tmp_path):
    """A pool of one 16 GiB machine whose owner has asked for a model it has too little free memory for, knowing it."""
    from fjotur.host.memory import GIB, Lending
    from fjotur.host.memory_now import Reading

    class Free:
        available = 8.2

        def now(self):
            return Reading(16 * GIB, int(self.available * GIB), "normal")

        def holds(self, pid):
            return 0

    restarts, free = [], Free()
    actions, path, clock = serving_actions(tmp_path, restarts, size=int(4.5 * GIB))
    actions.memory = Lending(free, {"mini.cpu": 6 * GIB}, (), lambda *_: True, lambda _: 1, clock=lambda: clock[0], say=lambda line: None)
    actions.memory.files = {"mini.cpu": int(4.5 * GIB)}  # as the host tells it once the files are here
    _serving_pool(tmp_path, lent_gib=6.0)
    with open(tmp_path / "whole" / "small.npz", "wb") as f:
        f.truncate(int(4.5 * GIB))
    actions.memory.look()
    with pytest.raises(PageError) as refused:
        actions.serve({"model": SMALL})
    assert refused.value.code == "does_not_fit" and refused.value.more["can_anyway"] is True and restarts == []
    assert actions.serve({"model": SMALL, "anyway": True})["restarting"] and len(restarts) == 1
    actions.settings = read_settings(path.read_text())
    actions.serve_change.started()
    return actions, path, clock, free


def test_whoever_switched_anyway_sees_what_is_waited_for_and_can_go_back_at_once(tmp_path):
    actions, path, clock, free = switched_anyway(tmp_path)
    assert "waiting" not in actions.status()["serve_change"]
    for _ in range(4):
        clock[0] += 5
        actions.memory.look()
    waiting = actions.status()["serve_change"]["waiting"]
    assert waiting["units"] == ["mini.cpu"] and waiting["lacks_gib"] == 1.8 and waiting["why"]["code"] == "below_keep" and waiting["back_after_s"] > 0
    # out, its units are not in the front's view, and a question waits for the new model: back all the same
    (tmp_path / "pool.json").write_text(json.dumps({"machines": {}, "models": {SMALL: {"working": True}}}))
    known = json.loads(actions._catalog())
    known["models"][BEFORE]["whole"] = {"path": "before.npz", "size": 1000}
    actions._catalog = lambda: json.dumps(known)
    (tmp_path / "whole" / "before.npz").write_bytes(b"x" * 1000)
    free.available = 1.0
    actions.memory.look()
    assert actions.serve({"model": BEFORE}) == {"model": BEFORE, "was": SMALL, "restarting": True}
    assert read_settings(path.read_text()).front.model == BEFORE


def test_a_switch_made_anyway_is_still_its_owners_after_the_host_has_started_again(tmp_path):
    from fjotur.host.serving import ServeChange

    actions, _, clock, _ = switched_anyway(tmp_path)
    actions.serve_change.heard("front", "CANNOT SERVE: no machine lends")
    for _ in range(200):  # waiting for memory longer than any switch is given
        clock[0] += 20
        assert actions.serve_change.overdue(aside=True) is None
    for _ in range(6):  # more starts than a switch is given, each a night later
        clock[0] += 40000
        after = ServeChange(tmp_path / "serve_change.json", lambda: clock[0])
        assert after.started() is None and after.overdue() is None
        clock[0] += 200
        assert after.overdue() is None  # loading, and not yet short of memory
        assert after.overdue(aside=True) is None and after.loading()


def test_a_switch_made_anyway_goes_back_where_it_is_not_memory_that_keeps_it_from_being_served(tmp_path):
    actions, _, clock, _ = switched_anyway(tmp_path)
    change = actions.serve_change
    change.heard("front", "CANNOT SERVE: its file is broken")
    clock[0] += 299
    assert change.overdue() is None
    clock[0] += 2
    assert "broken" in change.overdue()
    change._write({**change.read(), "cannot_since": clock[0], "code": None})  # and after a time without memory, once that is there
    assert change.overdue(aside=True) is None
    clock[0] += 299
    assert change.overdue() is None
    clock[0] += 2
    assert "broken" in change.overdue()
    for _ in range(3):
        change.started()
    assert "started" in (change.started() or "")  # a host that starts over and over without ever waiting for memory


def test_a_pool_switches_to_another_model_only_once_nothing_is_answered_its_file_is_here_and_its_machines_hold_it(tmp_path):
    restarts = []
    actions, path, clock = serving_actions(tmp_path, restarts)
    with pytest.raises(PageError) as refused:
        actions.serve({"model": "o/none"})
    assert refused.value.code == "unknown_model" and refused.value.status == 404 and "Qwen/Qwen2.5-0.5B-Instruct" in refused.value.more["available"]
    _serving_pool(tmp_path, working=True, file_bytes=1000)
    with pytest.raises(PageError) as refused:
        actions.serve({"model": "Qwen/Qwen2.5-0.5B-Instruct"})
    assert refused.value.code == "busy" and refused.value.more == {"requests": 1, "batches": []}

    class Batches:
        def open_batches(self):
            return ["batch_1"]

    actions.batches = Batches()
    _serving_pool(tmp_path, file_bytes=1000)
    with pytest.raises(PageError) as refused:
        actions.serve({"model": "Qwen/Qwen2.5-0.5B-Instruct"})
    assert refused.value.code == "busy" and refused.value.more == {"requests": 0, "batches": ["batch_1"]}
    actions.batches = None
    _serving_pool(tmp_path, file_bytes=999)  # not whole: not downloaded yet
    with pytest.raises(PageError) as refused:
        actions.serve({"model": "Qwen/Qwen2.5-0.5B-Instruct"})
    assert refused.value.code == "not_downloaded" and refused.value.more["download"] == "POST /api/models/Qwen/Qwen2.5-0.5B-Instruct/download"
    size_was = actions._catalog
    (tmp_path / "big").mkdir()
    big, _, _ = serving_actions(tmp_path / "big", [], size=int(0.9 * 2**30))  # 0.9 GiB of weights: 1 GiB lent to hold them
    actions._catalog = big._catalog
    with open(tmp_path / "whole" / "small.npz", "wb") as f:
        f.truncate(int(0.9 * 2**30))
    _serving_pool(tmp_path, lent_gib=0.5)  # the units lend less than the weights over what placement fills of them
    with pytest.raises(PageError) as refused:
        actions.serve({"model": "Qwen/Qwen2.5-0.5B-Instruct"})
    assert refused.value.code == "does_not_fit" and refused.value.more == {"needs_gib": 1.0, "lent_gib": 0.5, "short_gib": 0.5}
    with pytest.raises(PageError) as refused:  # what cannot be held at all is refused however it is asked
        actions.serve({"model": "Qwen/Qwen2.5-0.5B-Instruct", "anyway": True})
    assert refused.value.code == "does_not_fit" and restarts == []
    actions._catalog = size_was
    assert restarts == [] and actions.status()["serve_change"] is None  # nothing changed by a refusal

    _serving_pool(tmp_path, file_bytes=1000)
    assert actions.serve({"model": "Qwen/Qwen2.5-0.5B-Instruct"}) == {"model": "Qwen/Qwen2.5-0.5B-Instruct", "was": "Qwen/Qwen2.5-1.5B-Instruct", "restarting": True}
    front = read_settings(path.read_text()).front
    assert (front.model, front.layers, front.args) == ("Qwen/Qwen2.5-0.5B-Instruct", 24, ("--anyone",)) and len(restarts) == 1
    assert actions.status()["serve_change"] == {"to": "Qwen/Qwen2.5-0.5B-Instruct", "from": "Qwen/Qwen2.5-1.5B-Instruct",
                                                "state": "loading", "at": 1000.0, "why": None, "code": None, "missing": None}
    assert actions.serve({"model": "Qwen/Qwen2.5-0.5B-Instruct"})["restarting"] is False and len(restarts) == 1
    actions.serve_change.heard("front", "PLACED 24 layers on mini.cpu")
    assert actions.status()["serve_change"]["state"] == "served" and actions.go_back("too late") is False


def test_a_model_newly_served_is_given_the_length_the_catalog_says_and_a_chosen_one_waits_for_its_model(tmp_path):
    from fjotur.front import contexts_of
    from fjotur.host.plan import front_args

    actions, path = actions_on(tmp_path, [])
    short, long = "Qwen/Qwen2.5-14B-Instruct", "Qwen/Qwen3.5-4B"
    actions._catalog = lambda: json.dumps({"models": {"Qwen/Qwen2.5-1.5B-Instruct": {"layers": 28, "context": 8192}, short: {"layers": 48, "context": 2048},
                                                      long: {"layers": 32, "context": 8192}, "o/unsaid": {"layers": 2}}})
    lengths = lambda: contexts_of([m for m, _ in actions._models()], [w for w, before in zip(words()[1:], words()) if before == "--context-of"], 1)  # noqa: E731
    words = lambda: front_args(read_settings(path.read_text()).front)  # noqa: E731 - as the front is started
    actions._set_models([*actions._models(), (long, 32)])  # the one served already keeps what the settings give it
    assert lengths() == {"Qwen/Qwen2.5-1.5B-Instruct": 1, long: 8192}
    actions.set_context({"model": long, "tokens": 32768})
    actions._set_models([*actions._models(), ("o/unsaid", 2)])
    assert lengths() == {"Qwen/Qwen2.5-1.5B-Instruct": 1, long: 32768, "o/unsaid": 1}  # what its owner chose stands
    actions._set_models([(short, 48)])  # in place of them all: the front refuses a length for a model it does not serve
    assert lengths() == {short: 2048} and f"{long}=32768" not in words() and f"{long}=32768" in path.read_text()
    actions._set_models([(long, 32)])
    assert lengths() == {long: 32768}
    path.write_text(path.read_text().replace('"--anyone"', f'"--anyone", "--compute-dtype", "{short}=float16", "--compute-dtype", "{long}=float32"'))
    assert f"{short}=float16" not in words() and words()[words().index("--compute-dtype") + 1] == f"{long}=float32"  # the same of the other option that names a model


def test_a_length_for_a_model_this_version_does_not_have_is_said_in_the_log_and_one_for_a_model_that_waits_is_not():
    from fjotur.host.plan import Front, args_for_served, unknown_left_out

    front = Front("o/served", 2, 47399, 47398, args=("--anyone", "--also", "o/second:3", "--context-of", "o/second=4096", "--context-of", "o/waits=8192",
                                       "--context-of", "o/mistyped=8192", "--compute-dtype", "float16"))
    assert args_for_served(front) == ("--anyone", "--also", "o/second:3", "--context-of", "o/second=4096")
    assert unknown_left_out(front, {"o/served", "o/second", "o/waits"}) == (
        "--context-of o/mistyped=8192 is left out: this version has no model o/mistyped",
        "--compute-dtype float16 is left out: it names no model (MODEL=VALUE)")


def test_how_much_more_would_have_to_be_lent_is_said_with_why_a_switch_went_back(tmp_path):
    actions, path, clock = serving_actions(tmp_path, [])
    _serving_pool(tmp_path, file_bytes=1000)
    small = "Qwen/Qwen2.5-0.5B-Instruct"
    actions.serve({"model": small})
    (tmp_path / "pool.json").write_text(json.dumps({"models": {small: {"missing": {"lend_more": {"pc.card": 2**31, "mini.cpu": 2**29}, "another_machine": 3 * 2**30}}}}))
    assert actions.go_back("does not fit however it is cut")
    assert actions.status()["serve_change"]["why"] == ("it would fit if you lend 0.5 GiB more on mini.cpu, or lend 2.0 GiB more on pc.card, "
                                                       "or add a machine that lends 3.0 GiB: does not fit however it is cut")
    assert actions.status()["serve_change"]["missing"] == {"lend_more": {"pc.card": 2**31, "mini.cpu": 2**29}, "another_machine": 3 * 2**30}  # for a page to say in its own language
    assert actions.status()["serve_change"]["code"] == "no_room"
    change = actions.serve_change
    for code, wait in (("cannot", 301), ("timeout", 1801), ("starts", 0)):
        change.begin(small, "a", {"model": "a", "layers": 1, "args": []})
        if code == "cannot":
            (tmp_path / "pool.json").write_text(json.dumps({"models": {}}))
            change.heard("front", "CANNOT SERVE: no device begins it")
        else:
            (tmp_path / "pool.json").write_text(json.dumps({"models": {small: {"missing": {"another_machine": 2**30}}}}))
        clock[0] += wait
        why = change.overdue() if wait else [change.started() for _ in range(4)][-1]
        assert why and actions.go_back(why)
        said = actions.status()["serve_change"]
        assert (said["code"], said["missing"], said["why"]) == (code, None, why)


def test_a_switch_the_front_cannot_lay_out_goes_back_to_the_model_before():
    import tempfile

    restarts = []
    with tempfile.TemporaryDirectory() as folder:
        tmp_path = pathlib.Path(folder)
        actions, path, clock = serving_actions(tmp_path, restarts)
        _serving_pool(tmp_path, file_bytes=1000)
        before = path.read_text()
        actions.serve({"model": "Qwen/Qwen2.5-0.5B-Instruct"})
        change = actions.serve_change
        assert change.started() is None  # the host started again for it
        change.heard("front", "CANNOT SERVE: does not fit however it is cut")  # a layout before every machine came
        clock[0] += 200
        assert change.overdue() is None
        change.heard("front", "PLACED 20 layers on mini.cpu, then 4 layers on pc.card")
        assert change.public()["state"] == "served"

        actions.serve_change.begin("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct",
                                   {"model": "Qwen/Qwen2.5-1.5B-Instruct", "layers": 28, "args": ["--anyone"]})
        change.heard("front", "CANNOT SERVE: does not fit however it is cut")
        clock[0] += 301
        why = change.overdue()
        assert why == "does not fit however it is cut" and actions.go_back(why)
        front = read_settings(path.read_text()).front
        assert (front.model, front.layers, front.args) == ("Qwen/Qwen2.5-1.5B-Instruct", 28, ("--anyone",))
        assert change.public()["state"] == "went_back" and change.public()["why"] == why and restarts[-1].startswith("back to Qwen/Qwen2.5-1.5B-Instruct")
        assert change.overdue() is None and actions.go_back("again") is False  # gone back once

        change.begin("b", "a", {"model": "a", "layers": 1, "args": []})
        clock[0] += 1801  # not laid out at all within half an hour
        assert "within 30 minutes" in change.overdue()
        change.begin("b", "a", {"model": "a", "layers": 1, "args": []})
        said = [change.started() for _ in range(4)]
        assert said[:3] == [None, None, None] and said[3] == "the host started 3 times without the front laying b out"


def test_a_change_from_the_page_writes_out_whether_the_input_is_watched_as_it_is_now(tmp_path):
    """What the page writes in [yield] says input as it was, so that no change of something else turns it on or off:
    memory kept, full screen, or the input's own times on a machine that does not watch it. The memory kept is taken
    at once without starting again, so the settings are read again here, as the host's next start would."""
    actions, path = actions_on(tmp_path, [])
    actions.set_yield({"keep_free_gib": 8})
    assert "input = false" in path.read_text() and read_settings(path.read_text()).yield_units == ()
    actions.set_yield({"full_screen": False})
    actions.set_yield({"away_minutes": 5})
    assert path.read_text().count("input") == 1 and read_settings(path.read_text()).yield_units == ()
    actions.set_yield({"input": True})
    assert read_settings(path.read_text()).yield_units != ()
    actions.set_yield({"keep_free_gib": 4})
    assert "input = true" in path.read_text() and read_settings(path.read_text()).yield_units != ()


def _raw(server, *requests):
    """What comes back on one connection for ``requests``, sent one after another, until it is closed."""
    import socket

    link = socket.create_connection(("127.0.0.1", server.port), timeout=10)
    link.sendall(b"".join(requests))
    said = b""
    try:
        while piece := link.recv(1 << 16):
            said += piece
    finally:
        link.close()
    return said


def _request(server, first, body=b"", **headers):
    lines = {"Host": f"127.0.0.1:{server.port}", **({"Content-Length": str(len(body))} if body else {}), **headers}
    return "\r\n".join([f"{first} HTTP/1.1", *(f"{name}: {value}" for name, value in lines.items()), "", ""]).encode() + body


@pytest.mark.parametrize("first, headers", [
    ("POST /api/pause", {"Host": "other.example"}), ("POST /api/pause", {"X-Fjotur-Token": TOKEN, "Origin": "https://other.example"}),
    ("POST /api/pause", {}), ("PUT /api/lend", {"X-Fjotur-Token": "wrong"}), ("DELETE /api/batches/b1", {}), ("GET /api/endpoint", {}), ("GET /api/record/card", {}), ("GET /api/record/backup", {}),
    ("GET /api/status", {}), ("GET /nothing", {}), ("POST /v1/files", {}), ("POST /api/pause", {"X-Fjotur-Token": TOKEN, "Transfer-Encoding": "chunked"}),
    ("POST /api/pause", {"X-Fjotur-Token": TOKEN, "Content-Length": "many"}), ("POST /api/pause", {"X-Fjotur-Token": TOKEN, "Content-Length": "-1"})])
def test_a_request_that_is_not_taken_whole_is_the_last_of_its_connection(page, first, headers):
    server, actions = page
    after = _request(server, "POST /api/resume", **{"X-Fjotur-Token": TOKEN, "Connection": "close"})
    said = _raw(server, _request(server, first, after, **headers))
    assert said.count(b"HTTP/1.1 ") == 1 and actions.done == []


def test_a_refused_request_ends_its_connection_and_a_good_one_does_not(page):
    server, actions = page
    after = _request(server, "POST /api/resume", **{"X-Fjotur-Token": TOKEN, "Connection": "close"})
    said = _raw(server, _request(server, "POST /api/pause", b"{}", **{"X-Fjotur-Token": "wrong"}), after)
    assert said.count(b"HTTP/1.1 ") == 1 and b"Connection: close" in said and actions.done == []
    said = _raw(server, _request(server, "POST /api/pause", b"{}", **{"X-Fjotur-Token": TOKEN}), after)
    assert said.count(b"HTTP/1.1 200") == 2 and actions.done == ["pause", "resume"]


def test_one_that_sends_too_much_still_reads_why_it_was_refused(page):
    server, _ = page
    status, raw = ask(server, "PUT", "/api/lend", {"x": "y" * (3 << 20)}, {"X-Fjotur-Token": TOKEN})
    assert status == 413 and "too large" in json.loads(raw)["error"]


def test_a_model_read_partly_from_the_disk_is_weighed_by_what_it_holds_and_one_the_devices_cannot_run_goes_back(tmp_path):
    """The check here only keeps back what cannot fit: whether it does is for the front to lay out, and where it cannot,
    the pool goes back to the model before."""
    restarts = []
    actions, path, _ = serving_actions(tmp_path, restarts)
    whole = {"path": "small.npz", "size": 3 * 2**30, "in_memory": int(0.9 * 2**30)}
    known = json.dumps({"models": {"o/tabled": {"layers": 24, "whole": whole}, "Qwen/Qwen2.5-1.5B-Instruct": {"layers": 28}}})
    actions._catalog = lambda: known
    actions._whole_here = lambda whole: True
    _serving_pool(tmp_path, lent_gib=0.5)
    with pytest.raises(PageError) as refused:
        actions.serve({"model": "o/tabled"})
    assert refused.value.more == {"needs_gib": 1.0, "lent_gib": 0.5, "short_gib": 0.5}
    _serving_pool(tmp_path, lent_gib=1.2)  # of a file of 3 GiB
    assert actions.serve({"model": "o/tabled"})["restarting"] and actions._front().model == "o/tabled"
    assert actions.go_back("the devices here cannot hold it") and actions._front().model == "Qwen/Qwen2.5-1.5B-Instruct" and len(restarts) == 2


def test_a_browser_not_let_in_is_told_how_to_open_the_page_in_its_language_and_a_program_what_was_missing(tmp_path):
    (tmp_path / "web").mkdir()
    for icon in (True, False):
        server = PageServer(Fake(), tmp_path / "web", TOKEN, port=0, icon=icon)
        try:
            for languages, word in (("zh-TW,zh;q=0.9,en;q=0.8", "重新打開"), ("zh-CN", "重新打开"), ("ja", "開き直して"), ("fr-FR,en;q=0.5", "Open this page again")):
                status, raw = ask(server, "GET", "/api/status", headers={"Accept-Language": languages, "X-Fjotur-Token": "old"})
                said = json.loads(raw)
                assert status == 403 and said["code"] == "bad_token" and word in said["error"] and "fjotur open" in said["error"]
                assert any(name in said["error"] for name in ("圖示", "图标", "アイコン", "icon")) is icon
            assert "does not carry" in json.loads(ask(server, "GET", "/api/status")[1])["error"]
        finally:
            server.close()


def test_a_retired_model_is_not_chosen_anew_and_the_pool_that_serves_it_goes_on(tmp_path):
    actions, path = actions_on(tmp_path, [])
    old, new, other = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen3.5-4B", "o/gone"
    actions._catalog = lambda: json.dumps({"models": {old: {"layers": 28, "retired": {"instead": new}}, new: {"layers": 32},
                                                      other: {"layers": 2, "retired": {"instead": new}}}})
    assert actions.serve({"model": old})["restarting"] is False and actions.add_model(old)["restarting"] is False  # served already
    for ask in (lambda: actions.serve({"model": other}), lambda: actions.add_model(other)):
        with pytest.raises(PageError) as refused:
            ask()
        assert (refused.value.code, refused.value.status, refused.value.more) == ("retired", 409, {"instead": new})
        assert new in str(refused.value)
    with pytest.raises(PageError) as refused:
        actions.serve({"model": "o/none"})
    assert refused.value.more["available"] == [new]
    assert old in actions.catalog()["models"]  # the page is told of it, and that it is retired


def test_a_switch_that_cannot_be_laid_out_goes_back_to_a_retired_model(tmp_path):
    restarts = []
    actions, path = actions_on(tmp_path, restarts)
    old, new = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen3.5-4B"
    actions._catalog = lambda: json.dumps({"models": {old: {"layers": 28, "retired": {"instead": new}}, new: {"layers": 32}}})
    front = actions._front()

    class Change:
        read = staticmethod(lambda: {"to": new, "code": None})
        went_back = staticmethod(lambda why, missing: {"model": old, "layers": front.layers, "args": list(front.args)})

    actions.serve_change = Change()
    actions._set_models([(new, 32)])
    assert actions.go_back("it does not fit") and actions._front().model == old and restarts


def test_a_download_changes_nothing_of_what_is_served_and_starts_nothing_again(tmp_path):
    """Pressed while an answer was being written it cut the answer off, and had the pool serve two models, whether they fit or not."""
    from fjotur.host.downloads import Downloads
    from fjotur.models import catalog

    restarts, asked, dropped = [], [], []
    actions, path = actions_on(tmp_path, restarts)
    served, other = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-32B-Instruct"
    actions._catalog = lambda: json.dumps({"models": {served: {"layers": 28}, other: {"layers": 64}}})
    actions.downloads, actions.fetch, actions.drop = Downloads(tmp_path / "downloads.json", catalog.shipped()), asked.append, dropped.append
    lends = {"units": {"x.cpu": {"does": "model"}}, "role": "owner"}
    (tmp_path / "pool.json").write_text(json.dumps({"at": actions._clock(), "models": {served: {"working": 1}}, "machines": {  # an answer is being written
        "mini": lends, "laptop": lends, "runs commands": {"units": {"y.commands": {"does": "commands"}}, "role": "owner"}, "lent in": {**lends, "role": "supplier"}}}))
    before = path.read_bytes()
    assert actions.add_model(other) == {"models": [served], "restarting": False} and asked == [other]
    assert actions.add_model(served) == {"models": [served], "restarting": False} and asked == [other]  # served: here, or on its way
    assert path.read_bytes() == before and not restarts and actions.downloads.names() == [other]
    kept = Downloads(tmp_path / "downloads.json", catalog.shipped())  # what the host goes on with when it starts again
    own = actions.settings.machine or ""
    assert kept.names(own) == kept.names("laptop") == [other] and kept.names("runs commands") == kept.names("lent in") == kept.names("came later") == []
    if os.name == "posix":
        assert (tmp_path / "downloads.json").stat().st_mode & 0o077 == 0
    # no longer wanted: the download ends, still nothing of what is served
    assert actions.remove_model(other) == {"models": [served], "restarting": False} and dropped == [other]
    assert path.read_bytes() == before and not restarts and actions.downloads.names() == []
    with pytest.raises(PageError) as refused:
        actions.remove_model(other)
    assert refused.value.code == "unknown_model"


def test_a_model_is_not_taken_out_of_the_pool_while_something_is_answered_or_batched(tmp_path):
    restarts = []
    actions, path = actions_on(tmp_path, restarts)
    first, second = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"
    actions._set_models([(first, 28), (second, 24)])
    before = path.read_bytes()
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps({"at": actions._clock(), "models": {first: {"working": 1}, second: {}}}))
    with pytest.raises(PageError) as refused:
        actions.remove_model(second)
    assert (refused.value.code, refused.value.status) == ("busy", 409) and path.read_bytes() == before and not restarts
    pool.write_text(json.dumps({"at": actions._clock(), "models": {first: {"working": 0}, second: {}}}))
    actions.batches = type("Desk", (), {"open_batches": lambda self: ["b1"]})()
    with pytest.raises(PageError, match="batch"):
        actions.remove_model(second)
    actions.batches = None
    assert actions.remove_model(second) == {"models": [first], "restarting": True} and len(restarts) == 1


def test_what_is_downloaded_for_later_is_only_what_this_version_pins_as_it_was(tmp_path):
    from fjotur.host.downloads import Downloads, known, said_in
    from fjotur.models import catalog

    pinned, path = catalog.shipped(), tmp_path / "downloads.json"
    one, two = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"
    kept = Downloads(path, pinned)
    assert kept.names() == [] and said_in(path) == [] and kept.remove(one) is False
    kept.add(one, ["a"]), kept.add(two, ["a", "b"]), kept.add(one, ["a", "b"])
    assert kept.names() == kept.names("b") == [one, two] == known(said_in(path), pinned) and kept.names("c") == []  # one that joins later fetches nothing of it
    entry = lambda name, print_: {"name": name, "fingerprint": print_, "machines": ["a"]}  # noqa: E731
    path.write_text(json.dumps([entry(one, "of another version"), entry(two, pinned[two].fingerprint), entry("someone/else", "x"), 7, {"name": one, "fingerprint": pinned[one].fingerprint}]))
    assert kept.names() == [two]  # another version's files would be another download, which nobody asked for
    for broken in ("", "{", "{}", "[1, null]"):
        path.write_text(broken)
        assert kept.names() == []
    assert known(None, pinned) == known("x", pinned) == known([None, {"name": 3}], pinned) == []


def test_what_is_downloaded_is_off_the_list_so_that_files_deleted_later_are_not_fetched_again(tmp_path):
    from fjotur.host.downloads import Downloads
    from fjotur.models import catalog

    one, two = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"
    here, coming = {"whole": {"state": "ready"}, "front": {"state": "ready"}}, {"whole": {"state": "downloading"}, "front": {"state": "ready"}}
    kept = Downloads(tmp_path / "downloads.json", catalog.shipped())
    kept.add(one, ["driver", "laptop"]), kept.add(two, ["driver"])
    kept.settle({"driver": {one: coming}, "laptop": {}, "another": {one: here}})
    assert kept.names("driver") == [one, two] and kept.names("laptop") == [one]  # half come: gone on with when the host starts again
    kept.settle({"driver": {one: here, two: coming}})
    assert kept.names("driver") == [two] and kept.names("laptop") == [one] == [n for n in kept.names() if n != two]
    kept.settle({"laptop": {one: {"whole": {"state": "ready"}}}})
    assert kept.names() == [two] and Downloads(tmp_path / "downloads.json", catalog.shipped()).names("laptop") == []
    kept.settle({"driver": None})
    assert kept.names() == [two]


def test_the_files_of_a_model_that_is_not_run_are_asked_for_on_the_drivers_page(tmp_path):
    from fjotur.host.delete_files import FILE, Removals, standing
    from fjotur.host.downloads import Downloads
    from fjotur.host.serving import ServeChange
    from fjotur.models import catalog

    restarts, here = [], []
    actions, path = actions_on(tmp_path, restarts)
    served, other = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-32B-Instruct"
    actions._catalog = lambda: json.dumps({"models": {served: {"layers": 28}, other: {"layers": 64}}})
    with pytest.raises(PageError) as refused:
        actions.delete_files(other)  # (a host that keeps nothing of it: none is done)
    assert refused.value.code == "unknown_model"
    now = actions._clock()
    actions.removals, actions.delete_here = Removals(tmp_path / FILE, catalog.shipped(), tmp_path / "models", actions._clock, lambda line: None), here.append
    actions.downloads = Downloads(tmp_path / "downloads.json", catalog.shipped())
    actions.downloads.add(other, ["pc"])
    has = {other: {"disk_bytes": 5}}
    pool = {"at": now, "models": {served: {"working": 1}}, "machines": {
        actions.settings.machine: {"model_files": has, "reported_at": now}, "pc": {"model_files": has, "reported_at": now - 10}, "laptop, asleep": {"model_files": has, "reported_at": now - 500},
        "of an earlier version": {"models": {other: {"whole": {"state": "ready"}}}, "reported_at": now}, "has none, asleep": {"model_files": {}, "reported_at": now - 500}}}
    (tmp_path / "pool.json").write_text(json.dumps(pool))
    before = path.read_bytes()
    said = actions.delete_files(other)  # while an answer of the other model is being written: that one is not touched
    assert said == {"asked": [actions.settings.machine, "pc"], "not_asked": ["laptop, asleep", "of an earlier version"]}
    assert path.read_bytes() == before and not restarts and actions.downloads.names() == []
    (ask,), (told,) = here, standing(tmp_path / FILE, now)
    assert ask["model"] == other and told == {**{k: ask[k] for k in ("id", "model", "machines")}, "left_s": ask["until"] - now} and told["machines"] == ["pc"] and "/" not in ask["id"]
    shown = actions.pool()["machines"]
    assert shown["pc"]["model_files"][other]["removal"]["state"] == "waiting" and shown["pc"]["model_files"][other]["disk_bytes"] == 5
    assert "removal" not in shown["laptop, asleep"]["model_files"][other]
    # what is run, or on its way in or out, is refused; and what is no name of the catalog
    for name, code in ((served, "served"), ("someone/else", "unknown_model"), ("../../etc", "unknown_model")):
        with pytest.raises(PageError) as refused:
            actions.delete_files(name)
        assert refused.value.code == code
    actions.serve_change = ServeChange(tmp_path / "serve_change.json", actions._clock)
    actions.serve_change.begin(served, other, {})
    with pytest.raises(PageError) as refused:
        actions.delete_files(other)
    assert (refused.value.code, refused.value.status) == ("busy", 409) and len(here) == 1
    assert actions.files_gone_seen() == {"files_gone": []}


def test_deleting_files_needs_the_pages_token_and_names_a_model_only(page):
    server, actions = page
    where = "/api/models/Qwen%2FQwen2.5-0.5B-Instruct/files"
    for headers in ({}, {"X-Fjotur-Token": "guessed"}, {"X-Fjotur-Token": TOKEN, "Origin": "https://evil.example"}):
        assert ask(server, "DELETE", where, None, headers)[0] == 403 and ask(server, "POST", "/api/files-gone/seen", {}, headers)[0] == 403
    assert actions.done == []
    assert ask(server, "DELETE", where, None, {"X-Fjotur-Token": TOKEN})[0] == 202 and actions.done == [("delete files", "Qwen/Qwen2.5-0.5B-Instruct")]
    assert ask(server, "POST", "/api/files-gone/seen", {}, {"X-Fjotur-Token": TOKEN})[0] == 200 and actions.done[-1] == "seen"


def test_loading_ahead_goes_to_the_entry_as_it_came_and_on_another_machine_becomes_no_ask(tmp_path):
    """The machine that is not the driver asks by way of asks, which carry a conversation: a model about to be asked is
    not one, and says so."""
    class NoAsk(Asking):
        def start_ask(self, *_):
            raise AssertionError("a model about to be asked was asked")

    (tmp_path / "web").mkdir()
    server = PageServer(NoAsk(), tmp_path / "web", TOKEN, port=0)
    try:
        status, raw = ask(server, "POST", "/v1/models/load", {"model": "m"}, {"X-Fjotur-Token": TOKEN})
        assert status == 404 and json.loads(raw)["code"] == "not_driver"
        assert ask(server, "POST", "/v1/models/load", {"model": "m"})[0] in (401, 403)
    finally:
        server.close()
