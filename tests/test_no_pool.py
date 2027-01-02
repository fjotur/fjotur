"""Making a pool from the page: a machine in no pool yet (``host.no_pool``), the pool written (``new_pool``), and where
its making stands across the host's start as the driver (``host.creating``)."""

import json
import pathlib

import pytest

from fjotur.host import creating
from fjotur.host.memory_now import Reading
from fjotur.host.no_pool import NoPool
from fjotur.host.page import PageError, PageServer
from fjotur.host.plan import Unit, read_settings
from fjotur.models import catalog
from fjotur.new_pool import make_pool
from fjotur.setup import default_model

GIB = 2**30
ROOT = pathlib.Path(__file__).resolve().parent.parent
TOKEN = "t0ken"


class Reach:
    setting = "home network"

    def __init__(self, problems=(), refuse=None):
        self._problems, self._refuse, self.opened = list(problems), refuse, []

    def problems(self):
        return list(self._problems)

    def address(self):
        return "Mac-mini.local"

    def open(self, port):
        if self._refuse:
            raise RuntimeError(self._refuse)
        self.opened.append(port)


def no_pool(tmp_path, *, reach=None, port_free=True, make=None, stock=None, clock=None, stocked=True, available_gib=7.2, limit_gib=(None, None), cards=(), system="Darwin"):
    restarts, made, looked = [], [], []

    def making(settings, **given):
        made.append(given)
        return (make or make_pool)(settings, **given)

    def free(port):
        looked.append(port)
        return port_free

    actions = NoPool(tmp_path / "host.toml", machine=lambda: "mbp", system=system, reach=reach or Reach(), meet_port=47311,
                     models=catalog.shipped(), shelf=catalog.Shelf(tmp_path / "models"), default_for=default_model,
                     memory_now=lambda: Reading(16 * GIB, int(available_gib * GIB), limit_bytes=limit_gib[0] and limit_gib[0] * GIB,
                                                limit_left_bytes=limit_gib[1] if limit_gib[1] is None else int(limit_gib[1] * GIB)),
                     stock=stock or (lambda: {"cpu": "a processor"}), stocked=lambda: {"cpu": "a processor", "cards": list(cards)} if stocked else None,
                     make_pool=making, port_free=free,
                     restart=restarts.append, clock=clock or (lambda: 1000.0), start=lambda work: work())
    return actions, restarts, made, looked


@pytest.fixture(autouse=True)
def lend_the_processor(monkeypatch):
    monkeypatch.setattr("fjotur.host.no_pool.propose", lambda stock: (Unit("cpu", "whole", memory_gib=4.0),))


def test_the_default_model_is_the_one_for_what_the_machine_lends_now_not_for_what_it_has():
    assert default_model(None) == default_model(0.0) == default_model(3.9) == "Qwen/Qwen2.5-0.5B-Instruct"
    assert default_model(4.0) == default_model(8.0) == "Qwen/Qwen2.5-1.5B-Instruct"
    assert default_model(8.1) == default_model(40.0) == "Qwen/Qwen3.5-4B"


def test_each_defaults_least_is_enough_for_it_to_run_on_whatever_the_machines_size(tmp_path):
    from fjotur.host.memory import up_to_a_tenth
    from fjotur.host.no_pool import least_gib, needs_gib
    from fjotur.setup import DEFAULTS_BY_LENDABLE, FOR_REQUESTS_GIB, OWN_PROGRAMS_GIB

    models, shelf = catalog.shipped(), catalog.Shelf(tmp_path)
    runs_on_from = {name: max(up_to_a_tenth(least_gib(models[name], (), shelf, total * GIB)) for total in (8, 16, 24, 32, 64, 256))
                    for _, name in DEFAULTS_BY_LENDABLE[:-1]}
    (large, larger), (small, smaller) = DEFAULTS_BY_LENDABLE[:-1]
    assert runs_on_from[smaller] <= small < runs_on_from[smaller] + 0.4 and large >= runs_on_from[larger]
    needed = needs_gib(models[larger], (), shelf) + FOR_REQUESTS_GIB + OWN_PROGRAMS_GIB
    assert needed <= large < needed + 0.15


def test_no_model_is_the_default_where_the_units_of_this_machine_would_not_hold_it(tmp_path, monkeypatch):
    monkeypatch.setattr("fjotur.host.no_pool.propose", lambda stock: (Unit("metal", "mlx", memory_gib=4.0),))
    chosen = lambda available: next(m for m in no_pool(tmp_path, available_gib=available)[0].setup()["models"] if m["default"])  # noqa: E731
    for available, name in ((8.5, "Qwen/Qwen2.5-0.5B-Instruct"), (9.5, "Qwen/Qwen2.5-1.5B-Instruct")):  # MLX runs the original weights
        assert (chosen(available)["name"], chosen(available)["fits_here"]) == (name, True)


def test_what_is_lent_for_a_model_is_what_it_takes_and_leaves_the_drivers_programs_theirs():
    from fjotur.host.no_pool import sized

    lent = lambda share, needs: sized((Unit("cpu", "whole", memory_gib=1.9),), share, needs)[0].memory_gib
    assert lent(10.0, 5.04) == 6.1  # the 4B: its weights and room for requests, not a quarter of the machine
    assert lent(7.8, 5.04) == 5.8  # less room: what is left beside the driver's programs
    assert lent(3.7, 1.86) == 2.4 and lent(1.2, 1.86) == 1.2  # the weights and one request first; never more than there is
    assert lent(10.0, None) == 10.0


def test_a_machine_lending_enough_now_is_offered_the_larger_default(tmp_path):
    defaults = lambda available: [m["name"] for m in no_pool(tmp_path, available_gib=available)[0].setup()["models"] if m["default"]]
    assert defaults(7.2) == ["Qwen/Qwen2.5-0.5B-Instruct"]  # 16 GiB, 4 kept: 3.2 lent
    assert defaults(11.0) == ["Qwen/Qwen2.5-1.5B-Instruct"]  # the same machine emptier: 7 lent
    assert defaults(13.0) == ["Qwen/Qwen3.5-4B"]


def test_a_card_found_and_not_used_yet_is_said_where_a_pool_is_made(tmp_path):
    card = {"kind": "cuda", "maker": "amd", "name": "AMD Radeon RX 9060 XT", "memory_bytes": 16 * GIB, "free_bytes": 15 * GIB}
    said = no_pool(tmp_path, cards=[card])[0].setup()
    assert said["machine"]["unused"] == [{"kind": "amd", "model": "AMD Radeon RX 9060 XT", "memory_total_bytes": 16 * GIB}]
    assert said["memory"]["cards_gib"] == 0.0  # and is not counted as lent


def test_a_machine_in_no_pool_says_what_making_one_here_would_be(tmp_path):
    actions, _, _, _ = no_pool(tmp_path)
    said = actions.setup()
    assert said["stage"] == "no_pool" and said["creating"] is None
    assert said["machine"] == {"name": "mbp", "system": "Darwin", "memory_total_gib": 16.0, "available_gib": 7.2}
    assert said["memory"] == {"keep_free_default_gib": 4.0, "keep_free_gib": None, "lend_at_most_gib": None, "lendable_now_gib": 3.2,
                              "cards_gib": 0.0}
    assert said["network"] == {"ready": True, "problems": []}
    models = {m["name"]: m for m in said["models"]}
    small, large = models["Qwen/Qwen2.5-1.5B-Instruct"], models["Qwen/Qwen4-35B-A3B-4bit"]
    assert models["Qwen/Qwen2.5-0.5B-Instruct"]["default"] and not small["default"] and not large["default"] and small["short"] == "Qwen2.5-1.5B"
    assert models["Qwen/Qwen2.5-0.5B-Instruct"]["fits_here"] and not large["fits_here"] and not small["downloaded"]
    assert small["fits_here"] and small["keep_free_to_fit_gib"] is None and 2.3 < small["needs_gib"] <= 3.2  # it goes on running, with nothing
    # to spare for longer questions, so it is not put forward
    assert small["needs_gib"] > small["size_gib"] * 0.9 and large["needs_gib"] > 25  # the weights, over what placement may fill
    assert json.dumps(said)  # as the page reads it


@pytest.mark.parametrize("total", (8, 16, 32, 64))
@pytest.mark.parametrize("name", ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen3.5-4B",
                                  "Qwen/Qwen4-35B-A3B", "Qwen/Qwen2.5-32B-Instruct"))
def test_a_model_said_to_fit_is_not_stopped_by_the_host_and_one_that_was_comes_back(tmp_path, total, name):
    """The menu and the host by one rule: at every amount of free memory from the least at which a model is said to fit,
    the host that lends what a new pool here would lends on, and lets the model back once it has been out."""
    from fjotur.host.memory import GIB, OUT_S, Lending
    from fjotur.host.no_pool import least_gib, lendable_now_gib, needs_gib, sized, wanted
    from fjotur.host.plan import keep_free_default
    from fjotur.setup import ONE_REQUEST_GIB, RUNNING_GIB

    model, shelf, units = catalog.shipped()[name], catalog.Shelf(tmp_path), (Unit("cpu", "whole", memory_gib=4.0),)
    least = least_gib(model, units, shelf, total * GIB)
    files = sum(w.file.size for w in wanted(model, units, shelf)[1])

    class Fixed:
        def __init__(self, free):
            self.free = free

        def now(self):
            return Reading(total * GIB, int(self.free * GIB), "normal")

        def holds(self, pid):
            return 0

    def stays_and_comes_back(lendable):
        free = lendable + keep_free_default(total * GIB)
        share = sized(units, lendable_now_gib(Fixed(free).now(), units), needs_gib(model, units, shelf))[0].memory_gib
        now = [0.0]
        host = Lending(Fixed(free - RUNNING_GIB), {"cpu": int(share * GIB)}, (), lambda *_: True, lambda _: 1,
                       clock=lambda: now[0], say=lambda line: None)
        host.files["cpu"] = files
        for _ in range(30):
            now[0] += 2
            host.look()
        stayed = not host.held()
        host.out["cpu"] = now[0]
        for _ in range(int(OUT_S + 200) // 2):
            now[0] += 2
            host.look()
        return stayed, not host.held()

    needed = needs_gib(model, units, shelf)
    for more in range(1, 80):  # up to eight GiB over the least
        assert sized(units, least + more / 10, needed)[0].memory_gib >= needed + ONE_REQUEST_GIB - 0.01, more  # and it is placed
        assert stays_and_comes_back(least + more / 10) == (True, True), more
    if least > needed + ONE_REQUEST_GIB + 0.2:
        assert stays_and_comes_back(least - 0.2) != (True, True)  # and the least is no more than that takes


def test_what_a_card_holds_whole_is_not_weighed_against_the_machines_own_memory(tmp_path):
    from fjotur.host.no_pool import least_gib, needs_gib

    model, shelf = catalog.shipped()["Qwen/Qwen3.5-4B"], catalog.Shelf(tmp_path)
    card = (Unit("cpu", "whole", memory_gib=2.0), Unit("card", "torch", "cuda:0", memory_gib=11.0))
    assert 0 < least_gib(model, card, shelf, 16 << 30) - needs_gib(model, card, shelf) <= 0.6
    assert least_gib(model, card[:1], shelf, 16 << 30) > 6.2  # by the processor: 10.3 GiB free, of which 4 its owner's


def test_the_network_is_looked_at_once_in_a_while_and_each_problem_has_its_code(tmp_path):
    now = [1000.0]
    actions, _, _, looked = no_pool(tmp_path, reach=Reach(["on no home network"]), port_free=False, clock=lambda: now[0])
    said = actions.setup()["network"]
    assert not said["ready"] and [p["code"] for p in said["problems"]] == ["no_address", "port_taken"]
    assert "47311" in said["problems"][1]["message"]
    actions.setup()
    assert looked == [47311]  # asked again a moment later: as it was
    now[0] += 6
    actions.setup()
    assert looked == [47311, 47311]


def test_making_a_pool_writes_it_keeps_what_was_asked_and_starts_the_host_again_as_its_driver(tmp_path):
    reach = Reach()
    actions, restarts, made, _ = no_pool(tmp_path, available_gib=12.0, reach=reach)
    assert actions.create_pool({"model": "Qwen/Qwen2.5-1.5B-Instruct", "keep_free_gib": 6, "lend_at_most_gib": None}) == {"stage": "creating"}
    assert reach.opened == [47311] and restarts and made[0]["keep_free_gib"] == 6.0
    settings = read_settings((tmp_path / "host.toml").read_text())
    assert settings.machine == "mbp" and settings.front.model == "Qwen/Qwen2.5-1.5B-Instruct"
    assert settings.pool.address == "Mac-mini.local:47311" and [u.name for u in settings.units] == ["cpu"]
    assert settings.units[0].memory_gib == 2.9  # 12 GiB free, 6 kept: what the model takes, not a guess
    assert settings.keep_free_gib == 6.0 and settings.lend_at_most_gib is None
    assert (tmp_path / "secrets" / "key").exists() and (tmp_path / "secrets" / "credential.json").exists()
    assert creating.asked(tmp_path) == {"model": "Qwen/Qwen2.5-1.5B-Instruct", "started_at": 1000}
    assert actions.setup()["stage"] == "creating"


@pytest.mark.parametrize("body, code, status", [
    ({}, "bad_request", 400),
    ({"model": "no/such-model"}, "unknown_model", 404),
    ({"model": "Qwen/Qwen2.5-1.5B-Instruct", "keep_free_gib": -1}, "bad_request", 400),
    ({"model": "Qwen/Qwen2.5-1.5B-Instruct", "keep_free_gib": True}, "bad_request", 400),
    ({"model": "Qwen/Qwen2.5-1.5B-Instruct", "keep_free_gib": 16}, "bad_request", 400),
])
def test_what_cannot_be_made_is_said_and_nothing_is_written(tmp_path, body, code, status):
    actions, restarts, made, _ = no_pool(tmp_path)
    with pytest.raises(PageError) as raised:
        actions.create_pool(body)
    assert (raised.value.code, raised.value.status) == (code, status) and not made and not restarts
    assert not (tmp_path / "host.toml").exists()


def test_a_network_the_others_could_not_reach_this_on_is_said_before_anything_is_written(tmp_path):
    actions, _, made, _ = no_pool(tmp_path, port_free=False)
    with pytest.raises(PageError) as raised:
        actions.create_pool({"model": "Qwen/Qwen2.5-1.5B-Instruct"})
    assert raised.value.code == "network_not_ready" and raised.value.more["problems"][0]["code"] == "port_taken" and not made


def test_a_pool_that_could_not_be_made_says_why_and_is_tried_again_and_one_being_made_is_not_made_twice(tmp_path):
    actions, restarts, made, _ = no_pool(tmp_path, available_gib=12.0, reach=Reach(refuse="the firewall needs an administrator to say yes"))
    actions.create_pool({"model": "Qwen/Qwen2.5-1.5B-Instruct"})
    said = actions.setup()
    assert said["stage"] == "creating" and said["creating"]["error"]["code"] == "firewall" and not made and not restarts
    actions._reach._refuse = None  # its owner said yes
    actions.create_pool({"model": "Qwen/Qwen2.5-1.5B-Instruct"})
    assert made and restarts
    with pytest.raises(PageError) as raised:  # made: the settings are there
        actions.create_pool({"model": "Qwen/Qwen2.5-1.5B-Instruct"})
    assert raised.value.code == "pool_exists"


def test_settings_already_there_are_never_written_over(tmp_path):
    (tmp_path / "host.toml").write_text("# its own\n")
    with pytest.raises(FileExistsError):
        make_pool(tmp_path / "host.toml", machine="m", model=catalog.shipped()["Qwen/Qwen2.5-1.5B-Instruct"], address="a", network="home network")
    assert (tmp_path / "host.toml").read_text() == "# its own\n" and not (tmp_path / "secrets").exists()


def test_the_rest_of_the_page_says_there_is_no_pool_yet_through_the_page_server(tmp_path):
    import http.client

    actions, restarts, _, _ = no_pool(tmp_path, available_gib=12.0)
    files = tmp_path / "web"
    files.mkdir()
    (files / "index.html").write_text('<html></html>')
    server = PageServer(actions, files, TOKEN, port=0)

    def ask(method, path, body=None, token=False):
        link = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
        link.request(method, path, None if body is None else json.dumps(body).encode(),
                     {"Host": f"127.0.0.1:{server.port}", **({"X-Fjotur-Token": TOKEN} if token else {})})
        answer = link.getresponse()
        found = answer.status, json.loads(answer.read() or b"null")
        link.close()
        return found

    try:
        status, said = ask("GET", "/api/setup", token=True)
        assert status == 200 and said["stage"] == "no_pool"
        assert ask("GET", "/api/pool", token=True)[0] == 409 and ask("GET", "/api/pool", token=True)[1]["code"] == "no_pool"
        assert ask("GET", "/api/status", token=True)[1]["stage"] == "no_pool"
        assert ask("POST", "/api/pool/create", {"model": "Qwen/Qwen2.5-1.5B-Instruct"})[0] == 403  # not without the token
        assert ask("POST", "/api/pool/create", {"model": "Qwen/Qwen2.5-1.5B-Instruct"}, token=True) == (202, {"stage": "creating"})
        assert restarts
    finally:
        server.close()


# -- where the making stands, as the driver's host says it ------------------------------------------------------------

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MARKER = {"model": MODEL, "started_at": 5}
RUNNING = {"meet": {"state": "running"}, "front": {"state": "running"}}


def test_the_steps_are_read_from_what_the_host_says():
    downloading = {"processes": RUNNING, "models": {MODEL: {"front": {"state": "ready", "done_bytes": 10, "total_bytes": 10},
                                                              "whole": {"state": "downloading", "done_bytes": 40, "total_bytes": 100}}}}
    assert creating.progress(MARKER, None, None)["step"] == "starting"
    said = creating.progress(MARKER, downloading, None)
    assert (said["step"], said["done_bytes"], said["total_bytes"], said["error"]) == ("downloading", 50, 110, None)
    have = {"processes": RUNNING, "models": {MODEL: {"whole": {"state": "ready", "done_bytes": 100, "total_bytes": 100}}}}
    assert creating.progress(MARKER, have, {"models": {MODEL: {"measuring": {"since": 1}}}})["step"] == "measuring"
    assert creating.progress(MARKER, have, {"models": {MODEL: {"why_not": "no device has come yet"}}})["step"] == "measuring"
    assert creating.progress(MARKER, have, {"models": {MODEL: {"layout": "all on mbp.cpu"}}}) is None


def test_what_is_measured_is_said_where_the_front_says_it():
    have = {"processes": RUNNING, "models": {MODEL: {"whole": {"state": "ready"}}}}
    said = creating.progress(MARKER, have, {"models": {MODEL: {"measuring": {"since": 1, "step": "layers"}}}})
    assert (said["step"], said["doing"]) == ("measuring", "layers")
    assert "doing" not in creating.progress(MARKER, have, {"models": {MODEL: {"why_not": "no device has come yet"}}})


def test_how_long_the_making_has_stood_at_its_step_is_kept_whether_or_not_a_page_is_open(tmp_path):
    from fjotur import snapshot

    now = [1000.0]
    clock = lambda: now[0]  # noqa: E731
    at = lambda step: creating.step_for_s(tmp_path, {"step": step, "started_at": 1000}, clock)  # noqa: E731
    creating.note(tmp_path, clock)
    assert not (tmp_path / creating.STEP).exists()  # no page made this pool: nothing is kept
    creating.begin(tmp_path, MODEL, 1000)
    now[0] = 1040.0
    assert at("starting") == 40  # the host that begins as the driver goes on from where the one before it was
    creating.note(tmp_path, clock)
    assert at("starting") == 40
    have = {"processes": RUNNING, "models": {MODEL: {"whole": {"state": "ready"}}}}
    snapshot.write(tmp_path / "status.json", {**have, "models": {MODEL: {"whole": {"state": "downloading"}}}})
    now[0] = 1050.0
    assert at("downloading") == 0  # come to it, and not noted yet
    creating.note(tmp_path, clock)
    now[0] = 1110.0
    creating.note(tmp_path, clock)
    assert at("downloading") == 60
    snapshot.write(tmp_path / "status.json", have)
    for step, when in (("layers", 1110.0), ("together", 1150.0)):  # another part of it, the same step
        now[0] = when
        snapshot.write(tmp_path / "pool.json", {"models": {MODEL: {"measuring": {"since": 1, "step": step}}}})
        creating.note(tmp_path, clock)
    now[0] = 1160.0
    assert at("measuring") == 50
    now[0] = 1100.0
    assert at("measuring") == 0  # the clock was set back
    creating.done(tmp_path)
    assert not list(tmp_path.glob("creating*"))


def test_a_pool_made_with_no_page_open_is_not_said_to_be_in_the_making_when_the_host_starts_again(tmp_path):
    from fjotur import snapshot

    creating.begin(tmp_path, MODEL, 1000)
    snapshot.write(tmp_path / "status.json", {"processes": RUNNING, "models": {MODEL: {"whole": {"state": "ready"}}}})
    creating.note(tmp_path, lambda: 1010.0)
    assert creating.asked(tmp_path) is not None
    snapshot.write(tmp_path / "pool.json", {"models": {MODEL: {"layout": "all on mbp.cpu"}}})
    creating.note(tmp_path, lambda: 1020.0)
    assert not list(tmp_path.glob("creating*"))


def test_while_the_engine_is_built_the_first_time_the_page_is_told_so_and_for_how_long(tmp_path):
    now, waiting = [1000.0], []
    actions, _, _, _ = no_pool(tmp_path, available_gib=12.0, stocked=False, clock=lambda: now[0])
    actions._start = waiting.append
    actions.create_pool({"model": MODEL})
    now[0] = 1090.0
    said = actions.setup()["creating"]
    assert (said["step"], said["doing"], said["step_for_s"]) == ("starting", "building", 90)
    waiting[0]()
    assert creating.asked(tmp_path)["started_at"] == 1000  # and the host after this one counts on from the same


def test_what_stops_the_making_is_said_with_its_code():
    full = {"processes": RUNNING, "models": {MODEL: {"whole": {"state": "failed", "error": "needs 2 GiB", "no_room": True}}}}
    assert creating.progress(MARKER, full, None)["error"]["code"] == "disk_full"
    lost = {"processes": RUNNING, "models": {MODEL: {"whole": {"state": "failed", "error": "no source answered"}}}}
    assert creating.progress(MARKER, lost, None)["error"] == {"code": "download_failed", "error": "no source answered"}
    gave_up = {"processes": {"meet": {"state": "gave up", "gave_up": "port 47311 is already taken"}, "front": {"state": "running"}}}
    assert creating.progress(MARKER, gave_up, None)["error"]["code"] == "gave_up"
    have = {"processes": RUNNING, "models": {MODEL: {"whole": {"state": "ready"}}}}
    short = {"models": {MODEL: {"why_not": "does not fit", "missing": {"another_machine": 2**30}}}}
    assert creating.progress(MARKER, have, short)["error"]["code"] == "not_enough_memory"


def test_the_driver_goes_on_saying_where_the_making_stands_and_tries_it_again_only_once_it_stopped(tmp_path):
    from fjotur import snapshot
    from fjotur.host.actions import HostActions

    restarts = []
    make_pool(tmp_path / "host.toml", machine="mbp", model=catalog.shipped()[MODEL], address="a", network="home network")
    actions = HostActions(tmp_path / "host.toml", read_settings((tmp_path / "host.toml").read_text()), catalog_text=lambda: "{}",
                          pause_file=tmp_path / "pause", restart=restarts.append)
    assert actions.setup()["stage"] == "driver"  # made in the terminal: nothing to follow
    creating.begin(tmp_path, MODEL, 5)
    snapshot.write(tmp_path / "status.json", {"processes": RUNNING, "models": {MODEL: {"whole": {"state": "downloading", "done_bytes": 1, "total_bytes": 4}}}})
    assert actions.setup()["creating"]["step"] == "downloading"
    with pytest.raises(PageError) as raised:
        actions.create_pool({"model": MODEL})
    assert raised.value.code == "pool_exists" and not restarts
    snapshot.write(tmp_path / "status.json", {"processes": RUNNING, "models": {MODEL: {"whole": {"state": "failed", "error": "x"}}}})
    creating.note(tmp_path, lambda: 1.0)
    assert actions.setup()["creating"]["step_for_s"] > 1000
    assert actions.create_pool({"model": MODEL}) == {"stage": "creating"} and restarts
    assert actions.setup()["creating"]["step_for_s"] == 0  # tried again: counted anew
    snapshot.write(tmp_path / "pool.json", {"models": {MODEL: {"layout": "all on mbp.cpu"}}})
    assert actions.setup() == {"stage": "ready", "machine": {"name": "mbp"}, "models": [], "creating": None}
    assert creating.asked(tmp_path) is None


def test_a_pool_made_that_is_short_of_memory_is_left_to_the_overview_which_says_by_how_much(tmp_path):
    from fjotur import snapshot
    from fjotur.host.actions import HostActions

    make_pool(tmp_path / "host.toml", machine="mbp", model=catalog.shipped()[MODEL], address="a", network="home network")
    actions = HostActions(tmp_path / "host.toml", read_settings((tmp_path / "host.toml").read_text()), catalog_text=lambda: "{}",
                          pause_file=tmp_path / "pause", restart=lambda why: None)
    creating.begin(tmp_path, MODEL, 5)
    snapshot.write(tmp_path / "status.json", {"processes": RUNNING, "models": {MODEL: {"whole": {"state": "ready"}}}})
    snapshot.write(tmp_path / "pool.json", {"models": {MODEL: {"why_not": "short", "missing": {"another_machine": 2**30}}}})
    assert actions.setup()["stage"] == "driver" and creating.asked(tmp_path) is None


def test_a_machine_with_nothing_to_lend_makes_no_pool(tmp_path, monkeypatch):
    monkeypatch.setattr("fjotur.host.no_pool.propose", lambda stock: ())
    actions, restarts, made, _ = no_pool(tmp_path)
    with pytest.raises(PageError) as raised:  # known before: said at once
        actions.create_pool({"model": MODEL})
    assert raised.value.code == "nothing_to_lend"
    actions, restarts, made, _ = no_pool(tmp_path, stocked=False)  # found out only once the stock is taken
    actions.create_pool({"model": MODEL})
    assert actions.setup()["creating"]["error"]["code"] == "nothing_to_lend" and not made and not restarts
    assert creating.asked(tmp_path) is None and not (tmp_path / "host.toml").exists()


def test_what_the_page_asks_for_is_kept_before_the_settings_are_there_and_not_left_when_they_never_are(tmp_path):
    seen = []

    def make(settings, **given):
        seen.append(creating.asked(settings.parent))  # the host may start again the moment the settings are there
        raise OSError("the disk said no")
    actions, restarts, _, _ = no_pool(tmp_path, available_gib=12.0, make=make)
    actions.create_pool({"model": MODEL})
    assert seen == [{"model": MODEL, "started_at": 1000}] and not restarts
    assert creating.asked(tmp_path) is None and actions.setup()["creating"]["error"]["code"] == "failed"


def test_a_machine_that_lends_its_card_counts_it_with_its_own_memory(tmp_path, monkeypatch):
    monkeypatch.setattr("fjotur.host.no_pool.propose", lambda stock: (Unit("card", "whole", device="cuda", memory_gib=11.0),
                                                                    Unit("cpu", "whole", memory_gib=4.0)))
    actions, _, made, _ = no_pool(tmp_path)
    said = actions.setup()
    assert said["memory"]["cards_gib"] == 11.0 and said["memory"]["lendable_now_gib"] == 3.2
    assert {m["short"]: m["fits_here"] for m in said["models"]}["Qwen2.5-14B"] is False  # 15 GiB and more: not in 14.2
    actions.create_pool({"model": MODEL})
    lent = {u.name: u.memory_gib for u in made[0]["units"]}
    assert lent["card"] == 11.0 and lent["cpu"] == 2.4  # 3.2 may be lent, but the model needs only its 1.9 and one request


def test_the_icon_of_a_machine_in_no_pool_opens_its_page_and_has_nothing_to_pause(tmp_path):
    from fjotur.tray.host import LocalHost

    host = LocalHost(tmp_path / "host.toml")
    assert host.page() == "http://127.0.0.1:47315/" and host.entry() is None and host.status() == (None, None)
    host.pause()
    host.resume()
    assert list(tmp_path.iterdir()) == []


def test_a_pool_made_on_a_machine_with_more_free_than_the_model_needs_lends_its_units_only_what_it_needs(tmp_path):
    actions, _, made, _ = no_pool(tmp_path)
    actions.create_pool({"model": "Qwen/Qwen2.5-0.5B-Instruct", "keep_free_gib": 0.5})
    needs = actions._needs(catalog.shipped()["Qwen/Qwen2.5-0.5B-Instruct"], made[0]["units"])
    lent = read_settings((tmp_path / "host.toml").read_text()).units[0].memory_gib
    assert needs + 1.0 <= lent < needs + 1.1  # its weights and room for requests; 7.2 free, 0.5 kept: not all 6.7, the rest left to the front and the owner


SMALL, LARGE = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen4-35B-A3B-4bit"


@pytest.mark.parametrize("available_gib, short_gib", [(3.0, 2.2), (5.0, 0.2), (5.15, 0.1)])
def test_no_pool_is_made_while_other_programs_hold_the_memory_and_what_is_short_is_said(tmp_path, available_gib, short_gib):
    """Made all the same, it was written down as lending the 0 to 1.7 GiB there was: the model never started, or was stopped as soon as
    Fjotur's own programs had, whatever was closed afterwards."""
    actions, restarts, made, _ = no_pool(tmp_path, available_gib=available_gib)  # of 16, 4 kept
    with pytest.raises(PageError) as refused:
        actions.create_pool({"model": SMALL, "keep_free_gib": None, "lend_at_most_gib": None})
    assert (refused.value.code, refused.value.status) == ("does_not_fit", 409) and refused.value.more["short_gib"] == pytest.approx(short_gib)
    # Were nothing found lacking to go on running, as where the two are reckoned apart by a hair, it is refused in the same words.
    actions._shortage = lambda *_: None
    with pytest.raises(PageError) as refused:
        actions.create_pool({"model": SMALL, "keep_free_gib": None, "lend_at_most_gib": None})
    assert refused.value.code == "does_not_fit" and refused.value.more["shortage"]["lacks_gib"] == 0.1 and refused.value.more["shortage"]["closing_helps"]
    assert not made and not restarts and not (tmp_path / "host.toml").exists() and actions.setup()["stage"] == "no_pool"
    # so much less kept, or so much more free: made
    keep = 4 - short_gib - 0.01
    assert actions.create_pool({"model": SMALL, "keep_free_gib": keep, "anyway": True}) == {"stage": "creating"}
    assert read_settings((tmp_path / "host.toml").read_text()).units[0].memory_gib == 1.2


@pytest.mark.parametrize("limit_gib, lend_at_most_gib, short_gib", [
    ((8, 1.0), None, 0.2), ((8, 0.0), None, 1.2),  # under a memory limit nearly used up now
    ((1, 1.0), None, None),  # a limit the model never fits under: made as before
    ((None, None), 1.1, None)])  # the most its owner lends is less than the model takes
def test_a_memory_limit_and_the_most_its_owner_lends_count_as_they_do_once_the_pool_runs(tmp_path, limit_gib, lend_at_most_gib, short_gib):
    actions, _, made, _ = no_pool(tmp_path, available_gib=12.0 if limit_gib[0] else 5.35, limit_gib=limit_gib)
    asked = {"model": SMALL, "lend_at_most_gib": lend_at_most_gib}
    if short_gib is None:
        assert actions.create_pool(asked) == {"stage": "creating"} and made
        return
    with pytest.raises(PageError) as refused:
        actions.create_pool(asked)
    assert refused.value.code == "does_not_fit" and refused.value.more["short_gib"] == pytest.approx(short_gib) and not made


def test_a_pool_asked_for_before_it_is_known_what_the_machine_lends_is_not_made_either_and_its_owner_chooses_again(tmp_path):
    actions, restarts, made, _ = no_pool(tmp_path, available_gib=5.0, stocked=False)
    assert actions.create_pool({"model": SMALL}) == {"stage": "creating"}
    setup = actions.setup()
    assert setup["stage"] == actions.status()["stage"] == "no_pool" and setup["creating"]["model"] == SMALL
    assert setup["creating"]["error"]["code"] == "does_not_fit" and setup["creating"]["error"]["short_gib"] == pytest.approx(0.2)
    assert not made and not restarts and not (tmp_path / "host.toml").exists()
    assert actions.create_pool({"model": SMALL, "keep_free_gib": 2.5}) == {"stage": "creating"} and actions.setup()["stage"] == "creating" and made


def test_a_pool_is_made_as_before_for_a_model_this_machine_never_holds_alone_and_with_the_most_its_owner_lends(tmp_path):
    actions, _, _, _ = no_pool(tmp_path, available_gib=9.0)
    actions.create_pool({"model": LARGE})
    assert read_settings((tmp_path / "host.toml").read_text()).units[0].memory_gib == 5.0
    (tmp_path / "other").mkdir()
    actions, _, _, _ = no_pool(tmp_path / "other", available_gib=5.0)
    actions.create_pool({"model": SMALL, "lend_at_most_gib": 0.5})
    assert read_settings((tmp_path / "other" / "host.toml").read_text()).units[0].memory_gib == 0.5


def test_a_unit_held_while_the_pool_is_made_says_why_on_the_page():
    have = {"processes": RUNNING, "models": {MODEL: {"whole": {"state": "ready"}}},
            "yielding": {"held": True, "for": "memory", "why": "0.5 GiB short of what the owner keeps"}}
    said = creating.progress(MARKER, have, {"models": {MODEL: {"measuring": {"since": 1}}}})
    assert said["step"] == "measuring" and said["error"]["code"] == "held" and said["error"]["for"] == "memory"
    assert said["error"]["error"].startswith("0.5 GiB short of what the owner keeps") and "Keep for myself" in said["error"]["error"]


def test_a_unit_the_meeting_point_turns_away_is_said_while_the_pool_is_made_not_one_still_trying():
    turned = {"processes": {**RUNNING, "cpu": {"state": "running", "cannot_join": "refused: not a plain name"}},
              "models": {MODEL: {"whole": {"state": "ready"}}}}
    said = creating.progress(MARKER, turned, {"models": {MODEL: {"why_not": "no device has come yet"}}})
    assert said["error"] == {"code": "cannot_join", "error": "cpu: refused: not a plain name"}
    trying = {"processes": {**RUNNING, "cpu": {"state": "running", "cannot_join": "cannot reach 10.0.0.2:47311"}},
              "models": {MODEL: {"whole": {"state": "ready"}}}}
    assert creating.progress(MARKER, trying, {"models": {MODEL: {"why_not": "no device has come yet"}}})["error"] is None


def test_a_pool_made_with_memory_kept_for_the_owner_does_not_hold_for_the_owners_input(tmp_path):
    make_pool(tmp_path / "host.toml", machine="m", model=catalog.shipped()["Qwen/Qwen2.5-1.5B-Instruct"], address="a",
              network="home network", keep_free_gib=8)
    text = (tmp_path / "host.toml").read_text()
    assert "[yield]" in text and "input = false" in text and read_settings(text).yield_units == ()


def test_what_a_model_needs_lent_is_what_it_holds_in_memory_and_what_is_downloaded_is_the_whole_file(tmp_path):
    actions, _, _, _ = no_pool(tmp_path)
    models = {m["name"]: m for m in actions.setup()["models"]}
    tabled = models["Qwen/Qwen4-35B-A3B"]
    assert 20 < tabled["needs_gib"] < 21.5 and tabled["size_gib"] > 28  # it runs with some 20 GiB lent


def test_only_an_amount_its_owner_did_not_set_is_worked_out_again_for_another_model():
    from fjotur.host.no_pool import lent_for

    card = Unit("card", "whole", device="cuda", memory_gib=10.0)
    worked, own = Unit("cpu0", "whole", memory_gib=4.0, memory_worked_out=4.0), Unit("cpu1", "whole", memory_gib=5.0)
    assert [u.memory_gib for u in lent_for((worked,), 20.0, 8.0).units] == [9.0] and lent_for((worked,), 20.0, 8.0).raise_to is None
    for needs, raise_to in ((4.0, None), (4.5, None), (8.0, 8.5)):
        found = lent_for((card, own), 20.0, needs, others_gib=0.0)
        assert found.units == (own,) and found.gib == 5.0 and found.raise_to == raise_to
    assert lent_for((card, own), 20.0, 14.0, others_gib=10.0).raise_to is None  # the card lends the rest
    both = lent_for((worked, own), 20.0, 8.0)
    assert both.units[1].memory_gib == 5.0 and both.units[0].memory_gib == 9.0 and both.raise_to is None
    assert lent_for((worked,), None, 8.0).units[0].memory_gib == 4.0  # its memory cannot be read: as it is
    three = lent_for(tuple(Unit(f"cpu{i}", "whole", memory_gib=1.0) for i in range(3)), 20.0, 11.6, set_to=12.1)
    assert three.raise_to is None and 12.1 <= three.gib <= 12.13 and all(u.owner_set for u in three.units)
    assert lent_for((), 20.0, 8.0).raise_to is None


@pytest.mark.parametrize("available", [4.96, 5.09, 5.16, 5.24])
def test_a_machine_of_6_gb_is_told_on_its_page_what_it_keeps_for_a_pool_that_then_goes_on_running(tmp_path, available):
    from fjotur.host.memory import GIB as G, Lending
    from fjotur.setup import RUNNING_GIB

    free, small = [available], "Qwen/Qwen2.5-0.5B-Instruct"
    actions, _, _, _ = no_pool(tmp_path)
    actions._memory_now = lambda: Reading(5911 * 2**20, int(free[0] * G), "normal")
    said = actions.setup()
    model = next(m for m in said["models"] if m["name"] == small)
    assert model["fits_here"] and model["default"] and model["keep_free_to_fit_gib"] is None and said["memory"]["keep_free_default_gib"] == 3.0
    shown, free[0] = free[0], free[0] - 0.1  # what was shown is what is kept, whatever is free by then
    actions.create_pool({"model": small, "keep_free_gib": None, "lend_at_most_gib": None})
    free[0] = shown
    assert "keep_free_gib_worked_out = 3" in (tmp_path / "host.toml").read_text()
    made = read_settings((tmp_path / "host.toml").read_text())
    free[0] -= RUNNING_GIB  # the front, the meeting point and the host

    class Reader:
        now = staticmethod(actions._memory_now)
        holds = staticmethod(lambda pid: 0)

    time = [0.0]
    lending = Lending(Reader(), {"box.cpu": int(made.units[0].memory_gib * G)}, (), lambda *_: True, lambda _: 1, keep_free_gib=made.keep_free_gib,
                      clock=lambda: time[0], say=lambda line: None)
    for _ in range(10):
        lending.look()
        time[0] += 3
    assert not lending.out


@pytest.mark.parametrize("known", ["as the pool is made", "as it is asked for"])
@pytest.mark.parametrize("read", [True, False])
def test_a_pool_asked_for_before_it_is_known_what_a_small_machine_lends_leaves_the_model_room_too(tmp_path, known, read):
    actions, _, _, _ = no_pool(tmp_path, stocked=False)
    actions._memory_now = lambda: Reading(5911 * 2**20, int(5.1 * GIB), "normal")
    if read:
        assert actions.setup()["memory"]["cards_gib"] is None
    if known == "as it is asked for":
        actions._stocked = lambda: {"cpu": "a processor"}
    actions.create_pool({"model": "Qwen/Qwen2.5-0.5B-Instruct", "keep_free_gib": None, "lend_at_most_gib": None})
    assert "keep_free_gib_worked_out = 3" in (tmp_path / "host.toml").read_text()


def test_what_keeping_less_cannot_make_fit_is_not_offered():
    from fjotur.host.no_pool import keep_to_fit_gib

    small = Reading(6 * GIB, 4 * GIB)
    assert keep_to_fit_gib(small, 2.3) is None and keep_to_fit_gib(small, 2.0) == 2.0  # at least 2 GiB stays its owner's
    assert keep_to_fit_gib(Reading(16 * GIB, 10 * GIB), 2.3) is None  # it fits
    assert keep_to_fit_gib(None, 2.3) is None and keep_to_fit_gib(small, None) is None
    assert keep_to_fit_gib(small, 12.0, cards_gib=11.0) == 3.0


def test_what_is_lacking_is_said_with_what_would_put_it_right():
    from fjotur.host.no_pool import shortage

    def said(total, available, takes=1.95, keep=None, cards=0.0, **limit):
        return shortage(Reading(int(total * GIB), int(available * GIB), "normal", **limit), takes, cards, keep)

    assert said(8, 6) is None and shortage(None, 1.95) is None and said(8, 4, None) is None
    assert said(8, 5.94).lacks_gib == 0.1  # (never 0.0)
    a = said(8, 4.0)
    assert (a.available_gib, a.lacks_gib, a.keep_free_gib, a.effect, a.closing_helps, a.unfit) == (4.0, 2.0, 2.0, "stops", True, False)
    for available, keep, effect in ((3.9, 1.9, "slow"), (3.5, 1.5, "slow"), (3.4, None, None)):
        assert (said(8, available).keep_free_gib, said(8, available).effect) == (keep, effect)
    only_less = said(8, 7, 4.5)  # beside the 4 it keeps not even with nothing open
    assert (only_less.keep_free_gib, only_less.closing_helps, only_less.unfit) == (2.5, False, False)
    starts = shortage(Reading(8 * GIB, 5 * GIB), 4.5, 0.0, 4.0, 3.75)  # it starts once programs are closed, and goes on with less kept as well
    assert (starts.keep_free_gib, starts.closing_helps, starts.unfit) == (None, True, False)
    assert said(8, 5, 4.5).unfit
    assert said(8, 7, 7.0).unfit and said(3, 2.5).unfit
    limited = said(16, 12, limit_bytes=8 * GIB, limit_left_bytes=GIB)  # a limit is no roomier for keeping less
    assert (limited.keep_free_gib, limited.lacks_gib, limited.closing_helps) == (None, 1.0, True)
    assert said(8, 4.0, 11.95, cards=10.0).keep_free_gib == 2.0


def test_what_is_advised_is_enough_for_the_host(tmp_path):
    """The amount said to be kept or freed, taken at its word: the host neither stops the model nor keeps it out once stopped."""
    from fjotur.host.memory import Lending
    from fjotur.host.no_pool import least_gib, shortage

    model, units = catalog.shipped()[SMALL], (Unit("cpu", "whole", memory_gib=1.2),)
    for tenths in range(33, 58):
        reading = Reading(8 * GIB, tenths * GIB // 10 + 12345, "normal")
        lacking = shortage(reading, least_gib(model, units, catalog.Shelf(tmp_path), reading.total_bytes), 0.0, 4.0)
        ways = [(4.0, lacking.lacks_gib)] + ([(lacking.keep_free_gib, 0.0)] if lacking.keep_free_gib else [])
        for keep, freed in ways:
            class Reader:
                def now(self):
                    return Reading(8 * GIB, reading.available_bytes + int(freed * GIB) - GIB // 4, "normal")  # Fjotur's own programs run

                def holds(self, pid):
                    return 0
            lending = Lending(Reader(), {"box.cpu": int(1.2 * GIB)}, (), lambda *_: True, lambda _: 1, keep_free_gib=keep, clock=lambda: 0.0, say=lambda _: None)
            lending.look()
            assert lending.short is None and lending._lacks == 0, (tenths, keep, freed)


def test_the_page_is_told_what_each_model_lacks_but_not_where_only_other_machines_could_help(tmp_path):
    actions, _, _, _ = no_pool(tmp_path)
    actions._memory_now = lambda: Reading(8 * GIB, 4 * GIB, "normal")
    said = {m["name"]: m for m in actions.setup()["models"]}
    assert said[SMALL]["shortage"]["lacks_gib"] == 2.0 and said[SMALL]["shortage"]["keep_free_gib"] == 2.0  # 4 kept
    assert said[LARGE]["shortage"] is None and said[LARGE]["fits_here"] is False
    actions._memory_now = lambda: Reading(8 * GIB, 6 * GIB, "normal")
    assert {m["name"]: m for m in actions.setup()["models"]}[SMALL]["shortage"] is None
    actions._memory_now = lambda: Reading(3 * GIB, 2 * GIB, "normal")
    said = {m["name"]: m for m in actions.setup()["models"]}
    assert said[SMALL]["shortage"]["unfit"] is True and [n for n, m in said.items() if m["shortage"]] == [SMALL]


@pytest.mark.parametrize("total, available", [(total, free) for total in (4, 6, 8, 16) for free in (total * 0.3, total * 0.5, total * 0.65, total * 0.8)])
def test_what_each_model_is_said_to_lack_agrees_with_whether_its_pool_is_made(tmp_path, total, available):
    actions, _, made, _ = no_pool(tmp_path)
    actions._memory_now = lambda: Reading(int(total * GIB), int(available * GIB), "normal")
    for model in actions.setup()["models"]:
        lacking = model["shortage"]
        assert not (model["fits_here"] and lacking)
        try:
            actions.create_pool({"model": model["name"]})
            refused = None
        except PageError as e:
            refused = e
        if refused is not None:
            assert refused.code == "does_not_fit" and lacking == refused.more["shortage"] and lacking["closing_helps"], model["name"]
        else:
            assert lacking is None or not lacking["closing_helps"], model["name"]  # programs closed would not do: other machines, or less kept
            actions._creating = None
            for left in tmp_path.iterdir():
                import shutil
                shutil.rmtree(left) if left.is_dir() else left.unlink()


def test_what_is_short_is_never_said_to_be_nothing():
    from fjotur.host.memory import Lending

    class Reader:
        def now(self):
            return Reading(6 * GIB, int(5.18 * GIB), "normal")

        def holds(self, pid):
            return 0

    time, said = [0.0], []
    lending = Lending(Reader(), {"box.cpu": int(1.2 * GIB)}, (), lambda *_: True, lambda _: 1, clock=lambda: time[0], say=said.append)
    for _ in range(4):
        lending.look()
        time[0] += 3
    assert lending.out and lending.out_why[1] == {"code": "below_keep", "short_gib": 0.1} and not any("0.0 GiB" in line for line in said)


def test_a_small_machine_whose_memory_other_programs_hold_lacks_memory_and_not_another_machine(tmp_path):
    actions, restarts, made, _ = no_pool(tmp_path)
    small, free = "Qwen/Qwen2.5-0.5B-Instruct", [2.4]
    actions._memory_now = lambda: Reading(5911 * 2**20, int(free[0] * GIB), "normal")
    assert actions.setup()["memory"]["keep_free_default_gib"] == 2.0
    with pytest.raises(PageError) as refused:
        actions.create_pool({"model": small})
    assert refused.value.code == "does_not_fit" and refused.value.more["short_gib"] == 0.8 and not made and not restarts
    free[0] = 5.16  # the programs were closed
    assert actions.setup()["memory"]["keep_free_default_gib"] == 3.0
    assert actions.create_pool({"model": small}) == {"stage": "creating"} and made
    (tmp_path / "less").mkdir()
    less, _, _, _ = no_pool(tmp_path / "less")  # one that could not hold it with nothing else open needs the others
    less._memory_now = lambda: Reading(int(3.8 * GIB), 3 * GIB, "normal")  # as a machine sold with 4 GB says
    assert less.setup()["memory"]["keep_free_default_gib"] == 4.0


def test_a_machine_short_of_memory_just_now_keeps_the_default_and_its_page_offers_less(tmp_path):
    actions, _, _, _ = no_pool(tmp_path)
    small = "Qwen/Qwen2.5-0.5B-Instruct"
    for total, available, offered in ((7.74, 7.4, None), (7.74, 6.0, None), (7.74, 5.6, 3.5), (7.74, 5.3, 3.0), (7.74, 5.1, 3.0), (7.74, 3.8, None), (16, 5.0, 3.0)):
        actions._memory_now = lambda: Reading(int(total * GIB), int(available * GIB), "normal")
        said = actions.setup()
        model = next(m for m in said["models"] if m["name"] == small)
        assert said["memory"]["keep_free_default_gib"] == 4.0 and model["fits_here"] is (available >= 6.0)
        assert model["keep_free_to_fit_gib"] == offered
    actions.create_pool({"model": small, "keep_free_gib": 3, "lend_at_most_gib": None})  # as its owner pressed
    text = (tmp_path / "host.toml").read_text()
    assert read_settings(text).keep_free_gib == 3 and "keep_free_gib_worked_out" not in text


def test_a_pool_is_not_made_for_a_model_that_only_lacks_memory_just_now(tmp_path):
    actions, restarts, made, _ = no_pool(tmp_path)
    small, free = "Qwen/Qwen2.5-0.5B-Instruct", [5.0]
    actions._memory_now = lambda: Reading(int(7.74 * GIB), int(free[0] * GIB), "normal")
    actions.setup()
    free[0] = 3.9  # less than when the page looked, and under what stays its owner's
    with pytest.raises(PageError) as refused:
        actions.create_pool({"model": small})
    assert (refused.value.code, refused.value.status) == ("does_not_fit", 409)
    assert refused.value.more == {"can_anyway": False, "short_gib": 1.3, "needs_gib": 2.0, "keep_free_to_fit_gib": None, "shortage": {
        "available_gib": 3.9, "lacks_gib": 2.1, "keep_free_gib": 1.9, "effect": "slow", "closing_helps": True, "unfit": False}}
    free[0] = 5.0
    with pytest.raises(PageError) as refused:
        actions.create_pool({"model": small})
    assert refused.value.more == {"can_anyway": False, "short_gib": 0.2, "needs_gib": 2.0, "keep_free_to_fit_gib": 3.0, "shortage": {
        "available_gib": 5.0, "lacks_gib": 1.0, "keep_free_gib": 3.0, "effect": "stops", "closing_helps": True, "unfit": False}}
    assert refused.value.message.startswith(f"{small} needs 1.0 GiB more") if hasattr(refused.value, "message") else "1.0 GiB more" in str(refused.value)
    assert not made and not restarts and actions.setup()["stage"] == "no_pool" and not (tmp_path / "host.toml").exists()
    actions._stocked = lambda: None  # what it lends is known only as the pool is made
    actions.create_pool({"model": small})
    assert actions.setup()["creating"]["error"]["code"] == "does_not_fit" and not made
    assert actions.create_pool({"model": small, "keep_free_gib": 2.5}) == {"stage": "creating"} and made


def test_a_pool_is_made_for_a_model_other_machines_are_to_lend_the_rest_of(tmp_path):
    actions, _, made, _ = no_pool(tmp_path)
    actions._memory_now = lambda: Reading(int(7.74 * GIB), 5 * GIB, "normal")
    assert actions.create_pool({"model": "Qwen/Qwen2.5-14B-Instruct"}) == {"stage": "creating"} and made


def test_the_host_of_a_machine_in_no_pool_starts_and_keeps_the_token_of_its_page(tmp_path):
    """The host's own command, as the service starts it on a machine just installed: what is put together only there."""
    import os
    import subprocess
    import sys
    import urllib.error
    import urllib.request

    settings = tmp_path / "settings" / "host.toml"
    started = subprocess.Popen([sys.executable, "-m", "fjotur.host", "run", "--settings", str(settings)], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=tmp_path,
                               env={**os.environ, "HOME": str(tmp_path), "PYTHONPATH": str(ROOT / "src"), "PYTHONUNBUFFERED": "1"})
    said = []
    try:
        for line in started.stdout:
            said.append(line)
            if line.startswith("PAGE "):  # opened, or its port another's on this machine: it was looked at either way
                break
        assert any(line.startswith("NO POOL YET") for line in said) and said[-1].startswith("PAGE "), "".join(said)[-2000:]
        kept = json.loads((settings.parent / "secrets" / "page-token.json").read_text(encoding="utf-8"))
        assert kept["token"]
        if said[-1].startswith("PAGE http"):  # its port was free: what the owner's browser then reads
            for path, token, status in (("/", "", 200), ("/api/setup", "", 403), ("/api/setup", kept["token"], 200)):
                asked = urllib.request.Request(f"http://127.0.0.1:{kept['port']}{path}", headers={"X-Fjotur-Token": token})
                try:
                    answered = urllib.request.urlopen(asked, timeout=60).status
                except urllib.error.HTTPError as e:
                    answered = e.code
                assert answered == status, (path, bool(token))
    finally:
        started.stdin.close()
        started.wait(60)
        started.stdout.close()


@pytest.mark.parametrize("limit_gib, made_at_once", [((8, 1.0), False), ((8, 0.0), False), ((1, 1.0), True), ((8, 8.0), True)])
def test_a_memory_limit_nearly_used_up_now_is_memory_to_be_freed_and_one_the_model_never_fits_under_is_not(tmp_path, limit_gib, made_at_once):
    actions, _, made, _ = no_pool(tmp_path, available_gib=12.0, limit_gib=limit_gib)
    asked = {"model": "Qwen/Qwen2.5-0.5B-Instruct"}
    if made_at_once:
        assert actions.create_pool(asked) == {"stage": "creating"} and made
        return
    with pytest.raises(PageError) as refused:
        actions.create_pool(asked)
    assert refused.value.code == "does_not_fit" and refused.value.more["short_gib"] > 0 and not made


def test_a_retired_model_is_not_offered_to_a_new_pool_and_the_one_to_use_is_said(tmp_path):
    import dataclasses

    actions, _, made, _ = no_pool(tmp_path)
    old, new = "Qwen/Qwen2.5-32B-Instruct", "Qwen/Qwen3.8-27B"
    actions._models = {**actions._models, old: dataclasses.replace(actions._models[old], instead=new)}
    assert old not in [m["name"] for m in actions.setup()["models"]]
    with pytest.raises(PageError) as refused:
        actions.create_pool({"model": old})
    assert (refused.value.code, refused.value.status, refused.value.more) == ("retired", 409, {"instead": new}) and not made
    with pytest.raises(PageError) as refused:
        actions.create_pool({"model": "o/none"})
    assert old not in refused.value.more["available"] and new in refused.value.more["available"]


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_where_the_memory_does_not_come_back_by_itself_what_fjotur_takes_is_asked_for_too(tmp_path, system):
    """With 6 GB and 1.22 GiB over what its owner kept it was made, and stopped 21 seconds later; with 0.25 more it went on."""
    actions, _, made, _ = no_pool(tmp_path, system=system)
    free = [3.723]
    actions._memory_now = lambda: Reading(5911 * 2**20, int(free[0] * GIB), "normal")
    with pytest.raises(PageError) as refused:
        actions.create_pool({"model": SMALL, "keep_free_gib": 2.5})
    assert refused.value.more["short_gib"] == 0.3 and not made
    free[0] = 3.96
    assert actions.create_pool({"model": SMALL, "keep_free_gib": 2.5, "anyway": True}) == {"stage": "creating"} and made


def test_a_mac_with_8_gb_just_started_may_make_a_pool_with_what_was_enough_for_one_that_went_on_and_is_advised_more(tmp_path):
    """As measured on a virtual one: 2.81 GiB free with 1.5 kept, ten questions answered in ten minutes, and never stopped."""
    actions, _, made, _ = no_pool(tmp_path)
    actions._memory_now = lambda: Reading(8 * GIB, int(2.81 * GIB), "normal")
    small = next(m for m in actions.setup()["models"] if m["name"] == SMALL)
    assert small["needs_gib"] == 2.0 and small["starts_gib"] == 1.2 and not small["fits_here"] and small["keep_free_to_fit_gib"] is None  # the page weighs what is kept against that itself
    with pytest.raises(PageError) as refused:
        actions.create_pool({"model": SMALL, "keep_free_gib": 1.7})
    assert refused.value.more["short_gib"] == 0.1 and not refused.value.more["can_anyway"] and not made
    with pytest.raises(PageError) as refused:
        actions.create_pool({"model": SMALL, "keep_free_gib": 1.5})
    assert refused.value.more["short_gib"] == 0.0 and refused.value.more["can_anyway"] and not made
    assert actions.create_pool({"model": SMALL, "keep_free_gib": 1.5, "anyway": True}) == {"stage": "creating"} and made


def test_a_model_that_would_start_and_soon_be_stopped_is_said_to_lack_memory_and_its_owner_may_have_the_pool_made_all_the_same(tmp_path):
    """Between what it takes to start and what it takes to go on, by which it is said to fit."""
    actions, _, made, _ = no_pool(tmp_path)
    actions._memory_now = lambda: Reading(8 * GIB, int(5.6 * GIB), "normal")
    small = next(m for m in actions.setup()["models"] if m["name"] == SMALL)
    assert not small["fits_here"] and small["shortage"]["lacks_gib"] == 0.4 and small["shortage"]["closing_helps"] and small["keep_free_to_fit_gib"] == 3.5
    for _ in range(2):  # asked for again with nothing changed, it is not made either: only looked at again
        with pytest.raises(PageError) as refused:
            actions.create_pool({"model": SMALL})
        assert refused.value.code == "does_not_fit" and refused.value.more["can_anyway"] and refused.value.more["short_gib"] == 0.0 and not made
    with pytest.raises(PageError) as refused:
        actions.create_pool({"model": SMALL, "anyway": "yes"})
    assert refused.value.code == "bad_request" and not made
    assert actions.create_pool({"model": SMALL, "anyway": True}) == {"stage": "creating"} and made


def test_keeping_as_much_less_as_is_advised_makes_the_pool_without_another_question(tmp_path):
    actions, _, made, _ = no_pool(tmp_path)
    actions._memory_now = lambda: Reading(8 * GIB, int(5.6 * GIB), "normal")
    with pytest.raises(PageError) as refused:
        actions.create_pool({"model": SMALL})
    assert actions.create_pool({"model": SMALL, "keep_free_gib": refused.value.more["shortage"]["keep_free_gib"]}) == {"stage": "creating"} and made


def test_an_owner_who_chose_to_have_the_pool_made_all_the_same_is_not_asked_again_with_less_free_by_then(tmp_path):
    """Its model waits then until there is room; what it is lent is written down as what it takes, and not as what was free."""
    for name, stocked in (("known", True), ("found", False)):
        (tmp_path / name).mkdir()
        actions, _, made, _ = no_pool(tmp_path / name, stocked=stocked)
        actions._memory_now = lambda: Reading(8 * GIB, int(4.5 * GIB), "normal")  # 4 kept: too little to start by now
        assert actions.create_pool({"model": SMALL, "keep_free_gib": 4, "anyway": True}) == {"stage": "creating"} and made
        assert read_settings((tmp_path / name / "host.toml").read_text()).units[0].memory_gib == 1.2


def test_what_the_page_said_a_moment_ago_to_fit_is_made_with_a_little_less_free_and_looked_at_anew_after_that(tmp_path):
    now, free = [1000.0], [6.1]
    actions, _, made, _ = no_pool(tmp_path, clock=lambda: now[0])
    actions._memory_now = lambda: Reading(8 * GIB, int(free[0] * GIB), "normal")

    def refused():
        with pytest.raises(PageError) as raised:
            actions.create_pool({"model": SMALL, "keep_free_gib": 4})
        assert not made
        return raised.value.more["can_anyway"]

    fits = lambda: next(m for m in actions.setup()["models"] if m["name"] == SMALL)["fits_here"]  # noqa: E731
    assert fits()
    free[0] = 5.1  # too little even to start
    assert refused() is False
    free[0] = 5.8
    now[0] += 60  # said too long ago
    assert refused() is True
    assert not fits() and refused() is True  # the page says so by now: trying again only looks again
    free[0] = 6.1
    assert fits()
    free[0], now[0] = 5.8, now[0] + 5
    assert actions.create_pool({"model": SMALL, "keep_free_gib": 4}) == {"stage": "creating"} and made


def test_a_little_less_free_as_the_pool_is_made_than_when_it_was_asked_for_is_no_new_question(tmp_path):
    actions, _, made, _ = no_pool(tmp_path)
    free = iter([6.1, 5.9])
    last = [6.1]
    def now():
        last[0] = next(free, last[0])
        return Reading(8 * GIB, int(last[0] * GIB), "normal")
    actions._memory_now = now
    assert actions.create_pool({"model": SMALL, "keep_free_gib": 4}) == {"stage": "creating"}
    assert made and (actions.setup()["creating"] or {}).get("error") is None
    # Not known yet what the machine lends as it was asked for: whether it goes on is asked as soon as it is.
    (tmp_path / "later").mkdir()
    later, _, made, _ = no_pool(tmp_path / "later", stocked=False)
    later._memory_now = lambda: Reading(8 * GIB, int(5.6 * GIB), "normal")
    assert later.create_pool({"model": SMALL, "keep_free_gib": 4}) == {"stage": "creating"} and not made
    assert later.setup()["creating"]["error"]["can_anyway"] is True
