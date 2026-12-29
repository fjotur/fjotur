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


def no_pool(tmp_path, *, reach=None, port_free=True, make=None, stock=None, clock=None, stocked=True, available_gib=7.2, limit_gib=(None, None)):
    restarts, made, looked = [], [], []

    def making(settings, **given):
        made.append(given)
        return (make or make_pool)(settings, **given)

    def free(port):
        looked.append(port)
        return port_free

    actions = NoPool(tmp_path / "host.toml", machine=lambda: "mbp", system="Darwin", reach=reach or Reach(), meet_port=47311,
                     models=catalog.shipped(), shelf=catalog.Shelf(tmp_path / "models"), default_for=default_model,
                     memory_now=lambda: Reading(16 * GIB, int(available_gib * GIB), limit_bytes=limit_gib[0] and limit_gib[0] * GIB,
                                                limit_left_bytes=limit_gib[1] if limit_gib[1] is None else int(limit_gib[1] * GIB)),
                     stock=stock or (lambda: {"cpu": "a processor"}), stocked=lambda: {"cpu": "a processor"} if stocked else None,
                     make_pool=making, port_free=free,
                     restart=restarts.append, clock=clock or (lambda: 1000.0), start=lambda work: work())
    return actions, restarts, made, looked


@pytest.fixture(autouse=True)
def lend_the_processor(monkeypatch):
    monkeypatch.setattr("fjotur.host.no_pool.propose", lambda stock: (Unit("cpu", "whole", memory_gib=4.0),))


def test_the_default_model_is_the_one_for_what_the_machine_lends_now_not_for_what_it_has():
    assert default_model(None) == default_model(0.0) == default_model(4.8) == "Qwen/Qwen2.5-0.5B-Instruct"
    assert default_model(4.9) == default_model(8.0) == "Qwen/Qwen2.5-1.5B-Instruct"
    assert default_model(8.1) == default_model(40.0) == "Qwen/Qwen3.5-4B"


def test_each_defaults_least_is_what_it_needs_with_room_for_requests_and_the_drivers_own_programs(tmp_path):
    from fjotur.host.no_pool import needs_gib
    from fjotur.setup import DEFAULTS_BY_LENDABLE, FOR_REQUESTS_GIB, OWN_PROGRAMS_GIB

    models, shelf = catalog.shipped(), catalog.Shelf(tmp_path)
    for least, name in DEFAULTS_BY_LENDABLE[:-1]:
        needed = needs_gib(models[name], (), shelf) + FOR_REQUESTS_GIB + OWN_PROGRAMS_GIB
        assert needed <= least < needed + 0.15, name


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


def test_a_machine_in_no_pool_says_what_making_one_here_would_be(tmp_path):
    actions, _, _, _ = no_pool(tmp_path)
    said = actions.setup()
    assert said["stage"] == "no_pool" and said["creating"] is None
    assert said["machine"] == {"name": "mbp", "system": "Darwin", "memory_total_gib": 16.0, "available_gib": 7.2}
    assert said["memory"] == {"keep_free_default_gib": 4.0, "keep_free_gib": None, "lend_at_most_gib": None, "lendable_now_gib": 3.2,
                              "cards_gib": 0.0}
    assert said["network"] == {"ready": True, "problems": []}
    models = {m["name"]: m for m in said["models"]}
    small, large = models["Qwen/Qwen2.5-1.5B-Instruct"], models["Qwen/Qwen2.5-32B-Instruct"]
    assert models["Qwen/Qwen2.5-0.5B-Instruct"]["default"] and not small["default"] and not large["default"] and small["short"] == "Qwen2.5-1.5B"
    assert small["fits_here"] and not large["fits_here"] and not small["downloaded"]
    assert small["needs_gib"] > small["size_gib"] * 0.9 and large["needs_gib"] > 30  # the weights, over what placement may fill
    assert json.dumps(said)  # as the page reads it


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
    actions, restarts, made, _ = no_pool(tmp_path, reach=reach)
    assert actions.create_pool({"model": "Qwen/Qwen2.5-1.5B-Instruct", "keep_free_gib": 4.1, "lend_at_most_gib": None}) == {"stage": "creating"}
    assert reach.opened == [47311] and restarts and made[0]["keep_free_gib"] == 4.1
    settings = read_settings((tmp_path / "host.toml").read_text())
    assert settings.machine == "mbp" and settings.front.model == "Qwen/Qwen2.5-1.5B-Instruct"
    assert settings.pool.address == "Mac-mini.local:47311" and [u.name for u in settings.units] == ["cpu"]
    assert settings.units[0].memory_gib == 2.4  # 3.1 may be lent (7.2 GiB free, 4.1 kept): the model and one request, the rest left to the driver's own programs
    assert settings.keep_free_gib == 4.1 and settings.lend_at_most_gib is None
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
    actions, restarts, made, _ = no_pool(tmp_path, reach=Reach(refuse="the firewall needs an administrator to say yes"))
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

    actions, restarts, _, _ = no_pool(tmp_path)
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
    assert actions.create_pool({"model": MODEL}) == {"stage": "creating"} and restarts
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
    actions, restarts, _, _ = no_pool(tmp_path, make=make)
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


SMALL, LARGE = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-32B-Instruct"


@pytest.mark.parametrize("available_gib, short_gib", [(3.0, 2.5), (5.0, 0.5), (5.4, 0.1)])
def test_no_pool_is_made_while_other_programs_hold_the_memory_and_what_is_short_is_said(tmp_path, available_gib, short_gib):
    """Made all the same, it was written down as lending the 0 to 1.7 GiB there was: the model never started, or was stopped as soon as
    Fjotur's own programs had, whatever was closed afterwards."""
    actions, restarts, made, _ = no_pool(tmp_path, available_gib=available_gib)  # of 16, 4 kept
    with pytest.raises(PageError) as refused:
        actions.create_pool({"model": SMALL, "keep_free_gib": None, "lend_at_most_gib": None})
    assert (refused.value.code, refused.value.status) == ("does_not_fit", 409) and refused.value.more["short_gib"] == pytest.approx(short_gib)
    assert not made and not restarts and not (tmp_path / "host.toml").exists() and actions.setup()["stage"] == "no_pool"
    # so much less kept, or so much more free: made
    keep = 4 - short_gib - 0.01
    assert actions.create_pool({"model": SMALL, "keep_free_gib": keep}) == {"stage": "creating"}
    assert read_settings((tmp_path / "host.toml").read_text()).units[0].memory_gib == 1.2


@pytest.mark.parametrize("limit_gib, lend_at_most_gib, short_gib", [
    ((8, 1.0), None, 0.5), ((8, 0.0), None, 1.5),  # under a memory limit nearly used up now
    ((1, 1.0), None, None),  # a limit the model never fits under: made as before
    ((None, None), 1.3, 0.1), ((None, None), 1.1, None)])  # the most its owner lends leaves Fjotur's programs no more room; less than the model takes
def test_a_memory_limit_and_the_most_its_owner_lends_count_as_they_do_once_the_pool_runs(tmp_path, limit_gib, lend_at_most_gib, short_gib):
    actions, _, made, _ = no_pool(tmp_path, available_gib=12.0 if limit_gib[0] else 5.35, limit_gib=limit_gib)
    asked = {"model": SMALL, "lend_at_most_gib": lend_at_most_gib}
    if short_gib is None:
        assert actions.create_pool(asked) == {"stage": "creating"} and made
        return
    with pytest.raises(PageError) as refused:
        actions.create_pool(asked)
    assert refused.value.code == "does_not_fit" and refused.value.more["short_gib"] == pytest.approx(short_gib) and not made


def test_a_mac_with_8_gb_just_started_makes_its_pool_with_what_was_enough_for_the_version_before(tmp_path):
    actions, _, made, _ = no_pool(tmp_path, available_gib=2.99)  # with 1.5 kept, ten questions were answered and none stopped it
    assert actions.create_pool({"model": SMALL, "keep_free_gib": 1.5}) == {"stage": "creating"} and made


def test_a_pool_asked_for_before_it_is_known_what_the_machine_lends_is_not_made_either_and_its_owner_chooses_again(tmp_path):
    actions, restarts, made, _ = no_pool(tmp_path, available_gib=5.0, stocked=False)
    assert actions.create_pool({"model": SMALL}) == {"stage": "creating"}
    setup = actions.setup()
    assert setup["stage"] == actions.status()["stage"] == "no_pool" and setup["creating"]["model"] == SMALL
    assert setup["creating"]["error"]["code"] == "does_not_fit" and setup["creating"]["error"]["short_gib"] == pytest.approx(0.5)
    assert not made and not restarts and not (tmp_path / "host.toml").exists()
    assert actions.create_pool({"model": SMALL, "keep_free_gib": 3}) == {"stage": "creating"} and actions.setup()["stage"] == "creating" and made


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
    assert tabled["needs_gib"] == 19.5 and tabled["size_gib"] > 28  # it runs with some 20 GiB lent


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
