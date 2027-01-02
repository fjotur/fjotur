"""The page's "update this machine": it says only that, and is told nothing but what is on the lists."""

import json
import threading

import pytest
from test_host_page import TOKEN, actions_on, ask, page  # noqa: F401 - the page's own fixture
from test_no_pool import no_pool

from fjotur.host.page import PageError
from fjotur.host.update_here import CODES, STATES, UPDATING, Busy, HoldNewJobs, UpdateHere, view

SECRET = "/srv/models/a-private-folder"


class Updates:
    def __init__(self, said=None, fails=None):
        self.now, self.fails, self.begun = said or {"state": "available", "version": "1.13.0"}, fails, []

    def begin(self, *given, **more):
        if self.fails:
            raise self.fails
        self.begun.append((given, more))
        self.now = {"state": "fetching", "version": "1.13.0", "done_bytes": 0, "total_bytes": 9}

    def said(self):
        if isinstance(self.now, Exception):
            raise self.now
        return self.now


def here(updates, **at_work):
    said = []
    made = UpdateHere(updates, lambda: at_work, said.append)
    made.logged = said
    return made


def test_only_what_is_on_the_lists_is_told():
    everything = {"version": "1.13.0", "from": "1.12.0", "done_bytes": 1, "total_bytes": 2, "short_bytes": 3, "code": "no_room",
                  "why": f"No space left on device: {SECRET}", "path": SECRET, "url": "https://driver.example/x"}
    for state, more in STATES.items():
        assert view({"state": state, **everything}) == {"state": state, "version": "1.13.0", **{k: everything[k] for k in more}}
    for none in ({}, {"state": None}, {"state": "broken"}, {"state": ["failed"]}):
        assert view({**none, **everything}) is None
    for name, value in (("version", f"1.13.0 {SECRET}"), ("version", "1.13"), ("version", 1), ("code", SECRET), ("short_bytes", -1), ("short_bytes", True), ("short_bytes", "3")):
        assert name not in view({"state": "failed", **everything, name: value}), (name, value)
    assert CODES >= {"not_ours", "driver_first"}


def test_the_request_names_no_version_no_address_and_no_path():
    updates = Updates()
    for body in ({"version": "1.0.0"}, {"to": "1.13.0"}, {"url": "https://driver.example/x.whl"}, {"path": SECRET}, {"force": True}):
        with pytest.raises(PageError) as refused:
            here(updates).begin(body)
        assert (refused.value.code, refused.value.status) == ("bad_request", 400)
    assert updates.begun == []
    assert here(updates).begin({}) == {"started": True, "update": {"state": "fetching", "version": "1.13.0", "done_bytes": 0, "total_bytes": 9}}
    assert updates.begun == [((), {})]  # the one that works is told nothing either: it goes by what is signed


def test_it_waits_for_jobs_and_batches_to_end_and_is_begun_once():
    updates = Updates()
    with pytest.raises(PageError) as refused:
        here(updates, jobs=2, batches=[]).begin({})
    assert (refused.value.code, refused.value.status, refused.value.more) == ("busy", 409, {"jobs": 2}) and updates.begun == []
    with pytest.raises(PageError) as refused:
        here(Updates(fails=Busy())).begin({})
    assert (refused.value.code, refused.value.status) == ("updating", 409)


def test_no_second_one_is_begun_while_one_is_under_way_or_watched_however_fast_it_is_pressed():
    for state in ("fetching", "checking", "waiting", "restarting", "watching", "restart_computer"):
        updates = Updates(said={"state": state, "version": "1.13.0"})
        with pytest.raises(PageError) as refused:
            here(updates).begin({})
        assert (refused.value.code, refused.value.status) == ("updating", 409) and updates.begun == [], state
    for state in ("available", "failed", "updated", "current"):
        updates = Updates(said={"state": state, "version": "1.13.0"})
        assert here(updates).begin({})["started"] and len(updates.begun) == 1
    updates, answers = Updates(), []
    both, pressed = here(updates), threading.Barrier(8)

    def press():
        pressed.wait()
        try:
            answers.append(both.begin({})["started"])
        except PageError as error:
            answers.append(error.code)

    pressing = [threading.Thread(target=press) for _ in range(8)]
    for one in pressing:
        one.start()
    for one in pressing:
        one.join(10)
    assert sorted(map(str, answers)) == ["True"] + ["updating"] * 7 and len(updates.begun) == 1


def test_what_went_wrong_is_in_the_log_and_not_in_the_answer():
    broken = here(Updates(fails=OSError(28, "No space left on device", SECRET)))
    with pytest.raises(PageError) as refused:
        broken.begin({})
    assert refused.value.code == "not_begun" and SECRET not in str(refused.value) + json.dumps(refused.value.more) and SECRET in broken.logged[0]
    unsaid = here(Updates(said=RuntimeError(SECRET)))
    assert unsaid.status() == {} and SECRET in unsaid.logged[0]  # and the rest of the status goes on


def test_over_the_page_it_takes_the_pages_token_and_its_own_origin(page):  # noqa: F811
    server, actions = page
    updates = Updates()
    actions.update = here(updates).begin
    for headers in ({}, {"X-Fjotur-Token": "wrong"}, {"X-Fjotur-Token": TOKEN, "Origin": "https://other.example"}, {"X-Fjotur-Token": TOKEN, "Host": "other.example"}):
        assert ask(server, "POST", "/api/update", {}, headers)[0] == 403, headers
    assert ask(server, "GET", "/api/update", headers={"X-Fjotur-Token": TOKEN})[0] == 404 and updates.begun == []
    status, raw = ask(server, "POST", "/api/update", {"version": "1.0.0"}, {"X-Fjotur-Token": TOKEN})
    assert status == 400 and json.loads(raw)["code"] == "bad_request" and updates.begun == []
    for no_object in ([], ["1.0.0"], "1.0.0", 0):
        assert ask(server, "POST", "/api/update", no_object, {"X-Fjotur-Token": TOKEN})[0] == 400 and updates.begun == [], no_object
    status, raw = ask(server, "POST", "/api/update", {}, {"X-Fjotur-Token": TOKEN})
    assert status == 202 and json.loads(raw)["started"] is True and len(updates.begun) == 1


def test_the_host_says_it_in_the_status_and_where_it_cannot_do_it_says_so(tmp_path):
    actions, _ = actions_on(tmp_path, [])
    assert "update" not in actions.status()
    with pytest.raises(PageError) as refused:
        actions.update({})
    assert (refused.value.code, refused.value.status) == ("not_built", 501)
    updates = Updates()
    actions.updating = UpdateHere(updates, actions.at_work, print)
    assert actions.status()["update"] == {"state": "available", "version": "1.13.0"}
    actions.batches = type("Batches", (), {"open_batches": lambda self: ["batch_1"]})()
    with pytest.raises(PageError) as refused:
        actions.update({})
    assert refused.value.more == {"batches": ["batch_1"]}
    actions.batches = None
    (tmp_path / "status.json").write_text(json.dumps({"processes": {"pc.programs": {"jobs_now": {"running": 1}}, "pc.cpu": {"jobs_now": None}}}))  # run here for another machine's job service, as its unit says it
    with pytest.raises(PageError) as refused:
        actions.update({})
    assert refused.value.more == {"jobs": 1} and updates.begun == []
    (tmp_path / "status.json").write_text(json.dumps({"processes": {"pc.programs": {"jobs_now": {"running": 0}}}}))
    assert actions.update({})["started"] and len(updates.begun) == 1


def test_the_jobs_an_update_would_end_are_those_running_and_not_those_in_line(tmp_path):
    actions, _ = actions_on(tmp_path, [])
    jobs = [{"state": "running"}, {"state": "queued"}, {"state": "queued"}]
    actions.job_desk = type("Desk", (), {"open_jobs": lambda self, caller: jobs, "room": lambda self: None})()
    assert actions.jobs_running() == 1 and actions.at_work()["jobs"] == 3
    del jobs[0]
    assert actions.jobs_running() == 0 and actions.at_work()["jobs"] == 2  # or an update would wait for jobs that wait for it


def test_new_jobs_wait_from_the_press_until_the_new_version_runs_or_the_update_has_failed():
    updates = Updates()
    made = here(updates)
    for state in STATES:
        updates.now = {"state": state, "version": "1.13.0"}
        assert made.no_new_jobs() == (UPDATING if state in ("fetching", "checking", "waiting", "restarting") else None), state
    updates.now = RuntimeError(SECRET)
    assert made.no_new_jobs() is None and made.logged == []


def test_the_workers_are_told_at_each_turn_while_no_job_may_start_and_that_they_may_until_it_is_heard():
    why, told, down = [None], [], set()

    def tell(worker, line):
        if worker in down:
            return False
        told.append((worker, json.loads(line)["no_new_jobs"]))
        return True

    hold = HoldNewJobs(lambda: why[0], ["jobs", "pc.programs"], tell)
    assert hold.look() is None
    assert told == []  # nothing was held: nothing to say
    why[0] = UPDATING
    assert hold.look() == UPDATING
    hold.look()
    assert told == [("jobs", UPDATING), ("pc.programs", UPDATING)] * 2  # one started again between them has heard it too
    told.clear()
    why[0] = None
    down.add("pc.programs")
    hold.look()
    assert told == [("jobs", None)]
    down.clear()
    hold.look()
    hold.look()
    assert told == [("jobs", None), ("pc.programs", None)]


def test_status_and_pool_say_why_jobs_wait_and_nothing_once_they_start_again():
    from fjotur.app import pool_lines, status_lines

    lender = {"machine": "pc", "join": "driver.example:47311", "no_new_jobs": UPDATING}
    assert f"  no new command job starts here for now: {UPDATING}; those waiting start by themselves after" in status_lines(lender, 1.0, None)
    driver = {**lender, "takes_jobs": True, "driver": True}
    said = f"no new command job starts on any machine of the pool for now: {UPDATING}; those waiting start by themselves after"
    assert f"  {said}" in status_lines(driver, 1.0, None)
    assert pool_lines({}, 1.0, {"queued": 2}, driver)[-2:] == ["  command jobs: 2 queued", f"    {said}"]
    del driver["no_new_jobs"]
    assert "no new command job" not in "\n".join([*status_lines(driver, 1.0, None), *pool_lines({}, 1.0, {"queued": 2}, driver)])


def test_a_machine_in_no_pool_is_updated_from_its_page_too(tmp_path):
    actions = no_pool(tmp_path)[0]
    assert "update" not in actions.status()
    with pytest.raises(PageError) as refused:
        actions.update({})
    assert (refused.value.code, refused.value.status) == ("not_built", 501)
    updates = Updates()
    actions.updating = UpdateHere(updates, dict, print)  # as its host sets it: there are no jobs without a pool
    assert actions.status()["update"] == {"state": "available", "version": "1.13.0"} and actions.status()["stage"] == "no_pool"
    with pytest.raises(PageError) as refused:
        actions.update({"version": "1.0.0"})
    assert refused.value.code == "bad_request" and updates.begun == []
    assert actions.update({})["started"] and len(updates.begun) == 1
