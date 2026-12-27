"""The batch contract, version 1 (docs/web-api.md, "The batch contract"), as a program on this machine that holds the
batches' token sees it: what it may count on, and what it is refused. A change that breaks one of these breaks every
program built on the contract: it is a new version of the contract, not a fix to this file."""

import base64
import http.client
import json

import pytest

from fjotur.batch.desk import Desk, Refused
from fjotur.batch.ledger import Ledger
from fjotur.batch.schedule import Scheduler, Seats, Sent
from fjotur.host.page import BATCH_API, PageServer

PAGE, BATCHES = "page-t0ken", "batches-t0ken"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
STATES = {"scheduled", "running", "waiting_for", "done", "cancelled", "expired"}
PIECE_STATES = {"waiting", "done", "failed", "unreadable", "too_long"}


class Batches:
    """The host's actions as far as batches go: a desk on a ledger and a scheduler, against an entry that needs no model."""

    def __init__(self, desk):
        self.desk = desk

    def entry(self):
        return None

    def hand_in_batch(self, caller, body):
        files = [type("Handed", (), {"name": f["name"], "data": base64.b64decode(f["data"])}) for f in body["files"]]
        return self.desk.hand_in(caller, body["model"], body["instruction"], body["shape"], files,
                                 settings=body.get("settings"), trial=bool(body.get("trial")), intent=body.get("intent"))

    def models(self):
        return {"models": [{"id": MODEL, "state": "warm"}]}

    def batch_list(self, caller):
        return self.desk.listed(caller)

    def batch_progress(self, caller, batch):
        return self._found(lambda: self.desk.progress(caller, batch))

    def batch_results(self, caller, batch):
        return self._found(lambda: self.desk.results(caller, batch))

    def batch_export(self, caller, batch):
        return self._found(lambda: self.desk.export(caller, batch))

    def batch_cancel(self, caller, batch):
        return self._found(lambda: self.desk.cancel(caller, batch))

    def batch_retry(self, caller, batch, body):
        return self._found(lambda: self.desk.retry(caller, batch, body.get("instruction"), body.get("pieces"), draft=bool(body.get("draft"))))

    def plan_get(self, caller, plan):
        return self._found(lambda: self.desk.plan(caller, plan))

    def plan_start(self, caller, plan, body):
        return self._found(lambda: self.desk.start_plan(caller, plan, body.get("intent")))

    @staticmethod
    def _found(do):
        from fjotur.batch.ledger import NotFound
        from fjotur.host.page import PageError

        try:
            return do()
        except NotFound as why:
            raise PageError("not_found", str(why), 404) from None
        except Refused as why:
            raise PageError(why.code, str(why), 400) from None


@pytest.fixture
def host(tmp_path):
    def send(body, behind, stopped):
        text = body["messages"][-1]["content"]
        if "bad" in text:
            return Sent(200, {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]}, ("pc.card",))
        return Sent(200, {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 9, "completion_tokens": 1}}, ("pc.card",))

    book = Ledger(str(tmp_path / "batches.db"), lambda: 1000.0, weights_of=lambda model: "a" * 64)
    runs = Scheduler(book, send, lambda: {MODEL: Seats(8)}, clock=lambda: 1000.0, start=lambda run: run())
    files = tmp_path / "web"
    files.mkdir()
    server = PageServer(Batches(Desk(book, runs, lambda requests: None, lambda model: None)), files, PAGE, port=0,
                        batches_token=BATCHES)
    yield server, runs
    server.close()


def call(server, method, path, body=None, caller="alice", token=BATCHES):
    link = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    headers = {"Host": f"127.0.0.1:{server.port}", "X-Fjotur-Token": token, **({"X-Fjotur-Caller": caller} if caller else {})}
    link.request(method, path, None if body is None else json.dumps(body).encode(), headers)
    answer = link.getresponse()
    raw, said = answer.read(), answer.getheader("X-Fjotur-Batch-API")
    link.close()
    return answer.status, json.loads(raw) if raw else None, said


def hand(texts, **more):
    return {"model": MODEL, "instruction": "整理", "shape": {"kind": "text"},
            "files": [{"name": f"{n}.txt", "data": base64.b64encode(t.encode()).decode()} for n, t in enumerate(texts)], **more}


def test_handing_in_following_and_reading_back_a_batch_answers_in_the_fields_the_contract_promises(host):
    server, runs = host
    status, batch, version = call(server, "POST", "/api/batches", hand(["一份", "bad"], intent="night-1"))
    assert status == 200 and version == BATCH_API == "2.0"
    for key in ("id", "model", "instruction", "shape", "settings", "state", "counts", "created_at", "plan", "weights", "usage"):
        assert key in batch, key
    assert batch["state"] in STATES and batch["counts"]["total"] == 2
    again = call(server, "POST", "/api/batches", hand(["一份", "bad"], intent="night-1"))[1]
    assert again["id"] == batch["id"]  # the same intent again: the same batch, not a second one
    runs.round()
    status, progress, _ = call(server, "GET", f"/api/batches/{batch['id']}")
    assert status == 200 and progress["state"] == "done"
    assert set(progress["counts"]) >= {"total", "done", "failed", "waiting", "running", "unreadable", "too_long"}
    assert progress["usage"] == {"prompt_tokens": 9, "completion_tokens": 1, "seconds": 0.0, "pieces": 2}  # the failed one was computed too
    assert [b["id"] for b in call(server, "GET", "/api/batches")[1]["batches"]] == [batch["id"]]
    pieces = call(server, "GET", f"/api/batches/{batch['id']}/results")[1]["pieces"]
    for piece in pieces:
        assert set(piece) >= {"n", "place", "state", "value", "code", "reason", "machines", "usage", "tries", "used"}
        assert piece["state"] in PIECE_STATES and (piece["tries"], piece["used"]) == (1, 1)
    assert [(p["state"], p["code"]) for p in pieces] == [("done", None), ("failed", "empty")]
    plan = call(server, "GET", f"/api/plans/{batch['plan']}")[1]
    assert set(plan) >= {"id", "spec_hash", "spec", "state"} and plan["spec"]["method"]["weights"] == "a" * 64
    status, cancelled, _ = call(server, "POST", f"/api/batches/{batch['id']}/cancel")
    assert status == 200 and cancelled["state"] in STATES


def test_what_the_batches_token_is_refused_is_part_of_the_contract(host):
    server, _ = host
    theirs = call(server, "POST", "/api/batches", hand(["一份"]), caller="bob")[1]["id"]
    owners = call(server, "POST", "/api/batches", hand(["一份"]), caller=None, token=PAGE)[1]["id"]
    for batch in (theirs, owners):  # another name's batch, or the owner's, is not there for this one
        status, said, version = call(server, "GET", f"/api/batches/{batch}")
        assert (status, said["code"], version) == (404, "not_found", "2.0")
    status, said, _ = call(server, "GET", "/api/batches", caller=None)
    assert (status, said["code"]) == (400, "bad_caller")
    status, said, _ = call(server, "DELETE", f"/api/batches/{theirs}", caller="bob")
    assert (status, said["code"]) == (403, "bad_token")
    status, said, _ = call(server, "GET", "/api/endpoint")
    assert (status, said["code"]) == (403, "bad_token")
    status, said, _ = call(server, "GET", "/api/batches", token="wrong")
    assert (status, said["code"]) == (403, "bad_token")  # the token changed (the host started again): read the file again


def test_the_models_a_batch_may_name_are_read_like_the_pool_and_written_by_no_one(host):
    server, _ = host
    status, said, version = call(server, "GET", "/api/models", caller=None)
    assert (status, version) == (200, "2.0") and said == {"models": [{"id": MODEL, "state": "warm"}]}
    assert call(server, "GET", "/api/pool", caller=None)[0] != 403 and call(server, "GET", "/api/status", caller=None)[0] != 403
    for path, token in (("/api/models", "none"), ("/api/jobs", BATCHES), ("/api/record", BATCHES)):
        status, said, _ = call(server, "GET", path, caller=None, token=token)
        assert (status, said["code"]) == (403, "bad_token"), path
    for method in ("POST", "PUT", "DELETE"):
        status, said, _ = call(server, method, "/api/models", {}, caller=None)
        assert (status, said["code"]) == (403, "bad_token")
    status, said, _ = call(server, "GET", "/api/models/x", caller=None)
    assert (status, said["code"]) == (404, "not_found")
    link = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    link.request("GET", "/api/models", headers={"Host": "attacker.example"})  # a name another site rebound to here
    answer = link.getresponse()
    assert answer.status == 403 and json.loads(answer.read())["code"] == "bad_host"
    link.close()


def test_an_export_says_the_contract_version_too_before_and_after_its_pieces_are_done(host):
    server, runs = host
    batch = call(server, "POST", "/api/batches", hand(["一份"]))[1]["id"]
    for _ in range(2):  # with nothing done yet, then with the result
        link = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
        link.request("GET", f"/api/batches/{batch}/export",
                     headers={"Host": f"127.0.0.1:{server.port}", "X-Fjotur-Token": BATCHES, "X-Fjotur-Caller": "alice"})
        answer = link.getresponse()
        answer.read()
        link.close()
        assert (answer.status, answer.getheader("X-Fjotur-Batch-API")) == (200, BATCH_API)
        runs.round()


def test_a_finished_piece_done_again_as_it_was_is_refused_with_a_code_the_screen_can_say(host):
    server, runs = host
    batch = call(server, "POST", "/api/batches", hand(["一份"]))[1]["id"]
    runs.round()
    status, said, version = call(server, "POST", f"/api/batches/{batch}/retry", {"pieces": [0]})
    assert (status, said.get("code"), version) == (400, "same_answer", BATCH_API), said
