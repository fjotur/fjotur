"""Handing a batch in as files, and getting its results back."""

import csv
import io
import json

import pytest

from fjotur.batch.desk import Desk, Handed, Refused
from fjotur.batch.ledger import Ledger
from fjotur.batch.schedule import Scheduler, Seats, Sent

FIELDS = {"kind": "fields", "names": ["甲方", "金額"]}


def answered(content):
    return Sent(200, {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]}, ("pc.card",))


def desk(tmp_path, how=lambda body: answered("ok"), context=2000, thinks=None, counts=True):
    book = Ledger(str(tmp_path / "b.db"), lambda: 1000.0)
    sent = []

    def send(body, behind, stopped):
        sent.append(body)
        return how(body)

    runs = Scheduler(book, send, lambda: {"m": Seats(10)}, clock=lambda: 1000.0, start=lambda run: run())

    def count(requests):  # a token a character of the document, as the front would count it
        return [{"prompt_tokens": len(r["messages"][-1]["content"]), "context": context} for r in requests] if counts else None

    return Desk(book, runs, count, lambda model: thinks), runs, sent


FILES = [Handed("a.txt", "合約一".encode()), Handed("list.csv", "甲方,金額\n王,1\n李,2\n".encode()),
         Handed("scan.pdf", b"%PDF"), Handed("long.txt", ("長" * 300).encode())]


def test_files_are_read_into_pieces_and_what_cannot_be_run_is_kept_with_why(tmp_path):
    counter, runs, sent = desk(tmp_path, context=1100)  # room for a short piece and its 1,024 for the answer; not a long one
    progress = counter.hand_in("alex", "m", "summarize", {"kind": "text"}, FILES)
    assert progress["counts"]["total"] == 5 and progress["counts"]["unreadable"] == 1 and progress["counts"]["too_long"] == 1
    results = counter.results("alex", progress["id"])
    assert [(r["place"], r["state"]) for r in results] == [
        ("a.txt", "waiting"), ("list.csv, row 2", "waiting"), ("list.csv, row 3", "waiting"), ("scan.pdf", "unreadable"),
        ("long.txt", "too_long")]
    assert "PDF" in results[3]["reason"] and "1024 for the answer; 1100 fit" in results[4]["reason"]
    assert [r["code"] for r in results] == [None, None, None, "unreadable", "too_long"]
    runs.round()
    assert len(sent) == 3 and counter.progress("alex", progress["id"])["state"] == "done"


def test_a_front_that_cannot_count_now_marks_nothing_too_long(tmp_path):
    counter, _, _ = desk(tmp_path, counts=False)
    assert counter.hand_in("alex", "m", "summarize", {"kind": "text"}, FILES)["counts"]["too_long"] == 0


def test_a_trial_is_three_readable_pieces_and_the_batch_after_it_runs_only_the_others(tmp_path):
    counter, runs, sent = desk(tmp_path, context=10_000)
    files = [Handed(f"d{n}.txt", f"document {n}".encode()) for n in range(7)]
    trial = counter.hand_in("alex", "m", "summarize", {"kind": "text"}, files, trial=True)
    runs.round()
    assert [r["place"] for r in counter.results("alex", trial["id"])] == ["d0.txt", "d3.txt", "d6.txt"]
    assert trial["counts"]["total"] == 3 and trial["trial_of"] == 7  # the button can say how many are left: 7 less 3
    whole = counter.hand_in("alex", "m", "summarize", {"kind": "text"}, files)
    assert whole["counts"]["done"] == 3 and whole["counts"]["waiting"] == 4
    picked = counter.hand_in("alex", "m", "summarize", {"kind": "text"}, files, trial=True, chosen=[1, 2])
    assert picked["counts"]["total"] == 2
    for bad in ([0, 1, 2, 3], [99]):
        with pytest.raises(Refused):
            counter.hand_in("alex", "m", "summarize", {"kind": "text"}, files, trial=True, chosen=bad)


def test_fields_are_exported_as_a_table_and_text_as_lines(tmp_path):
    def how(body):
        doc = body["messages"][-1]["content"]
        return answered(json.dumps({"甲方": "王", "金額": 1}, ensure_ascii=False) if "王" in doc else "不知道")

    counter, runs, sent = desk(tmp_path, how)
    batch = counter.hand_in("alex", "m", "抽出", FIELDS, [Handed("list.csv", "甲方,金額\n王,1\n李,2\n".encode())])["id"]
    runs.round()
    assert "chat_template_kwargs" not in sent[0]  # a model that does not think is not asked about it
    name, kind, data = counter.export("alex", batch)
    rows = [row[:-1] for row in csv.reader(io.StringIO(data.decode("utf-8-sig")))]  # the last column: the plan each came from
    assert name.endswith(".csv") and kind.startswith("text/csv") and rows == [
        ["source", "state", "甲方", "金額", "why"], ["list.csv, row 2", "done", "王", "1", ""],
        ["list.csv, row 3", "failed", "", "", "the answer is not one JSON object"]]
    text = counter.hand_in("alex", "m", "summarize", {"kind": "text"}, [Handed("a.txt", b"x")])["id"]
    runs.round()
    name, kind, data = counter.export("alex", text)
    line = json.loads(data.decode().splitlines()[0])
    assert name.endswith(".jsonl") and line.pop("plan").startswith("plan_")
    assert line == {"source": "a.txt", "state": "done", "text": "不知道", "why": None}


def test_a_model_that_may_skip_its_thinking_is_asked_to_for_fields_and_one_that_cannot_is_given_room(tmp_path):
    counter, runs, sent = desk(tmp_path, thinks="optional", context=10_000)
    counter.hand_in("alex", "m", "抽出", FIELDS, [Handed("a.txt", b"x")])
    runs.round()
    assert sent[-1]["chat_template_kwargs"] == {"enable_thinking": False} and sent[-1]["max_tokens"] == 512
    (tmp_path / "x").mkdir()
    counter, runs, sent = desk(tmp_path / "x", thinks="always", context=10_000)
    counter.hand_in("alex", "m", "抽出", FIELDS, [Handed("a.txt", b"x")])
    runs.round()
    assert "chat_template_kwargs" not in sent[-1] and sent[-1]["max_tokens"] == 4096


def test_what_cannot_be_taken_is_refused_with_why(tmp_path):
    counter, _, _ = desk(tmp_path)
    for args, said in ((("", {"kind": "text"}, FILES), "instruction"), (("x", {"kind": "table"}, FILES), "no shape"),
                       (("x", {"kind": "request"}, FILES), "batch API"), (("x", {"kind": "text"}, []), "one file")):
        with pytest.raises(Refused, match=said):
            counter.hand_in("alex", "m", *args)
    with pytest.raises(Refused, match="settings"):
        counter.hand_in("alex", "m", "x", {"kind": "text"}, FILES, settings={"top_p": 0.5})


def test_failed_pieces_are_retried_as_they_were_and_another_instruction_must_be_a_plan_of_its_own(tmp_path):
    tries = []

    def how(body):
        tries.append(body["messages"][0]["content"])
        return answered("not json")

    counter, runs, _ = desk(tmp_path, how)
    batch = counter.hand_in("alex", "m", "抽出", FIELDS, [Handed("a.txt", b"x")])["id"]
    runs.round()
    assert counter.progress("alex", batch)["counts"]["failed"] == 1
    with pytest.raises(Refused, match="another plan"):
        counter.retry("alex", batch, instruction="抽出, JSON only")
    assert counter.retry("alex", batch)["counts"]["waiting"] == 1  # as it was: a new attempt, in this batch
    runs.round()
    assert len(tries) == 2 and tries[-1].startswith("抽出\n")
    counter.cancel("alex", batch)
    with pytest.raises(Refused):
        counter.retry("alex", batch)


def test_a_page_that_sends_the_same_intent_twice_gets_one_batch(tmp_path):
    counter, _, _ = desk(tmp_path)
    first = counter.hand_in("alex", "m", "summarize", {"kind": "text"}, [Handed("a.txt", b"x")], intent="card-1")
    again = counter.hand_in("alex", "m", "summarize", {"kind": "text"}, [Handed("a.txt", b"x")], intent="card-1")
    assert first["id"] == again["id"] and first["plan"].startswith("plan_")
    with pytest.raises(Refused, match="intent"):
        counter.hand_in("alex", "m", "summarize", {"kind": "text"}, [Handed("a.txt", b"x")], intent="x" * 129)


def test_where_a_batch_may_go_is_fixed_when_it_is_handed_in_and_sent_with_every_piece(tmp_path):
    book = Ledger(str(tmp_path / "b.db"), lambda: 1000.0)
    sent, pool = [], {"machines": ["mini", "pc"]}

    def send(body, behind, stopped):
        sent.append(body.get("machines"))
        return answered("ok")

    runs = Scheduler(book, send, lambda: {"m": Seats(10)}, clock=lambda: 1000.0, start=lambda run: run())
    counter = Desk(book, runs, lambda requests: None, lambda m: None, lambda: pool["machines"])
    counter.hand_in("alex", "m", "x", {"kind": "text"}, [Handed("a.txt", b"x")])  # own: the pool's machines now
    pool["machines"] = ["mini", "pc", "mbp"]  # a machine that joins later is not among them
    runs.round()
    counter.hand_in("alex", "m", "x", {"kind": "text"}, [Handed("b.txt", b"y")], destination={"scope": "named", "machines": ["pc"]})
    runs.round()
    assert sent == [["mini", "pc"], ["pc"]]
    for bad, said in (({"scope": "strangers"}, "no other is open"), ({"scope": "named", "machines": []}, "list"),
                      ({"scope": "named", "machines": ["laptop-of-a-friend"]}, "not machines of this pool")):
        with pytest.raises(Refused, match=said):
            counter.hand_in("alex", "m", "x", {"kind": "text"}, [Handed("c.txt", b"z")], destination=bad)


def test_failed_pieces_done_again_with_a_new_instruction_come_back_into_the_first_batchs_results_and_export(tmp_path):
    def how(body):
        system = body["messages"][0]["content"]
        return answered(json.dumps({"甲方": "王", "金額": 1}, ensure_ascii=False) if "JSON only" in system else "not json")

    counter, runs, _ = desk(tmp_path, how)
    batch = counter.hand_in("alex", "m", "抽出", FIELDS, [Handed("a.txt", b"x"), Handed("b.txt", b"y")])["id"]
    runs.round()
    with pytest.raises(Refused, match="instruction"):
        counter.retry("alex", batch, draft=True)
    draft = counter.retry("alex", batch, instruction="抽出, JSON only", draft=True)
    assert [i["n"] for i in draft["items"]] == [0, 1] and counter.progress("alex", batch)["counts"]["failed"] == 2
    again = counter.start_plan("alex", draft["plan"], intent="redo-1")
    runs.round()
    first = counter.progress("alex", batch)
    assert first["counts"]["done"] == 2 and first["continued_by"] == [again["id"]]
    assert {p["plan"] for p in counter.results("alex", batch)} == {draft["plan"]}
    _, _, data = counter.export("alex", batch)
    rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
    assert rows[1][:4] == ["a.txt", "done", "王", "1"] and rows[1][-1] == draft["plan"]
