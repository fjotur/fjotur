"""The batches' ledger: nothing handed in is dropped, and each revision of a piece has at most one result."""

import threading

import pytest

from fjotur.batch.ledger import (CANCELLED, DONE, EXPIRED, FAILED, KEEP_S, MOST_STRIKES, TOO_LONG, UNREADABLE, WAITING,
                                 Ledger, NotFound, open_in)

TEXT = {"kind": "text"}
SETTINGS = {"max_tokens": 256, "temperature": 0}


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def ledger(tmp_path, clock=None):
    ids = iter(f"batch_{n}" for n in range(100))
    return Ledger(str(tmp_path / "batches.db"), clock or Clock(), lambda: next(ids))


def pieces(k):
    return [(f"a{n}.txt", f"document {n}") for n in range(k)]


def test_a_batch_is_handed_in_whole_and_its_pieces_come_out_in_order_with_how_many_are_left(tmp_path):
    book = ledger(tmp_path)
    batch = book.create("alex", "m", "summarize", TEXT, SETTINGS, pieces(4))
    work = book.to_do(10)
    assert [(w.batch, w.n, w.revision, w.content, w.left) for w in work] == [(batch, n, 1, f"document {n}", 4) for n in range(4)]
    assert book.to_do(10, leaving={(batch, 0), (batch, 1), (batch, 2)})[0].n == 3  # those already being computed are left out
    about = book.about("alex", batch)
    assert about["counts"] == {"waiting": 4, "done": 0, "failed": 0, "unreadable": 0, "too_long": 0, "total": 4}
    with pytest.raises(ValueError):
        book.create("alex", "m", "summarize", TEXT, SETTINGS, [])


def test_the_first_result_is_kept_and_a_second_computing_of_the_same_piece_is_dropped(tmp_path):
    book = ledger(tmp_path)
    batch = book.create("alex", "m", "summarize", TEXT, SETTINGS, pieces(1))
    work = book.to_do(1)[0]
    assert book.commit(work, DONE, "first", machines=["pc.card"])
    assert not book.commit(work, DONE, "second")
    assert book.results("alex", batch)[0]["value"] == "first" and book.about("alex", batch)["ended_at"] == 1000.0


def test_many_computings_of_one_piece_finishing_at_once_keep_exactly_one_result(tmp_path):
    book = ledger(tmp_path)
    book.create("alex", "m", "summarize", TEXT, SETTINGS, pieces(1))
    work, kept = book.to_do(1)[0], []
    threads = [threading.Thread(target=lambda k=k: kept.append(book.commit(work, DONE, f"answer {k}"))) for k in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert kept.count(True) == 1


def test_what_was_not_finished_is_still_to_do_after_a_restart_and_what_was_is_not_done_again(tmp_path):
    clock = Clock()
    book = ledger(tmp_path, clock)
    batch = book.create("alex", "m", "summarize", TEXT, SETTINGS, pieces(3))
    first, second, _ = book.to_do(3)
    book.commit(first, DONE, "kept")
    book.close()  # the host stops while the other two are being computed
    again = Ledger(str(tmp_path / "batches.db"), clock)
    assert [w.n for w in again.to_do(10)] == [1, 2]
    assert again.commit(second, DONE, "after the restart") and again.results("alex", batch)[0]["value"] == "kept"


def test_a_retry_is_a_new_revision_and_a_result_for_the_old_one_arriving_late_is_not_kept(tmp_path):
    book = ledger(tmp_path)
    batch = book.create("alex", "m", "extract", TEXT, SETTINGS, pieces(2))
    old, other = book.to_do(2)
    book.commit(old, FAILED, reason="the answer is not one JSON object")
    assert book.retry("alex", batch, instruction="extract, as JSON only") == 1
    again = book.to_do(10)
    assert [(w.n, w.revision, w.instruction) for w in again] == [(0, 2, "extract, as JSON only"), (1, 1, "extract")]
    assert not book.commit(old, DONE, "late, for the old instruction")
    assert book.commit(again[0], DONE, "for the new one")
    assert [r["value"] for r in book.results("alex", batch)][:1] == ["for the new one"]


def test_failures_of_the_pool_itself_are_given_up_on_only_at_the_third(tmp_path):
    book = ledger(tmp_path)
    batch = book.create("alex", "m", "summarize", TEXT, SETTINGS, pieces(1))
    work = book.to_do(1)[0]
    assert [book.strike(work, "the front answered 500") for _ in range(MOST_STRIKES)] == [False] * (MOST_STRIKES - 1) + [True]
    assert book.results("alex", batch)[0]["reason"] == "the front answered 500" and book.to_do(1) == []


def test_a_cancelled_batch_takes_no_more_results_and_keeps_those_it_had(tmp_path):
    book = ledger(tmp_path)
    batch = book.create("alex", "m", "summarize", TEXT, SETTINGS, pieces(2))
    done, late = book.to_do(2)
    book.commit(done, DONE, "before")
    book.end("alex", batch, CANCELLED)
    assert not book.commit(late, DONE, "after") and book.to_do(10) == []
    about = book.about("alex", batch)
    assert about["state"] == CANCELLED and about["counts"]["done"] == 1 and about["counts"]["waiting"] == 1


def test_pieces_that_cannot_be_computed_are_kept_as_such_with_why(tmp_path):
    book = ledger(tmp_path)
    batch = book.create("alex", "m", "summarize", TEXT, SETTINGS, pieces(3),
                        marked={0: (UNREADABLE, "no text: it may be scanned"), 2: (TOO_LONG, "9,000 tokens; 8,192 fit")})
    assert [w.n for w in book.to_do(10)] == [1]
    assert [(r["state"], r["reason"]) for r in book.results("alex", batch)] == [
        (UNREADABLE, "no text: it may be scanned"), (WAITING, None), (TOO_LONG, "9,000 tokens; 8,192 fit")]


def test_a_trials_results_stand_in_the_batch_it_tried_only_where_the_work_is_the_same(tmp_path):
    book = ledger(tmp_path)
    trial = book.create("alex", "m", "summarize", TEXT, SETTINGS, [pieces(5)[0], pieces(5)[4]], trial=True)
    for work in book.to_do(10):
        book.commit(work, DONE, f"tried {work.n}")
    assert book.to_do(10) == []
    whole = book.create("alex", "m", "summarize", TEXT, SETTINGS, pieces(5))
    assert [w.n for w in book.to_do(10)] == [1, 2, 3]  # the first and the last were tried, whatever their place there
    assert [r["value"] for r in book.results("alex", whole)][::4] == ["tried 0", "tried 1"]
    changed = book.create("alex", "m", "summarize in English", TEXT, SETTINGS, pieces(5))
    assert len([w for w in book.to_do(20) if w.batch == changed]) == 5  # another instruction: nothing stands
    other = book.create("someone", "m", "summarize", TEXT, SETTINGS, pieces(5))
    assert len([w for w in book.to_do(20) if w.batch == other]) == 5  # another caller's trial is not theirs


def test_trials_go_first_and_a_batch_waits_for_its_start(tmp_path):
    clock = Clock()
    book = ledger(tmp_path, clock)
    tonight = book.create("alex", "m", "summarize", TEXT, SETTINGS, pieces(2), start_at=5000.0)
    now = book.create("alex", "m", "summarize", TEXT, SETTINGS, pieces(1))
    trial = book.create("alex", "m", "translate", TEXT, SETTINGS, pieces(1), trial=True)
    assert [w.batch for w in book.to_do(10)] == [trial, now] and book.next_start() == 5000.0
    clock.now = 5000.0
    assert tonight in {w.batch for w in book.to_do(10)} and book.next_start() is None


def test_a_model_is_needed_by_the_batches_that_still_have_work_and_by_no_other(tmp_path):
    """What is asked before another model is served, by the page and by the command: a finished batch counted, no pool that
    ever ran one could change its model."""
    clock = Clock()
    book = ledger(tmp_path, clock)

    def needed(*batches):
        return book.open_batches() == list(batches) and open_in(tmp_path / "batches.db") == len(batches)

    def hand_in(**how):
        return book.create("alex", "m", "summarize", TEXT, SETTINGS, pieces(2), **how)

    assert needed()
    done = hand_in()
    first, second = book.to_do(2)
    book.commit(first, DONE, "a")
    assert needed(done)  # one of two is out
    book.commit(second, FAILED, None, code="error", reason="no")
    assert needed()  # finished, though a piece of it failed
    book.retry("alex", done, pieces=[1])
    assert needed(done)  # it has work again
    book.commit(book.to_do(1)[0], DONE, "b")
    assert needed()

    cancelled = hand_in()
    book.end("alex", cancelled, CANCELLED)
    assert needed()

    expired = hand_in(expires_at=clock.now + 10)
    assert needed(expired)
    clock.now += 11
    assert book.expire_due() == [expired]
    assert needed()

    later = hand_in(start_at=clock.now + 1000)
    assert needed(later)  # waiting for its start: the model has to be there then


def test_a_batch_past_its_time_expires_and_old_ones_are_forgotten(tmp_path):
    clock = Clock()
    book = ledger(tmp_path, clock)
    due = book.create("alex", "m", "summarize", TEXT, SETTINGS, pieces(2), source="openai", expires_at=2000.0)
    book.commit(book.to_do(1)[0], DONE, "in time")
    clock.now = 2000.0
    assert book.expire_due() == [due] and book.about("alex", due)["state"] == EXPIRED and book.to_do(10) == []
    clock.now = 2000.0 + KEEP_S - 1
    assert book.forget_old() == 0
    clock.now = 2000.0 + KEEP_S + 1
    assert book.forget_old() == 1
    with pytest.raises(NotFound):
        book.about("alex", due)


def test_a_caller_sees_and_changes_only_its_own_batches(tmp_path):
    book = ledger(tmp_path)
    batch = book.create("alex", "m", "summarize", TEXT, SETTINGS, pieces(1))
    for act in (lambda: book.about("other", batch), lambda: book.results("other", batch), lambda: book.retry("other", batch),
                lambda: book.end("other", batch, CANCELLED), lambda: book.delete("other", batch),
                lambda: book.content("other", batch, 0)):
        with pytest.raises(NotFound):
            act()
    assert book.batches("other") == [] and book.batches("alex") == [batch]


def test_pieces_are_chosen_for_one_model_at_a_time_and_say_how_many_of_their_batch_are_left(tmp_path):
    book = ledger(tmp_path)
    big = book.create("alex", "big", "summarize", TEXT, SETTINGS, pieces(5))
    small = book.create("alex", "small", "summarize", TEXT, SETTINGS, pieces(3))
    assert [(w.batch, w.n, w.left) for w in book.to_do(2, model="small")] == [(small, 0, 3), (small, 1, 3)]
    assert [w.n for w in book.to_do(10, leaving={(big, 0)}, model="big")] == [1, 2, 3, 4]
    assert book.to_do(0, model="big") == [] and book.to_do(5, model="none") == []


def test_handing_the_same_intent_in_again_gets_the_batch_it_made_and_a_new_intent_runs_again(tmp_path):
    book = ledger(tmp_path)
    first = book.create("alex", "m", "summarize", TEXT, SETTINGS, pieces(2), intent="card-7f3a")
    assert book.create("alex", "m", "summarize", TEXT, SETTINGS, pieces(2), intent="card-7f3a") == first  # a second click
    assert book.batches("alex") == [first]
    again = book.create("alex", "m", "summarize", TEXT, SETTINGS, pieces(2), intent="card-9c41")  # run it again, meant
    other = book.create("someone", "m", "summarize", TEXT, SETTINGS, pieces(2), intent="card-7f3a")  # another's intent
    assert len({first, again, other}) == 3


def test_a_batch_carries_its_plan_and_approval_and_the_same_work_has_the_same_spec_hash(tmp_path):
    book = ledger(tmp_path)
    one = book.about("alex", book.create("alex", "m", "summarize", TEXT, SETTINGS, pieces(2)))
    two = book.about("alex", book.create("alex", "m", "summarize", TEXT, SETTINGS, [("other name.txt", "document 0"),
                                                                                    ("b.txt", "document 1")]))
    plan_one, plan_two = book.plan("alex", one["plan"]), book.plan("alex", two["plan"])
    assert plan_one["id"] != plan_two["id"] and plan_one["spec_hash"] == plan_two["spec_hash"]  # labels are not the work
    assert plan_one["labels"] == {"0": "a0.txt", "1": "a1.txt"} and len(plan_one["spec_hash"]) == 64
    changed = book.about("alex", book.create("alex", "m", "summarize in English", TEXT, SETTINGS, pieces(2),
                                             replaces=one["plan"]))
    assert book.plan("alex", changed["plan"])["spec_hash"] != plan_one["spec_hash"]
    assert book.plan("alex", changed["plan"])["replaces"] == one["plan"] and book.plan("alex", one["plan"])["state"] == "superseded"
    with pytest.raises(NotFound):
        book.plan("someone", one["plan"])


def test_a_ledger_made_before_plans_is_opened_and_given_them(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript("CREATE TABLE batches (id TEXT PRIMARY KEY, caller TEXT NOT NULL, model TEXT NOT NULL, instruction TEXT NOT NULL,"
                      " shape TEXT NOT NULL, settings TEXT NOT NULL, source TEXT NOT NULL, trial INTEGER NOT NULL, metadata TEXT,"
                      " start_at REAL NOT NULL, created_at REAL NOT NULL, expires_at REAL, state TEXT NOT NULL, ended_at REAL,"
                      " yielded INTEGER NOT NULL DEFAULT 0);"
                      "INSERT INTO batches VALUES ('batch_old', 'alex', 'm', 'x', '{\"kind\": \"text\"}', '{}', 'web', 0, NULL,"
                      " 1.0, 1.0, NULL, 'open', 2.0, 0);")
    old.commit()
    old.close()
    book = Ledger(str(path), Clock())
    assert book.about("alex", "batch_old")["plan"] is None  # what was there stays, with no plan said
    assert book.about("alex", book.create("alex", "m", "x", TEXT, SETTINGS, pieces(1)))["plan"].startswith("plan_")


def test_failed_pieces_done_again_another_way_are_a_new_batch_and_the_first_batch_follows_them(tmp_path):
    book = ledger(tmp_path)
    first = book.create("alex", "m", "extract", TEXT, SETTINGS, pieces(3), intent="i-1")
    work = book.to_do(3)
    book.commit(work[0], DONE, "kept")
    book.commit(work[1], FAILED, reason="the answer is not one JSON object", code="not_json")
    book.commit(work[2], FAILED, reason="the answer is not one JSON object", code="not_json")
    draft = book.draft_retry("alex", first, "extract, as JSON only")
    assert draft["replaces"] == book.about("alex", first)["plan"] and [i["n"] for i in draft["items"]] == [1, 2]
    assert draft["diff"] == {"instruction": ["extract", "extract, as JSON only"]} and book.to_do(10) == []  # nothing runs yet
    again = book.start_plan("alex", draft["plan"], intent="i-2")
    assert book.start_plan("alex", draft["plan"], intent="i-2") == again  # a second click
    with pytest.raises(ValueError, match="approved"):
        book.start_plan("alex", draft["plan"], intent="i-3")  # started already
    redo = book.to_do(10)
    assert [(w.batch, w.instruction, w.content) for w in redo] == [(again, "extract, as JSON only", "document 1"),
                                                                  (again, "extract, as JSON only", "document 2")]
    book.commit(redo[0], DONE, "right this time")
    merged = book.results("alex", first)
    assert [(p["n"], p["state"], p["value"], p["plan"] == draft["plan"]) for p in merged] == [
        (0, "done", "kept", False), (1, "done", "right this time", True), (2, "waiting", None, True)]
    about = book.about("alex", first)
    assert about["counts"]["done"] == 2 and about["counts"]["waiting"] == 1 and about["continued_by"] == [again]
    book.commit(redo[1], FAILED, reason="still not", code="not_json")  # and once more, a third way
    third = book.start_plan("alex", book.draft_retry("alex", first, "extract; one JSON object only")["plan"])
    book.commit(book.to_do(1)[0], DONE, "third time")
    assert [p["value"] for p in book.results("alex", first)] == ["kept", "right this time", "third time"]
    assert book.about("alex", first)["continued_by"] == [again] and book.about("alex", again)["continued_by"] == [third]
    with pytest.raises(ValueError, match="no failed"):
        book.draft_retry("alex", first, "anything")


def test_a_plan_names_the_weights_it_runs_and_a_trial_of_other_weights_under_the_same_name_is_not_taken_over(tmp_path):
    weights = {"m": "a" * 64}
    book = Ledger(str(tmp_path / "w.db"), lambda: 1000.0, weights_of=lambda model: weights.get(model))
    trial = book.create("alex", "m", "summarize", {"kind": "text"}, {}, [("d.txt", "doc")], trial=True)
    assert book.about("alex", trial)["weights"] == "a" * 64
    plan = book.plan("alex", book.about("alex", trial)["plan"])
    assert plan["spec"]["method"]["weights"] == "a" * 64
    work = book.to_do(10)[0]
    assert book.commit(work, "done", "ok")
    weights["m"] = "b" * 64  # the model's files changed under the same name: the trial's answer is not this work's
    batch = book.create("alex", "m", "summarize", {"kind": "text"}, {}, [("d.txt", "doc")])
    assert book.results("alex", batch)[0]["state"] == "waiting"
    assert book.plan("alex", book.about("alex", batch)["plan"])["spec_hash"] != plan["spec_hash"]


def test_where_the_weights_are_not_known_a_plan_is_what_it_was_before_they_were_named(tmp_path):
    from fjotur.batch.ledger import digest

    book = Ledger(str(tmp_path / "n.db"), lambda: 1000.0)
    batch = book.create("alex", "m", "summarize", {"kind": "text"}, {}, [("d.txt", "doc")])
    spec = book.plan("alex", book.about("alex", batch)["plan"])["spec"]
    assert "weights" not in spec["method"] and book.about("alex", batch)["weights"] is None
    assert spec["items"][0]["inputs"][0]["sha256"] == digest("doc", "summarize", {"kind": "text"}, "m", {})


FIELDS = {"kind": "fields", "names": ["party", "amount", "due"]}


def _redo(book, batch, n, instruction, value, state=DONE):
    plan = book.draft_retry("alex", batch, instruction, [n])["plan"]
    again = book.start_plan("alex", plan)
    work = [w for w in book.to_do(10) if w.batch == again]
    if value is not None or state != DONE:
        book.commit(work[0], state, value, reason=None if state == DONE else "none of the fields was found")
    return again


def test_a_finished_piece_with_a_field_not_found_is_done_again_only_another_way_and_never_loses_what_it_found(tmp_path):
    from fjotur.batch.ledger import SameAnswer

    book = ledger(tmp_path)
    batch = book.create("alex", "m", "extract", FIELDS, SETTINGS, pieces(2))
    first, second = book.to_do(10)
    book.commit(first, DONE, {"party": "A", "amount": "3", "due": None})
    book.commit(second, DONE, {"party": "B", "amount": "4", "due": "May"})
    with pytest.raises(SameAnswer):  # as it was: the same instruction gives the same answer
        book.retry("alex", batch, None, [0])
    with pytest.raises(ValueError):  # nothing to look for again in one that found every field
        book.draft_retry("alex", batch, "look harder", [1])
    with pytest.raises(ValueError):  # not named, and nothing failed: a finished one is done again only when named
        book.draft_retry("alex", batch, "look harder")

    _redo(book, batch, 0, "look harder", None)  # not back yet: the finished answer stands
    piece = book.results("alex", batch)[0]
    assert (piece["value"]["party"], piece["tries"], piece["used"]) == ("A", 2, 1)
    book.commit([w for w in book.to_do(10)][0], DONE, {"party": "A", "amount": None, "due": None})  # found less
    piece = book.results("alex", batch)[0]
    assert (piece["value"], piece["tries"], piece["used"], piece["batch"]) == ({"party": "A", "amount": "3", "due": None}, 2, 1, batch)

    third = _redo(book, batch, 0, "the due date is near the end", {"party": "A", "amount": "3", "due": "June"})  # found more
    piece = book.results("alex", batch)[0]
    assert (piece["value"]["due"], piece["tries"], piece["used"], piece["batch"]) == ("June", 3, 3, third)
    assert book.about("alex", batch)["counts"]["done"] == 2


def test_doing_a_piece_again_another_way_takes_the_new_answer_when_it_finds_as_much_and_a_failure_never_hides_a_finding(tmp_path):
    book = ledger(tmp_path)
    batch = book.create("alex", "m", "extract", FIELDS, SETTINGS, pieces(1))
    book.commit(book.to_do(1)[0], FAILED, reason="the answer is not one JSON object")
    _redo(book, batch, 0, "answer in JSON", {"party": "A", "amount": None, "due": None})
    _redo(book, batch, 0, "answer in JSON, all three", None, state=FAILED)  # worse than what was found: it stays
    piece = book.results("alex", batch)[0]
    assert (piece["state"], piece["value"]["party"], piece["tries"], piece["used"]) == (DONE, "A", 3, 2)
    _redo(book, batch, 0, "answer in JSON, the party first", {"party": "B", "amount": None, "due": None})  # as much: the new one
    piece = book.results("alex", batch)[0]
    assert (piece["value"]["party"], piece["tries"], piece["used"]) == ("B", 4, 4)


def test_a_batchs_usage_is_what_it_computed_whichever_answer_stands_for_a_piece(tmp_path):
    book = ledger(tmp_path)
    batch = book.create("alex", "m", "extract", FIELDS, SETTINGS, pieces(1))
    book.commit(book.to_do(1)[0], DONE, {"party": "A", "amount": "3", "due": None},
                usage={"prompt_tokens": 10, "completion_tokens": 5, "seconds": 1.0})
    again = _redo(book, batch, 0, "look harder", None)
    book.commit(book.to_do(1)[0], DONE, {"party": None, "amount": None, "due": None},
                usage={"prompt_tokens": 12, "completion_tokens": 2, "seconds": 0.5})  # found less: the first answer stands
    assert book.results("alex", batch)[0]["used"] == 1
    assert book.about("alex", batch)["usage"] == {"prompt_tokens": 10, "completion_tokens": 5, "seconds": 1.0, "pieces": 1}
    assert book.about("alex", again)["usage"] == {"prompt_tokens": 12, "completion_tokens": 2, "seconds": 0.5, "pieces": 1}


def test_a_finished_piece_is_done_again_as_it_was_only_when_its_settings_would_give_another_answer(tmp_path):
    from fjotur.batch.ledger import SameAnswer

    book = ledger(tmp_path)
    sampled = book.create("alex", "m", "extract", FIELDS, {"max_tokens": 256, "temperature": 0.7}, pieces(1))
    seeded = book.create("alex", "m", "extract", FIELDS, {"max_tokens": 256, "temperature": 0.7, "seed": 4}, pieces(1))
    for work in book.to_do(10):
        book.commit(work, DONE, {"party": "A", "amount": None, "due": None})
    assert book.retry("alex", sampled, None, [0]) == 1  # drawn again: it may find what it did not
    with pytest.raises(SameAnswer):  # drawn from the same seed: the same answer
        book.retry("alex", seeded, None, [0])


def test_two_plans_drafted_from_the_same_answers_cannot_both_be_started(tmp_path):
    book = ledger(tmp_path)
    batch = book.create("alex", "m", "extract", FIELDS, SETTINGS, pieces(1))
    book.commit(book.to_do(1)[0], FAILED, reason="the answer is not one JSON object")
    one = book.draft_retry("alex", batch, "answer in JSON")["plan"]
    two = book.draft_retry("alex", batch, "answer in JSON, all three")["plan"]
    book.start_plan("alex", one)
    with pytest.raises(ValueError, match="draft it again"):  # it would branch off the answer the first one follows
        book.start_plan("alex", two)
    book.commit(book.to_do(1)[0], FAILED, reason="the answer is not one JSON object")
    three = book.draft_retry("alex", batch, "answer in JSON, all three")["plan"]  # drafted from what stands now: it follows on
    book.start_plan("alex", three)
    assert book.results("alex", batch)[0]["tries"] == 3
