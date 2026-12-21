"""Running the batches against an entry that needs no model."""

import json

import pytest

from fjotur.batch.ledger import Ledger
from fjotur.batch.schedule import Broken, Scheduler, Seats, Sent, Unreached, Yielded

TEXT = {"kind": "text"}
FIELDS = {"kind": "fields", "names": ["甲方", "金額"]}


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def answer(text, finish="stop", machines=("pc.card",)):
    return Sent(200, {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": finish}]}, machines)


class Entry:
    """Answers each piece with ``how(body)``, and keeps what it was sent."""

    def __init__(self, how=lambda body: answer("ok")):
        self.how, self.sent = how, []

    def __call__(self, body, behind, stopped):
        self.sent.append((body["messages"][-1]["content"].split("\n")[1], behind))
        return self.how(body)


def setup(tmp_path, entry, seats=4, clock=None):
    clock = clock or Clock()
    book = Ledger(str(tmp_path / "b.db"), clock)
    pool = {"m": Seats(seats)}
    runs = Scheduler(book, entry, lambda: pool, clock=clock, timer=clock, start=lambda run: run(), jitter=lambda: 0.5)
    return book, runs, pool, clock


def docs(k):
    return [(f"d{n}.txt", f"doc {n}") for n in range(k)]


def test_every_piece_is_sent_as_batch_work_with_how_much_of_its_batch_is_still_behind_it(tmp_path):
    entry = Entry()
    book, runs, _, _ = setup(tmp_path, entry, seats=4)  # two kept for people chatting: two at the front at once
    batch = book.create("alex", "m", "summarize", TEXT, {}, docs(5))
    for _ in range(3):
        runs.round()
    assert [doc for doc, _ in entry.sent] == [f"doc {n}" for n in range(5)]
    assert [behind for _, behind in entry.sent] == [4, 3, 2, 1, 0]
    assert runs.progress("alex", batch)["state"] == "done" and book.about("alex", batch)["counts"]["done"] == 5


def test_the_models_paused_are_walked_over_only_with_the_schedulers_lock_held(tmp_path):
    """Each piece is sent on a thread of its own, which pauses its model when the pool cannot take work and takes
    the pause away when a piece went through, with the scheduler's lock held. A round, looking for the pause that
    ends soonest, walks over them all: with the lock held too, or one put in meanwhile fails the round."""
    book, runs, _, _ = setup(tmp_path, Entry())
    loose = []

    class Watched(dict):
        def values(self):
            if not runs._lock.locked():
                loose.append("walked over without the lock")
            return super().values()

    runs._paused = Watched()
    book.create("alex", "m", "summarize", TEXT, {}, docs(2))
    runs.round()
    assert loose == []


def test_no_more_are_at_the_front_than_the_pool_has_seats_for_less_those_kept_for_chatting(tmp_path):
    held = []
    book, runs, _, _ = setup(tmp_path, None, seats=5)
    runs._start = held.append  # nothing finishes: every piece started stays at the front
    runs._send = Entry()
    book.create("alex", "m", "summarize", TEXT, {}, docs(10))
    runs.round()
    runs.round()
    assert len(held) == 3


def test_a_machine_taken_back_puts_the_piece_back_says_what_it_waits_for_and_the_batch_goes_on_when_it_can(tmp_path):
    taken = {"on": True}

    def how(body):
        if taken["on"]:
            raise Yielded("pc was taken back", {"pc": "its owner is using it"})
        return answer("ok", machines=("mini.cpu",))

    entry = Entry(how)
    book, runs, _, clock = setup(tmp_path, entry, seats=3)
    batch = book.create("alex", "m", "summarize", TEXT, {}, docs(2))
    runs.round()
    progress = runs.progress("alex", batch)
    assert progress["state"] == "waiting_for" and progress["waiting_for"] == {"pc": "its owner is using it"}
    assert "eta_s" not in progress and progress["counts"]["waiting"] == 2 and progress["yielded"] == 1
    runs.round()
    assert len(entry.sent) == 1  # not asked again before its pause is over
    taken["on"] = False
    clock.now += 61
    runs.round()
    runs.round()
    progress = runs.progress("alex", batch)
    assert progress["state"] == "done" and progress["counts"]["failed"] == 0 and progress["machines"] == ["mini.cpu"]


def test_a_front_that_went_away_is_not_a_failure_and_one_that_breaks_is_given_up_on_at_the_third_time(tmp_path):
    times = {"n": 0}

    def how(body):
        times["n"] += 1
        raise Unreached("connection reset") if times["n"] <= 5 else Broken("the front answered 500")

    book, runs, _, clock = setup(tmp_path, Entry(how), seats=3)
    batch = book.create("alex", "m", "summarize", TEXT, {}, docs(1))
    for _ in range(5):
        runs.round()
        clock.now += 61
    assert book.about("alex", batch)["counts"]["waiting"] == 1 and book.about("alex", batch)["yielded"] == 5
    for _ in range(3):
        runs.round()
    result = book.results("alex", batch)[0]
    assert (result["state"], result["reason"]) == ("failed", "the front answered 500")


def test_a_refusal_and_an_answer_without_the_fields_fail_with_why_and_a_good_one_is_kept(tmp_path):
    def how(body):
        doc = body["messages"][-1]["content"]
        if "doc 0" in doc:
            return Sent(400, {"error": {"message": "the prompt is 9000 tokens; 8192 fit"}})
        if "doc 1" in doc:
            return answer("甲方是王小明")
        return answer(json.dumps({"甲方": "王小明", "金額": None}, ensure_ascii=False))

    book, runs, _, _ = setup(tmp_path, Entry(how), seats=10)
    batch = book.create("alex", "m", "extract", FIELDS, {}, docs(3))
    runs.round()
    assert [(r["state"], r["value"], r["reason"]) for r in book.results("alex", batch)] == [
        ("failed", None, "the prompt is 9000 tokens; 8192 fit"), ("failed", None, "the answer is not one JSON object"),
        ("done", {"甲方": "王小明", "金額": None}, None)]


def test_a_cancelled_batch_stops_what_is_at_the_front_and_keeps_none_of_it(tmp_path):
    asked = []

    def send(body, behind, stopped):
        asked.append(stopped)
        return answer("ok")

    held = []
    book, runs, _, _ = setup(tmp_path, send, seats=10)
    runs._start = held.append
    batch = book.create("alex", "m", "summarize", TEXT, {}, docs(2))
    runs.round()
    runs.cancel("alex", batch)
    for run in held:
        run()
    assert all(stopped() for stopped in asked)  # the front is told to stop (the connection is closed)
    assert book.about("alex", batch)["counts"]["done"] == 0 and runs.progress("alex", batch)["state"] == "cancelled"


def test_a_trial_goes_before_a_batch_handed_in_earlier(tmp_path):
    entry = Entry()
    book, runs, _, _ = setup(tmp_path, entry, seats=3)
    book.create("alex", "m", "summarize", TEXT, {}, docs(3))
    book.create("alex", "m", "translate", TEXT, {}, [("t.txt", "trial doc")], trial=True)
    runs.round()
    assert entry.sent[0][0] == "trial doc"


def test_the_time_left_is_said_only_once_enough_has_come_out_under_the_same_machines(tmp_path):
    clock = Clock()
    book = Ledger(str(tmp_path / "b.db"), clock)
    held = []
    runs = Scheduler(book, Entry(), lambda: {"m": Seats(3)}, clock=clock, start=held.append)
    batch = book.create("alex", "m", "summarize", TEXT, {}, docs(30))
    for n in range(8):
        runs.round()
        clock.now += 10
        while held:
            held.pop(0)()
        progress = runs.progress("alex", batch)
        if n < 4:
            assert "eta_s" not in progress
    assert progress["rate_per_minute"] > 0 and progress["eta_s"] == round(progress["counts"]["waiting"] / (progress["rate_per_minute"] / 60))


def test_a_model_the_pool_cannot_lay_out_now_waits_for_what_is_held_and_starts_when_it_can(tmp_path):
    entry = Entry(lambda body: answer("ok", machines=("pc.card",)))
    book, runs, pool, _ = setup(tmp_path, entry, seats=4)
    pool["m"] = Seats(0, {"pc": "taken back by its owner"}, "no device can hold it")
    batch = book.create("alex", "m", "summarize", TEXT, {}, docs(2))
    runs.round()
    progress = runs.progress("alex", batch)
    assert entry.sent == [] and progress["state"] == "waiting_for" and progress["waiting_for"] == {"pc": "taken back by its owner"}
    pool["m"] = Seats(4)
    runs.round()
    runs.round()
    assert runs.progress("alex", batch)["state"] == "done"


def test_the_pools_file_says_each_models_seats_with_its_helpers_and_the_machines_taken_back():
    from fjotur.batch.front import machines_of, seats_from

    said = {"models": {"m": {"layers": [{"device": "pc.card", "first": 1, "last": 28}], "seats": 64,
                             "helper_seats": {"pc.cpu": 2, "mbp.cpu": 1}},
                       "big": {"layers": [], "seats": 0, "why_not": "no device can hold it"}},
            "machines": {"pc": {"paused": False}, "mbp": {"paused": True}}}
    seats = seats_from(lambda: said)()
    assert seats["m"] == Seats(67, {"mbp": "taken back by its owner"})
    assert seats["big"] == Seats(0, {"mbp": "taken back by its owner"}, "no device can hold it")
    assert seats_from(lambda: None)() == {}
    short = {"models": {"big": {"layers": [], "why_not": "no device can hold it",
                                "missing": {"lend_more": {"pc.card": 3 << 30, "x": True, "y": -1}, "another_machine": None,
                                            "devices": ["pc.card"], "why": "no room"}},
                        "huge": {"layers": [], "missing": {"lend_more": {}, "another_machine": None}}}}
    found = seats_from(lambda: short)()
    assert found["big"].missing == {"lend_more": {"pc.card": 3 << 30}, "units": {"pc.card": {"machine": "pc", "display_name": None, "kind": None}},
                                    "another_machine": None}  # its two things and the units' names, nothing else
    assert found["huge"].missing is None  # said nothing that would make it fit
    assert machines_of({"layers": [{"device": "mini.cpu"}, {"device": "pc.card"}], "by_helper": False}) == ("mini.cpu", "pc.card")
    assert machines_of({"layers": [{"device": "pc.card"}], "by_helper": True, "helper": "mbp.cpu"}) == ("mbp.cpu",)


def test_a_batch_runs_through_a_real_entry_and_each_result_is_what_one_device_writes(tmp_path):
    import threading

    from test_entry_http import KEY, Chat, one_device_writes, serving

    from fjotur.batch.front import entry_send

    clock = Clock()
    book = Ledger(str(tmp_path / "b.db"), clock)
    codec = Chat(ends=range(0, 1000, 7))  # a token in seven ends an answer: each ends by itself, well within 80
    with serving(codec=codec) as (server, entry, _):
        send = entry_send(server.address[1], lambda: KEY.decode())
        runs = Scheduler(book, send, lambda: {"m": Seats(4)}, clock=clock)
        batch = book.create("alex", "m", "say", TEXT, {"max_tokens": 80, "temperature": 0}, docs(5))
        done = threading.Event()
        runs._start = lambda run: threading.Thread(target=lambda: (run(), done.set()), daemon=True).start()
        for _ in range(200):
            runs.round()
            if runs.progress("alex", batch)["state"] == "done":
                break
            done.wait(0.05)
            done.clear()
        results = book.results("alex", batch)
        assert [r["state"] for r in results] == ["done"] * 5
        for n, result in enumerate(results):
            messages = Text_body(n)
            assert result["value"] == one_device_writes(messages, 80, codec)[1]
        assert {r.kind for r in entry.records} == {"batch"} and all(r["machines"] == [] for r in results)


def Text_body(n):
    from fjotur.batch.shapes import Text

    return Text().body("say", f"doc {n}", "m", {})["messages"]


def test_a_front_that_goes_away_mid_answer_puts_the_piece_back_and_does_not_fail_it(tmp_path):
    import socket
    import threading as th

    from fjotur.batch.front import entry_send
    from fjotur.batch.schedule import Unreached

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(4)

    def serve():  # answers 200 and a stream, and goes away in the middle of it: what a restart looks like from here
        for _ in range(2):
            conn, _ = listener.accept()
            conn.recv(65536)
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
                         b"30\r\ndata: {\"choices\": [{\"delta\": {\"content\": \"hi\"}}]}\n\n\r\n" b"ff\r\npartial")
            conn.close()

    th.Thread(target=serve, daemon=True).start()
    send = entry_send(listener.getsockname()[1], lambda: "k")
    with pytest.raises(Unreached):
        send({"model": "m", "messages": []}, 0, lambda: False)
    book, runs, _, _ = setup(tmp_path, send, seats=3)
    batch = book.create("alex", "m", "summarize", TEXT, {}, docs(1))
    runs.round()
    about = book.about("alex", batch)
    assert about["counts"]["waiting"] == 1 and about["counts"]["failed"] == 0 and about["yielded"] == 1
    listener.close()


def test_what_sending_raises_unexpectedly_counts_toward_giving_up_and_a_request_that_cannot_be_made_fails_at_once(tmp_path):
    def send(body, behind, stopped):
        raise RuntimeError("something nobody foresaw")

    book, runs, _, clock = setup(tmp_path, send, seats=3)
    batch = book.create("alex", "m", "summarize", TEXT, {}, docs(1))
    runs.round()
    assert book.about("alex", batch)["counts"]["waiting"] == 1  # counted once, not given up
    for _ in range(2):
        runs.round()
    result = book.results("alex", batch)[0]
    assert (result["state"], result["code"]) == ("failed", "pool_error")
    api = book.create("alex", "m", "", {"kind": "request"}, {}, [("line 1", "{not json")])
    runs.round()
    result = book.results("alex", api)[0]
    assert (result["state"], result["code"]) == ("failed", "bad_request")


def test_a_machine_its_owner_took_back_is_said_held_and_is_no_longer_among_those_writing(tmp_path):
    entry = Entry(lambda body: answer("ok", machines=("pc.card",)))
    book, runs, pool, clock = setup(tmp_path, entry, seats=3)
    batch = book.create("alex", "m", "summarize", TEXT, {}, docs(4))
    runs.round()
    assert runs.progress("alex", batch)["machines"] == ["pc.card"]
    pool["m"] = Seats(3, {"pc": "taken back by its owner"})  # the PC left; the MacBook writes on
    entry.how = lambda body: answer("ok", machines=("mbp.cpu",))
    runs.round()
    progress = runs.progress("alex", batch)
    assert progress["held"] == {"pc": "taken back by its owner"} and progress["machines"] == ["mbp.cpu"]
    clock.now += 61  # what a machine wrote a minute ago does not make it one writing now
    pool["m"] = Seats(3)
    assert runs.progress("alex", batch)["machines"] == [] and runs.round() and runs.progress("alex", batch)["held"] == {}


def test_a_front_that_cannot_be_reached_is_waited_for_and_said_so_until_a_piece_comes_back(tmp_path):
    away = {"on": True}

    def how(body):
        if away["on"]:
            raise Unreached("connection refused")
        return answer("ok")

    book, runs, _, clock = setup(tmp_path, Entry(how), seats=3)
    batch = book.create("alex", "m", "summarize", TEXT, {}, docs(2))
    runs.round()
    progress = runs.progress("alex", batch)
    assert progress["state"] == "waiting_for" and "front" in progress["waiting_for"] and "eta_s" not in progress
    away["on"] = False
    clock.now += 61
    runs.round()
    runs.round()
    assert runs.progress("alex", batch)["state"] == "done" and "waiting_for" not in runs.progress("alex", batch)


def test_a_batch_whose_line_goes_beyond_where_it_may_go_waits_for_its_destination_and_says_so(tmp_path):
    away = {"on": True}

    def how(body):
        if away["on"]:
            raise Yielded("the line goes through pc.card, beyond where this work may go (mini)", code="outside")
        return answer("ok", machines=("mini.cpu",))

    book, runs, _, clock = setup(tmp_path, Entry(how), seats=3)
    batch = book.create("alex", "m", "summarize", TEXT, {}, docs(1), machines=["mini"])
    runs.round()
    progress = runs.progress("alex", batch)
    assert progress["state"] == "waiting_for" and progress["waiting_for"] == {
        "destination": "the line goes through pc.card, beyond where this work may go (mini)"}
    assert progress["held"] == {}  # no machine was taken back: it is where the work may go that holds it
    away["on"] = False
    clock.now += 61
    runs.round()
    runs.round()
    assert runs.progress("alex", batch)["state"] == "done"


def test_a_piece_the_pool_cut_short_is_yielded_with_the_machines_held_not_kept_or_failed():
    from test_entry_http import KEY, USER, CutShort, serving

    from fjotur.batch.front import entry_send
    from fjotur.batch.schedule import Yielded

    with serving(CutShort()) as (server, _, _):
        send = entry_send(server.address[1], lambda: KEY.decode())
        with pytest.raises(Yielded) as raised:
            send({"model": "m", "messages": USER, "temperature": 0}, 0, lambda: False)
        assert raised.value.held == {"mini": "the owner paused it"} and "no device" in str(raised.value)


def test_each_kept_result_says_what_computing_it_took_and_one_taken_over_from_a_trial_says_nothing(tmp_path):
    clock = Clock()

    def how(body):
        clock.now += 2.5  # the entry takes this long to answer
        if "doc 1" in body["messages"][-1]["content"]:
            return Sent(400, {"error": {"message": "too long", "type": "invalid_request_error"}})
        return Sent(200, {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 120, "completion_tokens": 7, "total_tokens": 127}}, ("pc.card",))

    book, runs, _, _ = setup(tmp_path, Entry(how), clock=clock)
    trial = book.create("alex", "m", "summarize", TEXT, {}, docs(1), trial=True)
    runs.round()
    assert book.results("alex", trial)[0]["usage"] == {"prompt_tokens": 120, "completion_tokens": 7, "seconds": 2.5}
    batch = book.create("alex", "m", "summarize", TEXT, {}, docs(3))
    for _ in range(3):
        runs.round()
    pieces = book.results("alex", batch)
    assert pieces[0]["state"] == "done" and pieces[0]["usage"] is None  # the trial's, computed once and counted there
    assert pieces[1]["state"] == "failed" and pieces[1]["usage"] is None  # refused: the entry computed nothing
    assert pieces[2]["usage"] == {"prompt_tokens": 120, "completion_tokens": 7, "seconds": 2.5}
    # the batch's sum, without its content: the piece computed here, not the trial's
    assert runs.progress("alex", batch)["usage"] == {"prompt_tokens": 120, "completion_tokens": 7, "seconds": 2.5, "pieces": 1}


def test_a_result_whose_entry_did_not_say_its_usage_keeps_the_seconds_and_no_tokens(tmp_path):
    book, runs, _, _ = setup(tmp_path, Entry())
    batch = book.create("alex", "m", "summarize", TEXT, {}, docs(1))
    runs.round()
    assert book.results("alex", batch)[0]["usage"] == {"prompt_tokens": None, "completion_tokens": None, "seconds": 0.0}


def test_a_piece_done_again_in_a_later_batch_is_counted_in_that_batch_and_not_twice(tmp_path):
    def how(body):
        ok = "only JSON" in body["messages"][0]["content"]
        return Sent(200, {"choices": [{"message": {"content": json.dumps({"甲方": "王", "金額": 1}) if ok else "?"}, "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 10, "completion_tokens": 2}}, ("pc.card",))

    book, runs, _, _ = setup(tmp_path, Entry(how))
    first = book.create("alex", "m", "extract", FIELDS, {}, docs(2))
    runs.round()
    assert runs.progress("alex", first)["usage"]["pieces"] == 2  # both computed, both failed
    draft = book.draft_retry("alex", first, "extract, only JSON")
    again = book.start_plan("alex", draft["plan"])
    runs.round()
    assert runs.progress("alex", again)["usage"] == {"prompt_tokens": 20, "completion_tokens": 4, "seconds": 0.0, "pieces": 2}
    assert runs.progress("alex", first)["counts"]["done"] == 2  # the first batch's pieces follow into the one that redid them
    assert runs.progress("alex", first)["usage"]["pieces"] == 2  # each batch counts what it computed: the failed tries were its own


def test_a_batch_waiting_for_the_pool_says_what_would_make_its_model_fit_and_stops_saying_it_once_laid_out(tmp_path):
    clock = [1000.0]
    book = Ledger(str(tmp_path / "b.db"), lambda: clock[0])
    missing = {"lend_more": {"pc.card": 2 << 30}, "units": {"pc.card": {"machine": "pc", "display_name": "PC", "kind": "nvidia"}},
               "another_machine": None}
    pool = {"m": Seats(0, {}, "no device can hold it", missing)}
    runs = Scheduler(book, lambda body, behind, stopped: Sent(200, {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}),
                     lambda: pool, clock=lambda: clock[0], start=lambda run: run())
    batch = book.create("alex", "m", "summarize", TEXT, {}, docs(1))
    runs.round()
    said = runs.progress("alex", batch)
    assert said["state"] == "waiting_for" and said["missing"] == missing
    pool["m"] = Seats(0, {"pc": "taken back by its owner"}, "no device can hold it", missing)
    runs.round()
    assert "missing" not in runs.progress("alex", batch)  # it waits for a machine taken back, not for more room
    pool["m"] = Seats(4)
    runs.round()
    assert "missing" not in runs.progress("alex", batch)


def test_the_units_asked_to_lend_more_are_named_by_their_machine_its_display_name_and_their_kind_and_nothing_more(tmp_path):
    """What the batches' token reads of the machines: for each unit asked to lend more, its machine, that machine's
    display name and the unit's kind, built from those three alone; nothing else the pool's file says of them."""
    from fjotur.batch.front import seats_from

    said = {"models": {"m": {"layers": [], "why_not": "no device can hold it",
                             "missing": {"lend_more": {"pc.card": 1 << 30, "mbp.cpu": 2 << 30}, "another_machine": None}}},
            "machines": {"pc": {"display_name": "PC", "address": "10.0.0.2", "account": "alex@example.com", "memory": 64 << 30,
                                "units": {"pc.card": {"kind": "nvidia", "model": "NVIDIA GeForce RTX 4070 Ti", "memory": 12 << 30},
                                          "pc.cpu": {"kind": "cpu"}}},
                         "mbp": {"display_name": "x" * 41, "units": {"mbp.cpu": {"kind": "a toaster"}}},
                         "nas": {"display_name": "Basement", "units": {}}}}
    clock = [1000.0]
    book = Ledger(str(tmp_path / "b.db"), lambda: clock[0])
    runs = Scheduler(book, lambda body, behind, stopped: Sent(200, {}), seats_from(lambda: said), clock=lambda: clock[0],
                     start=lambda run: run())
    batch = book.create("alex", "m", "summarize", TEXT, {}, docs(1))
    runs.round()
    shown = runs.progress("alex", batch)["missing"]
    assert shown == {"lend_more": {"pc.card": 1 << 30, "mbp.cpu": 2 << 30}, "another_machine": None,
                     "units": {"pc.card": {"machine": "pc", "display_name": "PC", "kind": "nvidia"},  # not its model, memory, address
                               "mbp.cpu": {"machine": "mbp", "display_name": None, "kind": None}}}  # too long, a kind not known
    said["machines"]["nas"]["hardware"] = {"nas.cpu": {"kind": "cpu", "model": "Intel N100", "threads": 4}}
    said["models"]["m"]["missing"]["lend_more"]["nas.cpu"] = 1 << 29  # not in its units (not lent now), in its hardware
    assert seats_from(lambda: said)()["m"].missing["units"]["nas.cpu"] == {"machine": "nas", "display_name": "Basement", "kind": "cpu"}
    for name, expected in (("PC\n<b>", None), (" PC ", None), ("", None), ("書房的 Mac", "書房的 Mac")):
        said["machines"]["pc"]["display_name"] = name
        assert seats_from(lambda: said)()["m"].missing["units"]["pc.card"]["display_name"] == expected
