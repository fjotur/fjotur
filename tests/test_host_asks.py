import json
import threading
import time

import pytest

from fjotur.host.asks import AskFailed, Asks


def chunks(text, *, last=None, every=0.0, gate=None):
    """A fake entry's stream: one chunk a character, then a last chunk with what the entry adds at the end."""
    def stream(body, stopped):
        for ch in text:
            if gate is not None:
                gate.wait(5)
            if every:
                time.sleep(every)
            if stopped():
                return
            yield {"id": "job-1", "model": body["model"], "choices": [{"index": 0, "delta": {"content": ch}, "finish_reason": None}]}
        yield {"id": "job-1", "model": body["model"], "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
               **(last or {})}
    return stream


SERVED = {"layers": [{"device": "pc.card", "first": 1, "last": 28}], "helpers": ["pc.cpu"], "by_helper": False, "carries": 0}
USAGE = {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}


def wait_done(asks, caller, job_id):
    for _ in range(100):
        if asks.status(caller, job_id, wait=0.5)["state"] in ("done", "failed", "cancelled", "lost"):
            return
    raise AssertionError("never ended")


def test_an_ask_runs_in_the_host_and_its_answer_has_one_shape(tmp_path):
    asks = Asks(tmp_path, chunks("Paris", last={"served_by": SERVED, "usage": USAGE}), revision_of=lambda m: "3680d0ca4103")
    started = asks.start("research-project", {"model": "o/m", "prompt": "Capital of France?", "system": "One word."}, client="claude-code")
    assert started["state"] == "queued" and started["job_id"].startswith("ask-")
    wait_done(asks, "research-project", started["job_id"])
    answer = asks.result("research-project", started["job_id"])
    assert answer["text"] == "Paris" and answer["finish_reason"] == "stop" and answer["model_revision"] == "3680d0ca4103"
    assert answer["deterministic"] and answer["served_by"] == SERVED and answer["interrupted"] is None and answer["warnings"] == []
    metrics = answer["metrics"]
    assert metrics["queue_ms"] is None and metrics["input_tokens"] == 12 and metrics["output_tokens"] == 5 and metrics["total_ms"] >= 0
    record = json.loads((tmp_path / "research-project" / f"{started['job_id']}.json").read_text())
    assert record["request"]["messages"][0] == {"role": "system", "content": "One word."} and record["client"] == "claude-code"
    assert (tmp_path / "research-project" / f"{started['job_id']}.json").stat().st_mode & 0o777 == 0o600  # it holds the prompt


def test_what_was_asked_and_what_was_used_are_said(tmp_path):
    used = {"temperature_asked": 0.7, "temperature_used": 0, "why": "this engine takes the best-scoring token"}
    asks = Asks(tmp_path, chunks("Paris", last={"sampling": used, "usage": USAGE}))
    job = asks.start("owner", {"model": "o/m", "prompt": "Capital of France?", "temperature": 0.7})["job_id"]
    wait_done(asks, "owner", job)
    answer = asks.result("owner", job)
    assert answer["text"] == "Paris" and answer["sampling"] == used and answer["deterministic"] and answer["temperature"] == 0
    assert answer["interrupted"] is None and len(answer["warnings"]) == 1


def test_an_answer_the_entry_cut_short_is_kept_as_written_and_says_why_not_failed(tmp_path):
    from test_entry_http import KEY, CutShort, serving

    from fjotur.host.asks import entry_stream

    with serving(CutShort()) as (server, _, _):
        asks = Asks(tmp_path, entry_stream(server.address[1], lambda: KEY.decode()))
        job = asks.start("owner", {"model": "m", "prompt": "hello", "temperature": 0})["job_id"]
        wait_done(asks, "owner", job)
        answer = asks.result("owner", job)
    assert asks.status("owner", job)["state"] == "done" and answer["finish_reason"] == "interrupted"
    assert answer["interrupted"]["held"] == {"mini": "the owner paused it"} and answer["metrics"]["output_tokens"] == 3
    assert len(answer["text"]) > 0 and any("cut short" in w for w in answer["warnings"])
    assert not any("max_tokens" in w for w in answer["warnings"])


def test_an_ask_is_cancelled_where_it_runs_and_keeps_what_it_wrote(tmp_path):
    wrote = threading.Event()

    def stream(body, stopped):  # one character written, then held there until it is cancelled
        for n, chunk in enumerate(chunks("a long answer")(body, stopped)):
            yield chunk
            if n == 0:
                wrote.set()  # set as the next chunk is asked for: the first is in the answer by then
                end = time.monotonic() + 10
                while not stopped() and time.monotonic() < end:
                    time.sleep(0.01)

    asks = Asks(tmp_path, stream)
    job = asks.start("owner", {"model": "o/m", "prompt": "write"})["job_id"]
    assert wrote.wait(10)
    with pytest.raises(AskFailed) as raised:
        asks.result("owner", job)
    assert raised.value.code == "not_finished"
    assert asks.cancel("owner", job)["state"] == "cancelled"
    answer = asks.result("owner", job)
    assert answer["finish_reason"] == "cancelled" and 0 < len(answer["text"]) < len("a long answer")


def test_a_caller_sees_only_its_own_asks_and_a_wrong_id_is_not_a_new_one(tmp_path):
    asks = Asks(tmp_path, chunks("ok"))
    job = asks.start("research-project", {"model": "o/m", "prompt": "hi"})["job_id"]
    wait_done(asks, "research-project", job)
    for caller, job_id in (("someone-else", job), ("research-project", "ask-000000000000"), ("research-project", "../../etc")):
        with pytest.raises(AskFailed) as raised:
            asks.status(caller, job_id)
        assert raised.value.code == "not_found"
    assert [j["job_id"] for j in asks.list("research-project")] == [job] and asks.list("someone-else") == []


def test_what_cannot_be_asked_is_refused_before_anything_runs(tmp_path):
    ran = []
    asks = Asks(tmp_path, lambda body, stopped: ran.append(body) or iter(()))
    for bad in ({"model": "o/m"}, {"model": "o/m", "prompt": "x", "messages": []}, {"model": "o/m", "prompt": "x", "max_tokens": 0},
                {"model": "o/m", "prompt": "x", "temperature": -1}, {"model": "o/m", "prompt": "x", "logprobs": True},
                {"model": "o/m", "prompt": "x", "seed": -1}, {"model": "o/m", "prompt": "x", "kind": "training"},
                {"model": "o/m", "messages": [{"role": "user"}]}):
        with pytest.raises(AskFailed) as raised:
            asks.start("owner", bad)
        assert raised.value.code == "bad_request"
    assert ran == [] and list(tmp_path.glob("*/*.json")) == []


def test_a_host_that_starts_again_marks_what_it_was_running_lost_and_forgets_old_asks(tmp_path):
    gate = threading.Event()
    asks = Asks(tmp_path, chunks("abc", gate=gate))
    job = asks.start("owner", {"model": "o/m", "prompt": "x"})["job_id"]
    for _ in range(100):  # the host stops while the ask runs, not before it has begun to
        if asks.status("owner", job, wait=0.05)["state"] == "running":
            break
    assert asks.status("owner", job)["state"] == "running"
    old = tmp_path / "owner" / "ask-aaaaaaaaaaaa.json"
    old.write_text(json.dumps({"job_id": "ask-aaaaaaaaaaaa", "caller": "owner", "state": "done", "created_at": time.time() - 8 * 86400}))
    again = Asks(tmp_path, chunks(""))
    assert again.recover() == [job] and not old.exists()
    assert again.status("owner", job)["state"] == "lost"
    gate.set()


def test_a_seed_goes_to_the_entry_and_the_one_used_comes_back_and_makes_the_answer_one_that_repeats(tmp_path):
    sent = []

    def stream(body, stopped):
        sent.append(body)
        yield {"seed": body.get("seed", 4242), "choices": [{"delta": {"content": "Rome"}, "finish_reason": None}]}
        yield {"seed": body.get("seed", 4242), "choices": [{"delta": {}, "finish_reason": "stop"}], "usage": USAGE}

    asks = Asks(tmp_path, stream)
    job = asks.start("owner", {"model": "o/m", "prompt": "Capital of Italy?", "temperature": 0.7, "seed": 11})["job_id"]
    wait_done(asks, "owner", job)
    answer = asks.result("owner", job)
    assert sent[0]["seed"] == 11 and sent[0]["temperature"] == 0.7
    assert (answer["temperature"], answer["seed"], answer["sampling"], answer["deterministic"]) == (0.7, 11, None, True)
    job = asks.start("owner", {"model": "o/m", "prompt": "again", "temperature": 0.7})["job_id"]  # no seed: the entry's comes back
    wait_done(asks, "owner", job)
    assert asks.result("owner", job)["seed"] == 4242 and "seed" not in sent[1]


def test_the_text_written_so_far_can_be_had_from_any_point(tmp_path):
    gate = threading.Event()
    asks = Asks(tmp_path, chunks("abcdef", gate=gate))
    job = asks.start("owner", {"model": "o/m", "prompt": "x"})["job_id"]
    gate.set()
    wait_done(asks, "owner", job)
    assert asks.status("owner", job, from_char=2)["text"] == "cdef" and "text" not in asks.status("owner", job)


def test_a_wait_for_the_model_to_load_is_said_apart_and_not_counted_as_reading_the_prompt(tmp_path):
    now = [1000.0]  # the clock the ask's times are taken by: it moves when the stream says time has passed

    def stream(body, stopped):
        now[0] += 0.3  # the model loading before the first token
        yield {"id": "job-1", "model": body["model"], "choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": None}]}
        yield {"id": "job-1", "model": body["model"], "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
               "served_by": {**SERVED, "load_ms": 250}, "usage": USAGE}

    asks = Asks(tmp_path, stream, monotonic=lambda: now[0])
    job = asks.start("owner", {"model": "o/m", "prompt": "hi"})["job_id"]
    until = time.monotonic() + 10  # (by the real clock: a wait inside the ask would never end by one that stands still)
    while asks.status("owner", job)["state"] != "done" and time.monotonic() < until:
        time.sleep(0.01)
    metrics = asks.result("owner", job)["metrics"]
    assert metrics["load_ms"] == 250 and metrics["first_token_ms"] == 50  # 300 ms in all, 250 of them loading


def test_a_batch_ask_says_so_to_the_entry_and_an_interactive_one_says_nothing(tmp_path):
    sent = []

    def stream(body, stopped):
        sent.append(body)
        yield {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "usage": USAGE}

    asks = Asks(tmp_path, stream)
    for ask in ({"model": "o/m", "prompt": "one of many", "kind": "batch"}, {"model": "o/m", "prompt": "now", "kind": "interactive"},
                {"model": "o/m", "prompt": "now"}):
        wait_done(asks, "owner", asks.start("owner", ask)["job_id"])
    assert [body.get("kind") for body in sent] == ["batch", None, None]


@pytest.mark.parametrize("written, said", [(5, "where the model's context ends (12 prompt tokens and 5 written), before max_tokens (1024)"),
                                           (1024, "stopped at max_tokens (1024)")])
def test_an_answer_cut_where_the_context_ends_is_not_said_to_have_stopped_at_max_tokens(tmp_path, written, said):
    def stream(body, stopped):
        yield {"choices": [{"delta": {"content": "x"}, "finish_reason": None}]}
        yield {"choices": [{"delta": {}, "finish_reason": "length"}],
               "usage": {"prompt_tokens": 12, "completion_tokens": written, "total_tokens": 12 + written}}
    asks = Asks(tmp_path, stream)
    job = asks.start("owner", {"model": "o/m", "prompt": "write", "max_tokens": 1024})["job_id"]
    wait_done(asks, "owner", job)
    assert [w for w in asks.result("owner", job)["warnings"] if said in w]


@pytest.mark.parametrize("given", [{}, {"max_tokens": None}])
def test_an_ask_that_names_no_limit_is_given_none_and_ends_where_the_context_does(tmp_path, given):
    sent = []

    def stream(body, stopped):
        sent.append(body)
        yield {"choices": [{"delta": {"reasoning_content": "x"}, "finish_reason": None}]}
        yield {"choices": [{"delta": {}, "finish_reason": "length"}],
               "usage": {"prompt_tokens": 12, "completion_tokens": 8180, "total_tokens": 8192}}
    asks = Asks(tmp_path, stream)
    job = asks.start("owner", {"model": "o/m", "prompt": "write", **given})["job_id"]
    wait_done(asks, "owner", job)
    assert "max_tokens" not in sent[0]  # how far an answer may run is said in one place, the entry
    warnings = asks.result("owner", job)["warnings"]
    assert any("where the model's context ends (12 prompt tokens and 8180 written)" in w for w in warnings)
    assert any("still thinking" in w and "with thinking false" in w for w in warnings) and not any("max_tokens" in w for w in warnings)


def test_how_a_token_is_drawn_beyond_a_temperature_goes_on_to_the_entry_which_checks_it(tmp_path):
    ran = []
    asks = Asks(tmp_path, lambda body, stopped: ran.append(body) or iter(()))
    drawn = {"top_k": 20, "top_p": 0.95, "presence_penalty": 1.5, "frequency_penalty": 0}
    asks.start("owner", {"model": "o/m", "prompt": "x", "temperature": 1.0, **drawn})
    deadline = time.monotonic() + 5
    while not ran and time.monotonic() < deadline:
        time.sleep(0.01)
    assert {key: ran[0][key] for key in drawn} == drawn


def _thinks(sent, answer="391", finish="stop", written=40):
    def stream(body, stopped):
        sent.append(body)
        for piece in ("17 times 20 ", "is 340, ", "plus 51"):
            yield {"choices": [{"delta": {"reasoning_content": piece}, "finish_reason": None}]}
        if answer:
            yield {"choices": [{"delta": {"content": answer}, "finish_reason": None}]}
        yield {"choices": [{"delta": {}, "finish_reason": finish}],
               "usage": {"prompt_tokens": 12, "completion_tokens": written, "total_tokens": 12 + written}}
    return stream


def test_the_thinking_switch_goes_to_the_entry_and_the_thinking_comes_back_apart_from_the_answer(tmp_path):
    sent = []
    asks = Asks(tmp_path, _thinks(sent))
    jobs = [asks.start("owner", {"model": "o/m", "prompt": prompt, **given})["job_id"]
            for prompt, given in (("17 x 23?", {"thinking": True}), ("18 x 23?", {"thinking": False}), ("19 x 23?", {}))]
    for job in jobs:
        wait_done(asks, "owner", job)
    assert len(sent) == 3  # each ask runs by itself, so they come in any order: what each was sent with is told by its prompt
    assert {body["messages"][-1]["content"]: body.get("chat_template_kwargs") for body in sent} == {
        "17 x 23?": {"enable_thinking": True}, "18 x 23?": {"enable_thinking": False}, "19 x 23?": None}
    answer = asks.result("owner", jobs[0])
    assert answer["text"] == "391" and answer["thinking"] == "17 times 20 is 340, plus 51"
    assert asks.status("owner", jobs[0], from_char=0, from_thought=9) == {
        **asks.status("owner", jobs[0]), "text": "391", "thinking": "20 is 340, plus 51"}
    with pytest.raises(AskFailed, match="thinking is true or false"):
        asks.start("owner", {"model": "o/m", "prompt": "x", "thinking": "yes"})


def test_an_answer_cut_while_the_model_was_still_thinking_says_so(tmp_path):
    asks = Asks(tmp_path, _thinks([], answer="", finish="length", written=1024))
    job = asks.start("owner", {"model": "o/m", "prompt": "a hard one"})["job_id"]
    wait_done(asks, "owner", job)
    answer = asks.result("owner", job)
    assert answer["text"] == "" and answer["thinking"]
    assert any("still thinking" in w for w in answer["warnings"])


def test_an_ask_the_pool_is_too_busy_to_take_says_when_to_send_it_again(tmp_path):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from fjotur.host.asks import entry_stream

    class Busy(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            data = json.dumps({"error": {"message": "every seat of m is taken", "code": "busy"}}).encode()
            self.send_response(503)
            self.send_header("Retry-After", "240")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Busy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        asks = Asks(tmp_path, entry_stream(server.server_address[1], lambda: "key"))
        job = asks.start("owner", {"model": "m", "prompt": "hello", "temperature": 0})["job_id"]
        wait_done(asks, "owner", job)
        with pytest.raises(AskFailed) as refused:
            asks.result("owner", job)
    finally:
        server.shutdown()
        server.server_close()
    assert refused.value.code == "busy" and refused.value.retry_after == 240
    assert "every seat" in str(refused.value)


def test_how_many_tokens_are_written_so_far_is_said_while_an_ask_is_written(tmp_path):
    def counted(body, stopped):
        for n, chunk in enumerate(chunks("abcd", last={"usage": USAGE})(body, stopped), 1):
            yield {**chunk, "written_tokens": n} if chunk["choices"][0]["delta"].get("content") else chunk

    asks = Asks(tmp_path, counted)
    job = asks.start("owner", {"model": "m", "prompt": "hello", "temperature": 0})["job_id"]
    wait_done(asks, "owner", job)
    assert asks.status("owner", job)["written_tokens"] == 4


def test_a_host_that_runs_on_forgets_old_asks_too_and_never_one_that_runs(tmp_path):
    now = [1000.0]
    asks = Asks(tmp_path, chunks(""), clock=lambda: now[0])
    (tmp_path / "owner").mkdir()
    for name, state in (("aaaaaaaaaaaa", "done"), ("bbbbbbbbbbbb", "running"), ("cccccccccccc", "failed")):
        (tmp_path / "owner" / f"ask-{name}.json").write_text(json.dumps({"job_id": f"ask-{name}", "caller": "owner", "state": state, "created_at": 1000.0}))
    assert asks.forget_old() == 0
    now[0] += 7 * 86400
    assert asks.forget_old() == 0  # a week, and not past it
    now[0] += 60
    assert asks.forget_old() == 0  # looked at within the hour
    now[0] += 3600
    assert asks.forget_old() == 2 and [p.name for p in (tmp_path / "owner").iterdir()] == ["ask-bbbbbbbbbbbb.json"]
