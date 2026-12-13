"""The OpenAI batch API over the batches here, as OpenAI's own client library uses it (skipped where it is not
installed: it is not one of Fjotur's dependencies)."""

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from fjotur.batch.ledger import Ledger
from fjotur.batch.openai import OpenAIBatches
from fjotur.batch.schedule import Scheduler, Seats, Sent

openai = pytest.importorskip("openai")


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0

    def __call__(self):
        return self.now


def serve(api: OpenAIBatches):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _any(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            path, _, query = self.path.partition("?")
            status, kind, data = api.handle("api", self.command, path, query, self.headers.get("Content-Type", ""), body)
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = do_DELETE = _any

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def pool(tmp_path):
    clock = Clock()
    book = Ledger(str(tmp_path / "b.db"), clock)

    def send(body, behind, stopped):
        said = body["messages"][-1]["content"]
        if said == "refuse me":
            return Sent(400, {"error": {"message": "the prompt is too long", "type": "invalid_request_error"}})
        return Sent(200, {"id": f"job-{said}", "object": "chat.completion", "model": body["model"],
                          "choices": [{"index": 0, "message": {"role": "assistant", "content": said.upper()}, "finish_reason": "stop"}],
                          "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}})

    held = []
    runs = Scheduler(book, send, lambda: {"m": Seats(10)}, clock=clock, start=held.append)
    api = OpenAIBatches(book, runs, lambda: ["m"], clock)
    server = serve(api)
    client = openai.OpenAI(base_url=f"http://127.0.0.1:{server.server_address[1]}/v1", api_key="k", max_retries=0)

    def work():
        runs.round()
        while held:
            held.pop(0)()

    yield client, work, clock
    server.shutdown()


def lines(*asked):
    return "\n".join(json.dumps({"custom_id": custom, "method": "POST", "url": "/v1/chat/completions",
                                 "body": {"model": "m", "messages": [{"role": "user", "content": content}]}})
                     for custom, content in asked).encode()


def test_a_batch_handed_in_with_openais_client_is_run_and_its_results_read_back_with_it(pool):
    client, work, _ = pool
    upload = client.files.create(file=("in.jsonl", io.BytesIO(lines(("a", "hello"), ("b", "refuse me"), ("c", "bye")))), purpose="batch")
    assert upload.purpose == "batch" and upload.filename == "in.jsonl" and upload.bytes > 0
    batch = client.batches.create(input_file_id=upload.id, endpoint="/v1/chat/completions", completion_window="24h",
                                  metadata={"job": "nightly"})
    assert batch.status == "in_progress" and batch.request_counts.total == 3 and batch.metadata == {"job": "nightly"}
    work()
    done = client.batches.retrieve(batch.id)
    assert done.status == "completed" and (done.request_counts.completed, done.request_counts.failed) == (2, 1)
    out = [json.loads(line) for line in client.files.content(done.output_file_id).text.splitlines()]
    assert {line["custom_id"]: line["response"]["body"]["choices"][0]["message"]["content"] for line in out} == {"a": "HELLO", "c": "BYE"}
    assert all(line["response"]["status_code"] == 200 and line["error"] is None for line in out)
    [refused] = [json.loads(line) for line in client.files.content(done.error_file_id).text.splitlines()]
    assert refused["custom_id"] == "b" and refused["response"]["status_code"] == 400
    assert client.files.retrieve(done.output_file_id).purpose == "batch_output"
    listed = client.batches.list(limit=10)
    assert [b.id for b in listed.data] == [batch.id]
    assert client.files.delete(upload.id).deleted


def test_a_cancelled_batch_and_an_expired_one_say_so_and_keep_what_was_done(pool):
    client, work, clock = pool
    upload = client.files.create(file=("in.jsonl", io.BytesIO(lines(("a", "x"), ("b", "y")))), purpose="batch")
    batch = client.batches.create(input_file_id=upload.id, endpoint="/v1/chat/completions", completion_window="24h")
    cancelled = client.batches.cancel(batch.id)
    assert cancelled.status == "cancelled" and cancelled.request_counts.failed == 2
    errors = [json.loads(line) for line in client.files.content(cancelled.error_file_id).text.splitlines()]
    assert {line["error"]["code"] for line in errors} == {"batch_cancelled"}
    later = client.batches.create(input_file_id=upload.id, endpoint="/v1/chat/completions", completion_window="24h")
    clock.now += 24 * 3600 + 1
    work()
    assert client.batches.retrieve(later.id).status == "expired"


def test_a_file_whose_lines_are_wrong_is_refused_with_the_line_said(pool):
    client, _, _ = pool
    bad = [b'{"custom_id": "a", "method": "POST", "url": "/v1/embeddings", "body": {"model": "m"}}',
           lines(("a", "x"), ("a", "y")),
           b'{"custom_id": "a", "method": "POST", "url": "/v1/chat/completions", "body": {"model": "other", "messages": []}}']
    for data, said in zip(bad, ("line 1: method is POST and url", "line 2: custom_id", "does not serve 'other'")):
        upload = client.files.create(file=("in.jsonl", io.BytesIO(data)), purpose="batch")
        with pytest.raises(openai.BadRequestError, match=said):
            client.batches.create(input_file_id=upload.id, endpoint="/v1/chat/completions", completion_window="24h")
    with pytest.raises(openai.BadRequestError, match="24h"):
        client.batches.create(input_file_id=upload.id, endpoint="/v1/chat/completions", completion_window="1h")
    with pytest.raises(openai.NotFoundError):
        client.batches.retrieve("batch_nope")


def test_the_entry_hands_the_batch_api_to_the_host_which_lets_in_only_the_entrys_key(tmp_path):
    from test_entry_http import KEY, serving

    from fjotur.front import batches_at
    from fjotur.host.page import PageServer

    clock = Clock()
    book = Ledger(str(tmp_path / "b.db"), clock)
    held = []
    runs = Scheduler(book, lambda body, behind, stopped: Sent(200, {"id": "job-1", "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}),
        lambda: {"m": Seats(4)}, clock=clock, start=held.append)

    class Host:  # what the page needs of the host's actions for this: the entry's key, and the batches
        openai_batches = OpenAIBatches(book, runs, lambda: ["m"], clock)

        def entry(self):
            return 1, KEY.decode()

    (tmp_path / "web").mkdir()
    page = PageServer(Host(), tmp_path / "web", "page-token", port=0)
    try:
        with serving(batches=batches_at(page.port, KEY)) as (server, _, _):
            client = openai.OpenAI(base_url=f"http://127.0.0.1:{server.address[1]}/v1", api_key=KEY.decode(), max_retries=0)
            upload = client.files.create(file=("in.jsonl", io.BytesIO(lines(("a", "hi")))), purpose="batch")
            batch = client.batches.create(input_file_id=upload.id, endpoint="/v1/chat/completions", completion_window="24h")
            runs.round()
            while held:
                held.pop(0)()
            assert client.batches.retrieve(batch.id).request_counts.completed == 1
            assert client.files.delete(upload.id).deleted
            wrong = openai.OpenAI(base_url=f"http://127.0.0.1:{server.address[1]}/v1", api_key="wrong", max_retries=0)
            with pytest.raises(openai.AuthenticationError):
                wrong.batches.list()
        page_client = openai.OpenAI(base_url=f"http://127.0.0.1:{page.port}/v1", api_key="page-token", max_retries=0)
        with pytest.raises(openai.NotFoundError):  # the host lets in the entry's key only, not anything else
            page_client.batches.list()
    finally:
        page.close()
