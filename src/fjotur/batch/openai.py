"""The OpenAI batch API over the batches here: files handed in (JSON lines, one chat completions request a line), a
batch made of one, its status, and its output and error files. What is made is the same kind of batch the page hands
in; each piece is a whole request, sent as it is and answered as it is (``shapes.Request``).

Where it differs from OpenAI's, it says so: a file whose lines are wrong is refused when the batch is created (OpenAI
takes the batch and then fails it in ``validating``); a batch's requests all name one model (as OpenAI's must);
``completion_window`` is 24h, and the batch does expire then, with what was done kept.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from email.parser import BytesParser
from email.policy import HTTP
from urllib.parse import parse_qs

from .ledger import CANCELLED, DONE, EXPIRED, FAILED, WAITING, Ledger, NotFound
from .schedule import Scheduler

ENDPOINT = "/v1/chat/completions"
WINDOW_S = 24 * 3600
MOST_FILE = 200 * 2**20
MOST_LINES = 50_000


class ApiError(Exception):
    def __init__(self, status: int, message: str, kind: str = "invalid_request_error", param: str | None = None,
                 code: str | None = None) -> None:
        super().__init__(message)
        self.status, self.kind, self.param, self.code = status, kind, param, code

    def body(self) -> dict:
        return {"error": {"message": str(self), "type": self.kind, "param": self.param, "code": self.code}}


def _json(status: int, body) -> tuple[int, str, bytes]:
    return status, "application/json", json.dumps(body, ensure_ascii=False).encode()


class OpenAIBatches:
    def __init__(self, ledger: Ledger, scheduler: Scheduler, served: Callable[[], list[str]], clock: Callable[[], float],
                 machines_now: Callable[[], list[str] | None] = lambda: None):
        """``served``: the models the pool serves now; ``machines_now``: its machines now, where a batch made here may
        go (fixed when it is made: a machine that joins later is not among them)."""
        self._ledger, self._scheduler, self._served, self._clock = ledger, scheduler, served, clock
        self._machines_now = machines_now

    def handle(self, caller: str, method: str, path: str, query: str, content_type: str, body: bytes) -> tuple[int, str, bytes]:
        """One request: ``(status, content type, body)``."""
        try:
            return self._route(caller, method, path.rstrip("/"), parse_qs(query), content_type, body)
        except ApiError as error:
            return _json(error.status, error.body())
        except NotFound as error:
            return _json(404, ApiError(404, str(error), code="not_found").body())

    def _route(self, caller, method, path, query, content_type, body):
        parts = path.split("/")[2:]  # after /v1/
        if parts == ["files"] and method == "POST":
            return _json(200, self._upload(caller, content_type, body))
        if parts == ["files"] and method == "GET":
            return _json(200, {"object": "list", "data": [self._file_object(f) for f in self._ledger.files(caller)], "has_more": False})
        if len(parts) >= 2 and parts[0] == "files":
            file = parts[1]
            if len(parts) == 3 and parts[2] == "content" and method == "GET":
                return 200, "application/jsonl", self._content(caller, file)
            if len(parts) == 2 and method == "GET":
                return _json(200, self._file(caller, file))
            if len(parts) == 2 and method == "DELETE":
                self._ledger.delete_file(caller, file)
                return _json(200, {"id": file, "object": "file", "deleted": True})
        if parts == ["batches"] and method == "POST":
            return _json(200, self._create(caller, body))
        if parts == ["batches"] and method == "GET":
            return _json(200, self._list(caller, query))
        if len(parts) >= 2 and parts[0] == "batches":
            batch = parts[1]
            self._own(caller, batch)
            if len(parts) == 2 and method == "GET":
                return _json(200, self._batch(caller, batch))
            if len(parts) == 3 and parts[2] == "cancel" and method == "POST":
                self._scheduler.cancel(caller, batch)
                return _json(200, self._batch(caller, batch))
        raise ApiError(404, f"nothing to {method} at {path}", code="not_found")

    # -- files

    def _upload(self, caller: str, content_type: str, body: bytes) -> dict:
        if not content_type.startswith("multipart/form-data"):
            raise ApiError(400, "a file is uploaded as multipart/form-data, with purpose and file")
        if len(body) > MOST_FILE:
            raise ApiError(400, f"a file is at most {MOST_FILE // 2**20} MB", param="file")
        message = BytesParser(policy=HTTP).parsebytes(b"Content-Type: " + content_type.encode() + b"\r\n\r\n" + body)
        fields, filename, data = {}, None, None
        for part in message.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if name == "file":
                filename, data = part.get_filename() or "batch.jsonl", part.get_payload(decode=True) or b""
            elif name:
                fields[name] = (part.get_payload(decode=True) or b"").decode(errors="replace")
        if fields.get("purpose") != "batch":
            raise ApiError(400, "files here are for batches: purpose is batch", param="purpose")
        if data is None:
            raise ApiError(400, "no file was sent", param="file")
        return self._file_object(self._ledger.put_file(caller, filename, "batch", data))

    def _file_object(self, found: dict) -> dict:
        return {"id": found["id"], "object": "file", "bytes": found["bytes"], "created_at": int(found["created_at"]),
                "filename": found["filename"], "purpose": found["purpose"], "status": "processed"}

    def _outputs(self, caller: str, file: str) -> tuple[str, str] | None:
        """A batch's output or error file, made from its results when asked: ``(batch, "output" or "error")``."""
        for kind in ("output", "error"):
            if file.startswith("file-batch_") and file.endswith(f"-{kind}"):
                batch = file[len("file-"):-len(f"-{kind}")]
                self._own(caller, batch)
                return batch, kind
        return None

    def _file(self, caller: str, file: str) -> dict:
        made = self._outputs(caller, file)
        if made is None:
            return self._file_object(self._ledger.file(caller, file))
        content = self._content(caller, file)
        about = self._ledger.about(caller, made[0])
        return {"id": file, "object": "file", "bytes": len(content), "created_at": int(about["ended_at"] or self._clock()),
                "filename": f"{made[0]}_{made[1]}.jsonl", "purpose": "batch_output", "status": "processed"}

    def _content(self, caller: str, file: str) -> bytes:
        made = self._outputs(caller, file)
        if made is None:
            return self._ledger.file(caller, file, content=True)["content"]
        batch, kind = made
        about = self._ledger.about(caller, batch)
        lines = []
        for piece in self._ledger.results(caller, batch):
            line = self._line(batch, piece, about["state"])
            if line is not None and (kind == "output") == (line["error"] is None and line["response"]["status_code"] == 200):
                lines.append(json.dumps(line, ensure_ascii=False))
        return ("\n".join(lines) + ("\n" if lines else "")).encode()

    @staticmethod
    def _line(batch: str, piece: dict, state: str) -> dict | None:
        said = {"id": f"batch_req_{batch}_{piece['n']}", "custom_id": piece["place"]}
        if piece["state"] == DONE:
            value = piece["value"] or {}
            return {**said, "response": {"status_code": value.get("status_code"), "request_id": (value.get("body") or {}).get("id"),
                                         "body": value.get("body")}, "error": None}
        if piece["state"] == FAILED:
            return {**said, "response": None, "error": {"code": "server_error", "message": piece["reason"]}}
        if piece["state"] == WAITING and state in (CANCELLED, EXPIRED):
            return {**said, "response": None, "error": {"code": f"batch_{state}", "message": f"the batch was {state} before this request ran"}}
        return None

    # -- batches

    def _create(self, caller: str, body: bytes) -> dict:
        try:
            asked = json.loads(body or b"{}")
        except ValueError:
            raise ApiError(400, "the body is not JSON") from None
        if asked.get("endpoint") != ENDPOINT:
            raise ApiError(400, f"the endpoint here is {ENDPOINT}", param="endpoint")
        if asked.get("completion_window") != "24h":
            raise ApiError(400, "completion_window is 24h", param="completion_window")
        metadata = asked.get("metadata")
        if metadata is not None and (not isinstance(metadata, dict) or len(metadata) > 16
                                     or not all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items())):
            raise ApiError(400, "metadata is up to 16 keys, each with a text value", param="metadata")
        if not isinstance(asked.get("input_file_id"), str):
            raise ApiError(400, "input_file_id names a file uploaded for a batch", param="input_file_id")
        data = self._ledger.file(caller, asked["input_file_id"], content=True)["content"]
        model, pieces = self._requests(data)
        if model not in self._served():
            raise ApiError(400, f"the pool does not serve {model!r}", param="model", code="model_not_found")
        now = self._clock()
        batch = self._ledger.create(caller, model, "", {"kind": "request"}, {}, pieces, source="openai",
                                    metadata={"input_file_id": asked["input_file_id"], "metadata": metadata},
                                    expires_at=now + WINDOW_S, machines=self._machines_now())
        self._scheduler.wake()
        return self._batch(caller, batch)

    @staticmethod
    def _requests(data: bytes) -> tuple[str, list[tuple[str, str]]]:
        """The file's requests, every line checked: ``(model, [(custom_id, request)])``."""
        pieces, seen, model = [], set(), None
        for number, line in enumerate(data.decode("utf-8-sig", errors="strict").splitlines(), 1):
            if not line.strip():
                continue
            try:
                request = json.loads(line)
            except ValueError:
                raise ApiError(400, f"line {number} is not JSON") from None
            body = request.get("body") if isinstance(request, dict) else None
            custom = request.get("custom_id") if isinstance(request, dict) else None
            if not isinstance(custom, str) or not custom or custom in seen:
                raise ApiError(400, f"line {number}: custom_id is text, different on every line")
            if request.get("method") != "POST" or request.get("url") != ENDPOINT:
                raise ApiError(400, f"line {number}: method is POST and url is {ENDPOINT}")
            if not isinstance(body, dict) or not isinstance(body.get("model"), str):
                raise ApiError(400, f"line {number}: body is a chat completions request, with its model")
            if body.get("stream"):
                raise ApiError(400, f"line {number}: a request in a batch is not streamed")
            if model is not None and body["model"] != model:
                raise ApiError(400, f"line {number}: every request of a batch names the same model ({model})")
            model = body["model"]
            seen.add(custom)
            pieces.append((custom, json.dumps(body, ensure_ascii=False)))
            if len(pieces) > MOST_LINES:
                raise ApiError(400, f"a batch has at most {MOST_LINES} requests")
        if not pieces:
            raise ApiError(400, "the file has no requests")
        return model, pieces

    def _own(self, caller: str, batch: str) -> None:
        try:
            self._ledger.about(caller, batch)
        except NotFound:
            raise ApiError(404, f"no batch {batch}", code="not_found") from None

    def _batch(self, caller: str, batch: str) -> dict:
        about = self._ledger.about(caller, batch)
        if about["source"] != "openai":
            raise ApiError(404, f"no batch {batch}", code="not_found")
        pieces = self._ledger.results(caller, batch)
        completed = sum(1 for p in pieces if self._fits(batch, p, about["state"], "output"))
        failed = sum(1 for p in pieces if self._fits(batch, p, about["state"], "error"))  # what its error file holds
        ended = about["ended_at"]
        status = {CANCELLED: "cancelled", EXPIRED: "expired"}.get(about["state"], "completed" if ended else "in_progress")
        lines = {"output": completed > 0, "error": failed > 0}
        said = about["metadata"] or {}
        return {"id": batch, "object": "batch", "endpoint": ENDPOINT, "errors": None, "input_file_id": said.get("input_file_id"),
                "completion_window": "24h", "status": status,
                "output_file_id": f"file-{batch}-output" if lines["output"] else None,
                "error_file_id": f"file-{batch}-error" if lines["error"] else None,
                "created_at": int(about["created_at"]), "in_progress_at": int(about["start_at"]),
                "expires_at": int(about["expires_at"]) if about["expires_at"] else None,
                "finalizing_at": int(ended) if ended and status == "completed" else None,
                "completed_at": int(ended) if ended and status == "completed" else None, "failed_at": None,
                "expired_at": int(ended) if status == "expired" else None,
                "cancelling_at": None, "cancelled_at": int(ended) if status == "cancelled" else None,
                "request_counts": {"total": len(pieces), "completed": completed, "failed": failed},
                "metadata": said.get("metadata")}

    def _fits(self, batch: str, piece: dict, state: str, kind: str) -> bool:
        line = self._line(batch, piece, state)
        return line is not None and (kind == "output") == (line["error"] is None and line["response"]["status_code"] == 200)

    def _list(self, caller: str, query: dict) -> dict:
        limit = max(1, min(int((query.get("limit") or ["20"])[0]), 100))
        after = (query.get("after") or [None])[0]
        ours = [b for b in self._ledger.batches(caller) if self._ledger.about(caller, b)["source"] == "openai"]
        if after in ours:
            ours = ours[ours.index(after) + 1:]
        page = [self._batch(caller, b) for b in ours[:limit]]
        return {"object": "list", "data": page, "first_id": page[0]["id"] if page else None,
                "last_id": page[-1]["id"] if page else None, "has_more": len(ours) > limit}
