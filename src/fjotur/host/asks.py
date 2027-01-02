"""Questions to the pool's models that outlive whoever asked them: an agent's session, or the MCP server it started.

Each ask is a job of its own, run in the host (which stays up) against the front's entry, streamed, so that cancelling
it stops the computing at once. Its record is a file per job under ``<folder>/<caller>/``: what was asked, the text so
far, and in the end the answer in the one shape ``ask_model`` and ``job_result`` give. A caller sees only its own jobs; one on
another machine of the pool is that machine's credential and its name there (``page``), so a machine that is later given the
name of one taken out finds nothing of it.
A host that starts again finds the jobs it was running and marks them ``lost``, keeping what they had written. Records
older than ``KEEP_DAYS`` are deleted when the host starts, and every hour while it runs (they hold the prompts).

How the entry is reached is handed in (``stream``): it takes the request's body and a ``stopped`` test, and yields the
entry's stream chunks as dicts; it raises ``AskFailed`` when the entry refuses.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import secrets
import threading
import time
from typing import Callable, Iterator

from ..request_log import CALLER_HEADER
from ..vouched import MEMBER, headers_for

KEEP_DAYS = 7
LOOKED_EVERY_S = 3600.0  # how often a host that runs for weeks looks for what is older
HEARTBEAT_S = 20.0
DONE = ("done", "failed", "cancelled", "lost")
ID = re.compile(r"^ask-[0-9a-f]{12}$")
CALLER = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
KINDS = ("interactive", "batch")  # as the entry takes them: entry.KINDS
DRAWN = ("top_k", "top_p", "presence_penalty", "frequency_penalty")  # how a token is drawn beyond a temperature, as the entry takes it


class AskFailed(Exception):
    """``retry_after``: for a pool too busy to take the ask ("busy"), the seconds after which to send it again, where
    the entry said (its ``Retry-After``)."""

    def __init__(self, code: str, message: str, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.code, self.retry_after = code, retry_after


Stream = Callable[..., Iterator[dict]]  # (the request, ``stopped``, and ``member``: whose it is, where it is a member's)


def _write(path: pathlib.Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.{secrets.token_hex(4)}.part")
    fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)  # the prompts are the owner's
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(part, path)


def messages_of(ask: dict) -> list[dict]:
    """The conversation an ask carries: ``messages`` (OpenAI's form) or the ``prompt`` shortcut, after ``system``."""
    if ("messages" in ask) == ("prompt" in ask):
        raise AskFailed("bad_request", "give messages or prompt, one of the two")
    if "prompt" in ask:
        if not isinstance(ask["prompt"], str) or not ask["prompt"]:
            raise AskFailed("bad_request", "prompt is the question, as text")
        messages = [{"role": "user", "content": ask["prompt"]}]
    else:
        messages = ask["messages"]
        if not isinstance(messages, list) or not messages or not all(
                isinstance(m, dict) and set(m) == {"role", "content"} and all(isinstance(m[k], str) for k in m) for m in messages):
            raise AskFailed("bad_request", "messages is a list of {role, content}, both text")
    if ask.get("system") is not None:
        if not isinstance(ask["system"], str):
            raise AskFailed("bad_request", "system is text")
        messages = [{"role": "system", "content": ask["system"]}, *messages]
    return messages


def _old(record: dict, now: float) -> bool:
    return now - record.get("created_at", now) > KEEP_DAYS * 86400


class Asks:
    def __init__(self, folder: pathlib.Path, stream: Stream, *, revision_of: Callable[[str], str | None] = lambda model: None,
                 clock: Callable[[], float] = time.time, monotonic: Callable[[], float] = time.monotonic,
                 ids: Callable[[], str] = lambda: "ask-" + secrets.token_hex(6)):
        self.folder, self._stream, self._revision_of = folder, stream, revision_of
        self._looked_at: float | None = None  # for what is old (``forget_old``)
        self._clock, self._monotonic, self._ids = clock, monotonic, ids
        self._lock = threading.Condition()
        self._stops: dict[str, threading.Event] = {}
        self._of_members: dict[str, str | None] = {}  # those, by the member each came from; None: asked on this machine
        self._out: set[str] = set()  # members taken out since this host began

    # the records

    def _path(self, caller: str, job_id: str) -> pathlib.Path:
        return self.folder / caller / f"{job_id}.json"

    def _read(self, caller: str, job_id: str) -> dict:
        if not CALLER.match(caller or ""):
            raise AskFailed("bad_request", "no caller")
        if not ID.match(job_id or ""):
            raise AskFailed("not_found", f"no ask {job_id!r}")
        try:
            return json.loads(self._path(caller, job_id).read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise AskFailed("not_found", f"no ask {job_id} of yours (asks are kept {KEEP_DAYS} days)") from None

    def _save(self, record: dict) -> None:
        path = self._path(record["caller"], record["job_id"])
        with self._lock:
            if record.get("member") in self._out:
                path.unlink(missing_ok=True)  # it was taken out meanwhile: nothing of what it asked stays (``member_gone``)
            else:
                _write(path, record)
            self._lock.notify_all()

    def recover(self) -> list[str]:
        """At the host's start: what was running is lost (what it wrote is kept); what is old is deleted."""
        lost, now = [], self._clock()
        for path in self.folder.glob("*/ask-*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if _old(record, now):
                path.unlink(missing_ok=True)
                continue
            if record.get("state") not in DONE:
                record.update(state="lost", ended_at=now, error={"code": "failed", "message": "the host started again while it ran"})
                _write(path, record)
                lost.append(record["job_id"])
        return lost

    def forget_old(self) -> int:
        """While the host runs, called as often as is convenient: what is old is deleted, but for what still runs. How
        many went."""
        now = self._clock()
        if self._looked_at is not None and now - self._looked_at < LOOKED_EVERY_S:
            return 0
        self._looked_at, gone = now, 0
        for path in self.folder.glob("*/ask-*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if record.get("state") in DONE and _old(record, now):
                path.unlink(missing_ok=True)
                gone += 1
        return gone

    # the actions

    def start(self, caller: str, ask: dict, client: str | None = None, member: str | None = None) -> dict:
        """``member``: the identity of the member it came from, as the meeting point proved it; None for one asked on
        this machine, whatever its caller is called."""
        if not CALLER.match(caller or ""):
            raise AskFailed("bad_request", "no caller")
        if member is not None and not MEMBER.match(member):
            raise AskFailed("bad_request", "not a member's identity")
        model = ask.get("model")
        if not isinstance(model, str) or not model:
            raise AskFailed("bad_request", "model is the name of a model the pool serves")
        temperature = ask.get("temperature", 0)
        max_tokens = ask.get("max_tokens")  # None: the entry says how far an answer may run, as it does for one asked of it
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature < float("inf"):
            raise AskFailed("bad_request", "temperature is a number, 0 or more")
        if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1):
            raise AskFailed("bad_request", "max_tokens is a whole number, 1 or more")
        seed = ask.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**53):
            raise AskFailed("bad_request", "seed is a whole number from 0 to below 2**53")
        thinking = ask.get("thinking")
        if thinking is not None and not isinstance(thinking, bool):
            raise AskFailed("bad_request", "thinking is true or false")
        kind = ask.get("kind", "interactive")
        if kind not in KINDS:
            raise AskFailed("bad_request", f"kind is one of {', '.join(KINDS)}")
        drawn = {key: ask[key] for key in DRAWN if key in ask}  # checked by the entry, which says why it refuses one
        unknown = set(ask) - {"model", "messages", "prompt", "system", "temperature", "max_tokens", "seed", "kind", "thinking", *DRAWN}
        if unknown:
            raise AskFailed("bad_request", f"no parameter called {', '.join(sorted(unknown))}")
        record = {"job_id": self._ids(), "caller": caller, "client": client, "state": "queued", "created_at": self._clock(),
                  **({"member": member} if member else {}),
                  "request": {"model": model, "messages": messages_of(ask), "temperature": temperature,
                              **({"max_tokens": max_tokens} if max_tokens is not None else {}),
                              **({"seed": seed} if seed is not None else {}), **({"kind": kind} if kind != "interactive" else {}),
                              **({"thinking": thinking} if thinking is not None else {}), **drawn},
                  "text": "", "thinking": "", "answer": None, "error": None}
        self._save(record)
        stop = threading.Event()
        with self._lock:
            self._stops[record["job_id"]] = stop
            if member in self._out:
                stop.set()  # taken out while its ask came in
            self._of_members[record["job_id"]] = member
        threading.Thread(target=self._run, args=(record, stop), name=record["job_id"], daemon=True).start()
        return {"job_id": record["job_id"], "state": "queued"}

    def status(self, caller: str, job_id: str, wait: float = 0.0, from_char: int | None = None,
               from_thought: int | None = None) -> dict:
        """Small: the state, how much is written, how long it waited; waits up to ``wait`` seconds for the state to change
        (or, with ``from_char``, for text past that point; with ``from_thought``, for thinking past that point). With
        either, also what was written from there: the answer's text, and the thinking written before it."""
        record = self._read(caller, job_id)
        state, end = record["state"], self._monotonic() + max(0.0, min(wait, 60.0))
        grown = lambda r: ((from_char is not None and len(r["text"]) > from_char)  # noqa: E731
                           or (from_thought is not None and len(r.get("thinking", "")) > from_thought))
        while record["state"] == state and state not in DONE and not grown(record) and self._monotonic() < end:
            with self._lock:
                self._lock.wait(min(1.0, max(0.0, end - self._monotonic())))
            record = self._read(caller, job_id)
        thought = record.get("thinking", "")
        return {"job_id": job_id, "state": record["state"], "chars": len(record["text"]), "thinking_chars": len(thought),
                "created_at": record["created_at"], "error": record.get("error"),
                **({"written_tokens": record["written_tokens"]} if "written_tokens" in record else {}),
                **({"text": record["text"][from_char:]} if from_char is not None else {}),
                **({"thinking": thought[from_thought:]} if from_thought is not None else {})}

    def result(self, caller: str, job_id: str) -> dict:
        record = self._read(caller, job_id)
        if record["state"] not in DONE:
            raise AskFailed("not_finished", f"{job_id} is {record['state']}")
        if record["answer"] is None:  # failed or lost before any answer: what it wrote, and why
            error = record.get("error") or {}
            raise AskFailed(error.get("code", "failed"), error.get("message", f"{job_id} ended {record['state']}"),
                            error.get("retry_after"))
        return record["answer"]

    def member_gone(self, member: str) -> int:
        """Stop what still waits or runs for a member taken out of the pool, and whatever of its still comes in, and delete
        the records of all it asked: they hold its questions and the answers."""
        with self._lock:
            self._out.add(member)
            stops = [self._stops[job] for job, whose in self._of_members.items() if whose == member and job in self._stops]
            for path in self.folder.glob(f"{member.partition(':')[2]}.*/ask-*.json"):
                path.unlink(missing_ok=True)
            self._lock.notify_all()
        for stop in stops:
            stop.set()
        return len(stops)

    def cancel(self, caller: str, job_id: str) -> dict:
        record = self._read(caller, job_id)
        with self._lock:
            stop = self._stops.get(job_id)
        if stop is not None:
            stop.set()
        if record["state"] in ("queued",) and stop is None:  # nothing runs it: cancelled here
            record.update(state="cancelled", ended_at=self._clock())
            self._save(record)
        return self.status(caller, job_id, wait=5.0 if stop is not None else 0.0)

    def list(self, caller: str, state: str | None = None) -> list[dict]:
        if not CALLER.match(caller or ""):
            raise AskFailed("bad_request", "no caller")
        found = []
        for path in (self.folder / caller).glob("ask-*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if state is None or record["state"] == state:
                found.append({"job_id": record["job_id"], "state": record["state"], "created_at": record["created_at"],
                              "model": record["request"]["model"]})
        return sorted(found, key=lambda r: r["created_at"], reverse=True)

    # running one

    def _run(self, record: dict, stop: threading.Event) -> None:
        request, began = record["request"], self._monotonic()
        record.update(state="running", started_at=self._clock(), heartbeat_at=self._clock())
        self._save(record)
        last = {}
        first_token = None
        saved = self._monotonic()
        try:
            body = {"model": request["model"], "messages": request["messages"], "temperature": request["temperature"],
                    "stream": True, **({"max_tokens": request["max_tokens"]} if "max_tokens" in request else {}),
                    **({"seed": request["seed"]} if "seed" in request else {}),
                    **({"kind": request["kind"]} if "kind" in request else {}),
                    **({"chat_template_kwargs": {"enable_thinking": request["thinking"]}} if "thinking" in request else {}),
                    **{key: request[key] for key in DRAWN if key in request}}
            member = record.get("member")
            for chunk in () if stop.is_set() else self._stream(body, stop.is_set, **({"member": member} if member else {})):
                if stop.is_set():
                    break
                if "error" in chunk and chunk.get("interrupted"):  # cut short: what was written is kept, with why
                    last = {**last, **{k: v for k, v in chunk.items() if k != "error"}, "finish_reason": "interrupted"}
                    break
                if "error" in chunk:
                    raise AskFailed("failed", (chunk["error"] or {}).get("message", "the entry ended the answer with an error"))
                delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                piece, thought = delta.get("content"), delta.get("reasoning_content")
                if (piece or thought) and first_token is None:  # thinking is written too: the first token may be one
                    first_token = self._monotonic() - began
                if thought:
                    record["thinking"] = record.get("thinking", "") + thought
                if chunk.get("written_tokens") is not None:  # tokens written so far, the thinking among them
                    record["written_tokens"] = chunk["written_tokens"]
                if piece:
                    record["text"] += piece
                last = {**last, **{k: v for k, v in chunk.items() if k != "choices"},
                        "finish_reason": (chunk.get("choices") or [{}])[0].get("finish_reason") or last.get("finish_reason")}
                if self._monotonic() - saved > 1.0:  # the text so far, and a heartbeat, now and then
                    record["heartbeat_at"] = self._clock()
                    self._save(record)
                    saved = self._monotonic()
        except AskFailed as e:
            record.update(state="failed", ended_at=self._clock(), error={
                "code": e.code, "message": str(e), **({"retry_after": e.retry_after} if e.retry_after is not None else {})})
            self._save(record)
            return
        except Exception as e:  # noqa: BLE001 - the entry could not be reached, or broke off: said
            record.update(state="failed", ended_at=self._clock(), error={"code": "failed", "message": f"{type(e).__name__}: {e}"})
            self._save(record)
            return
        finally:
            with self._lock:
                self._stops.pop(record["job_id"], None)
                self._of_members.pop(record["job_id"], None)
        total = self._monotonic() - began
        record.update(state="cancelled" if stop.is_set() else "done", ended_at=self._clock(),
                      answer=self._answer(record, last, first_token, total, cancelled=stop.is_set()))
        self._save(record)

    def _answer(self, record: dict, last: dict, first_token: float | None, total: float, cancelled: bool) -> dict:
        request = record["request"]
        usage = last.get("usage") or {}
        out = usage.get("completion_tokens")
        writing = total - (first_token or 0.0)
        # A model that had to be loaded first: that wait is said apart, and the first token counted from when it was ready.
        load_ms = (last.get("served_by") or {}).get("load_ms")
        if load_ms and first_token is not None:
            first_token = max(0.0, first_token - load_ms / 1000)
        sampling = last.get("sampling")  # only when the temperature asked was not the one used (a device that does not sample)
        used = sampling["temperature_used"] if sampling else request["temperature"]
        seed = last.get("seed")  # the one tokens were drawn by: asked, or made by the entry; none when nothing was drawn
        warnings = []
        if sampling:
            warnings.append(f"temperature {sampling.get('temperature_asked')} was asked; {sampling.get('temperature_used')} was used")
        finish = "cancelled" if cancelled else last.get("finish_reason")
        most = request.get("max_tokens")  # None: none was asked for, and the context's end is the only one there is
        at_the_end = most is None or (out is not None and out < most)
        if finish == "length" and record.get("thinking") and not record["text"]:
            warnings.append("the model was still thinking when it stopped: nothing of the answer was written; ask with "
                            + ("" if at_the_end else "a larger max_tokens, or with ") + "thinking false")
        if finish == "length":
            if at_the_end:  # the entry cut it where the model's context ends
                warnings.append(f"the answer stopped where the model's context ends ({usage.get('prompt_tokens')} prompt tokens "
                                f"and {out} written)" + ("" if most is None else f", before max_tokens ({most})"))
            else:
                warnings.append(f"the answer stopped at max_tokens ({most})")
        interrupted = last.get("interrupted")
        if interrupted:
            warnings.append("the answer was cut short: " + interrupted.get("why", ""))
        return {
            "text": record["text"],
            **({"thinking": record["thinking"]} if record.get("thinking") else {}),
            "model": request["model"],
            "model_revision": self._revision_of(request["model"]),
            "finish_reason": finish,
            "temperature": used,
            "seed": seed,
            "sampling": sampling,
            # the same answer again on any device of the pool (whole-number engines): the best tokens, or drawn by a seed
            "deterministic": used == 0 or seed is not None,
            "served_by": last.get("served_by"),
            "metrics": {"queue_ms": None, "load_ms": load_ms,
                        "first_token_ms": round(first_token * 1000) if first_token is not None else None,
                        "total_ms": round(total * 1000),
                        "input_tokens": usage.get("prompt_tokens"), "output_tokens": out,
                        "tokens_per_second": round(out / writing, 1) if out and writing > 0 else None},
            "interrupted": interrupted,
            "warnings": warnings,
        }


def entry_stream(port: int, key: Callable[[], str], timeout: float = 900.0, vouches: bytes = b"") -> Stream:
    """The front's entry on this machine, streamed: each ``data:`` line as a dict, until ``[DONE]``. ``vouches``: the
    secret by which the front knows this host, for naming the member an ask is for (``vouched``). A refusal before
    the stream begins is ``AskFailed`` with the entry's own words; closing the connection stops the job there."""
    import http.client

    def stream(body: dict, stopped: Callable[[], bool], member: str = "") -> Iterator[dict]:
        link = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            link.request("POST", "/v1/chat/completions", json.dumps(body).encode(),
                         {"Authorization": f"Bearer {key()}", CALLER_HEADER: "asks", "Content-Type": "application/json",
                          **(headers_for(vouches, member) if member else {})})
            answer = link.getresponse()
            if answer.status != 200:
                said = json.loads(answer.read() or b"{}")
                message = (said.get("error") or {}).get("message", f"the entry answered {answer.status}")
                after = answer.getheader("Retry-After")
                raise AskFailed("busy" if answer.status == 503 else "failed", message,
                                int(after) if after and after.isdigit() else None)
            buffer = b""
            while not stopped():
                chunk = answer.read1(65536) if hasattr(answer, "read1") else answer.read(65536)
                if not chunk:
                    return
                buffer += chunk
                while b"\n\n" in buffer:
                    event, buffer = buffer.split(b"\n\n", 1)
                    for line in event.split(b"\n"):
                        if line.startswith(b"data: "):
                            data = line[6:].strip()
                            if data == b"[DONE]":
                                return
                            yield json.loads(data)
        finally:
            link.close()  # stops the job at the front, if it was still writing

    return stream


class RemoteAsks:
    """The asks of a machine that is not the driver: each handed over the meeting point to the driver's host, under
    this machine's name and the caller here (``members.relay_asks``); the same methods as ``Asks``."""

    def __init__(self, relay: Callable[[str, str, str, dict | None], tuple[int, dict]]):
        self._relay = relay

    def _call(self, caller: str, method: str, path: str, body=None):
        local = caller.replace(".", "-")[:40] or "owner"  # the driver prefixes this machine's name
        try:
            status, answer = self._relay(local, method, path, body)
        except (OSError, ValueError) as e:
            raise AskFailed("driver_unreachable", f"the pool's driver could not be reached: {e}") from e
        if status >= 400:
            raise AskFailed(answer.get("code", "failed"), answer.get("error", f"the driver answered {status}"),
                            answer.get("retry_after"))
        return answer

    def start(self, caller: str, ask: dict, client: str | None = None) -> dict:
        return self._call(caller, "POST", "/api/asks", ask)

    def status(self, caller: str, job_id: str, wait: float = 0.0, from_char: int | None = None,
               from_thought: int | None = None) -> dict:
        query = (f"?wait={max(0.0, min(wait, 60.0)):g}" + (f"&from_char={int(from_char)}" if from_char is not None else "")
                 + (f"&from_thought={int(from_thought)}" if from_thought is not None else ""))
        return self._call(caller, "GET", f"/api/asks/{job_id}{query}")

    def result(self, caller: str, job_id: str) -> dict:
        return self._call(caller, "GET", f"/api/asks/{job_id}/result")

    def cancel(self, caller: str, job_id: str) -> dict:
        return self._call(caller, "DELETE", f"/api/asks/{job_id}")

    def list(self, caller: str, state: str | None = None) -> list[dict]:
        return self._call(caller, "GET", "/api/asks" + (f"?state={state}" if state else "")).get("jobs", [])
