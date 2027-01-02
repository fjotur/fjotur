"""The pool for agents: an MCP server over standard input and output (docs/mcp.md).

    python -m fjotur.mcp [--caller-from brunna] [--settings HOST.toml]

It speaks only to this machine's host, by the host's local interface (the page's), with the token the host keeps
beside its settings (``secrets/page-token.json``, read again for every call, so a host started again needs nothing
here); command jobs it hands to the job service's desk, as the command line does. Nothing it answers holds a key, an
invite or a path of this machine's settings.

Who calls is decided where it is started, never by a parameter: started by brunna (``--caller-from brunna``) the caller
is ``BRUNNA_CALLER``, and without it nothing is done in no one's name; started by the machine's owner (no flag) the
caller is the owner, and the name the client gives (``clientInfo``) is only recorded.

Which host: ``--settings``, else ``FJOTUR_SETTINGS``, else ``mcp.local.toml`` where it runs (``settings = "<the host's
settings file>"``, kept out of version control: that is how brunna, which starts it in the project's workspace, finds
the running host), else where ``fjotur install`` noted the settings. Started by brunna, the first two or the third must say;
nothing is guessed.

Every call runs on a thread of its own, so a long ``ask_model`` holds up neither ``job_status`` nor ``ping``; standard
output carries the protocol only. A refusal is a tool result marked as an error whose text is JSON: the message, a
fixed ``code``, a ``next`` step and, where there are some, the valid choices. Told to drain
(``notifications/brunna/drain``), it takes no new call and ends once the calls it has are answered.
"""

from __future__ import annotations

import http.client
import json
import os
import pathlib
import sys
import threading
import time
import tomllib
from typing import Callable

PROTOCOL = "2025-06-18"


def _version() -> str:
    from .app import VERSION

    return VERSION
ASK_ID_PREFIX = "ask-"
MOST_TIMEOUT_S = 800
WAIT_STEP_S = 60


class ToolFailed(Exception):
    def __init__(self, code: str, message: str, next_step: str = "", **more) -> None:
        super().__init__(message)
        self.code, self.next_step, self.more = code, next_step, more

    def body(self) -> dict:
        return {"error": str(self), "code": self.code, **({"next": self.next_step} if self.next_step else {}), **self.more}


NEXT = {  # a next step for each code the host may answer with, where it said none
    "not_driver": "ask on the pool's driver, or wait for this machine's update that asks through the driver",
    "not_allowed": "this machine's role in the pool does not allow it; nothing to retry",
    "driver_unreachable": "check that this machine is on the pool's network (Tailscale) and that the driver is up, then call again",
    "busy": "the pool cannot take it right now (no device, or all held by their owners): call again in a while",
    "not_found": "check the job_id with list_jobs",
    "not_finished": "call job_status with wait_seconds, then job_result",
    "retired": "use the model named in instead",
    "unknown_model": "call list_models and use one of its names",
    "bad_request": "fix the arguments as the error says",
    "failed": "call again; if it keeps failing, `fjotur status` on this machine says what the host is doing",
}


# -- which host, and speaking to it -------------------------------------------------------------------------------


def settings_of(given: str | None, environ, cwd: pathlib.Path, by_brunna: bool) -> pathlib.Path:
    if given:
        return pathlib.Path(given).expanduser().resolve()
    if environ.get("FJOTUR_SETTINGS"):
        return pathlib.Path(environ["FJOTUR_SETTINGS"]).expanduser().resolve()
    local = cwd / "mcp.local.toml"
    if local.exists():
        return pathlib.Path(tomllib.loads(local.read_text(encoding="utf-8-sig"))["settings"]).expanduser().resolve()
    if by_brunna:
        raise LookupError(f"which host? put `settings = \"<the host's settings file>\"` in {local} (kept out of version control), "
                          "or pass --settings: started by brunna, nothing is guessed")
    import platform

    from .app import settings_folder, settings_path

    return settings_path(None, environ, settings_folder(platform.system(), environ, pathlib.Path.home()))


class Host:
    """This machine's host, by its local interface: each call reads the token the host keeps beside its settings."""

    def __init__(self, settings: pathlib.Path, caller: str, client: Callable[[], str | None], timeout: float = 90.0):
        self.settings, self.caller, self.client, self.timeout = settings, caller, client, timeout

    def _token(self) -> tuple[int, str]:
        path = self.settings.parent / "secrets" / "page-token.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise ToolFailed("failed", "this machine's host is not running, or is older than this server (it keeps no page token)",
                             "start the host (`fjotur install`), or update it") from None
        return int(data["port"]), data["token"]

    def call(self, method: str, path: str, body: dict | None = None, timeout: float | None = None):
        port, token = self._token()
        link = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout or self.timeout)
        headers = {"Host": f"127.0.0.1:{port}", "X-Fjotur-Token": token, "X-Fjotur-Caller": self.caller,
                   "Content-Type": "application/json"}
        if self.client():
            headers["X-Fjotur-Client"] = self.client()
        try:
            link.request(method, path, None if body is None else json.dumps(body).encode(), headers)
            answer = link.getresponse()
            data = json.loads(answer.read() or b"{}")
        except (OSError, ValueError) as e:
            raise ToolFailed("failed", f"this machine's host did not answer: {e}", "check that the host runs (`fjotur status`), then call again") from e
        finally:
            link.close()
        if answer.status >= 400:
            code = data.get("code", "failed")
            if code == "not_found" and str(data.get("error", "")).startswith("nothing at"):  # a route this host lacks
                raise ToolFailed("failed", "this machine's host is older than this server", "update this machine's host, then call again")
            more = {k: v for k, v in data.items() if k not in ("error", "code", "next")}
            raise ToolFailed(code, data.get("error", f"the host answered {answer.status}"), data.get("next") or NEXT.get(code, ""), **more)
        return data


# -- shaping what the host keeps into what an agent is given ------------------------------------------------------


def pool_view(status: dict, pool: dict | None) -> dict:
    """The pool for an agent: who is here and in what state, why one is held (a code), what each lends, and where
    each model's layers are (counted from 1, both ends included). No paths, no sentences of the host's own."""
    machines = {}
    devices_here = set((pool or {}).get("devices") or {})
    reports = dict((pool or {}).get("machines") or {})
    reports.setdefault(status.get("machine"), {"units": {name: {"state": p.get("state"), "memory_bytes": (status.get("lent") or {}).get(name, {}).get("memory_bytes")}
                                                           for name, p in (status.get("processes") or {}).items() if name in (status.get("lent") or {})},
                                                 "paused": status.get("paused"), "held_for": (status.get("yielding") or {}).get("for")})
    for name, report in reports.items():
        held_for = report.get("held_for")
        units = report.get("units") or {}
        here = any(unit in devices_here for unit in units) or name == status.get("machine")
        state = ("paused" if report.get("paused") or held_for == "pause" else "yielded" if held_for else
                 "online" if here else "offline")
        machines[name] = {"state": state, "held_for": held_for,
                          "units": {unit: {"state": u.get("state"), "memory_bytes": u.get("memory_bytes")} for unit, u in units.items()}}
    models = {name: {"layers": m.get("layers") or [], "helpers": m.get("helpers") or [], "seats": m.get("seats"),
                     "served": bool(m.get("layers"))}
              for name, m in ((pool or {}).get("models") or {}).items()}
    return {"machine": status.get("machine"), "role": status.get("role"), "driver": (pool or {}).get("driver") or (pool or {}).get("via"),
            "age_s": (pool or {}).get("age_s"), "stale": bool((pool or {}).get("stale")), "machines": machines, "models": models}


def models_view(catalog: dict, pool: dict | None) -> list[dict]:
    served = (pool or {}).get("models") or {}
    found = []
    for name, entry in sorted((catalog.get("models") or {}).items()):
        whole = entry.get("whole") or {}
        model = served.get(name)
        if entry.get("retired") and not model:
            continue  # not one to be asked for: only the pool that serves it goes on
        state = "ready" if model and model.get("layers") else "downloaded" if model else "not_downloaded"
        found.append({"name": name, "revision": (whole.get("sha256") or "")[:12] or None, "bytes": whole.get("size"),
                      "layers": entry.get("layers"), "state": state,
                      "why_not": None if state == "ready" else (model or {}).get("why_not") or ("the pool does not serve it" if not model else None)})
    return found


# -- the tools ------------------------------------------------------------------------------------------------------


ASK_WRITES = 1024  # tokens an ask may write where the assistant names no number: it waits for the answer, which is to end
ASK_PROPERTIES = {
    "model": {"type": "string", "description": "a name from list_models"},
    "prompt": {"type": "string", "description": "one question (or give messages)"},
    "messages": {"type": "array", "description": "the conversation, OpenAI's form: [{role, content}] (or give prompt)"},
    "system": {"type": "string"},
    "temperature": {"type": "number", "description": "0 (the default) takes the best-scoring token; above 0 tokens are drawn by a seed, the same on every machine"},
    "seed": {"type": "integer", "description": "the seed tokens are drawn by (temperature above 0); left out, one is made and given back"},
    "max_tokens": {"type": "integer", "description": f"default {ASK_WRITES}; a model that thinks first spends part of it thinking"},
    "thinking": {"type": "boolean", "description": "for a model that may think before it answers: whether it does (left out: "
                                                   "the model's own way); its thinking comes back apart, as thinking"},
    "top_k": {"type": "integer", "description": "draw only among the best so many tokens (with a temperature above 0)"},
    "top_p": {"type": "number", "description": "draw only among the tokens that carry this share of the chance, above 0 and 1 at most (with a temperature above 0)"},
    "presence_penalty": {"type": "number", "description": "-2 to 2: taken off a token's score once it is in this answer"},
    "frequency_penalty": {"type": "number", "description": "-2 to 2: taken off a token's score for each time it is in this answer"},
    "kind": {"type": "string", "enum": ["interactive", "batch"],
             "description": "interactive (the default): answered no later than the fastest machine alone would. batch: one of "
                            "many that are held to their average, so a machine that holds the whole model may write it by "
                            "itself while the others wait in line; give it to every question of a batch started with start_job"},
}
ANSWER = ("the answer: {text, thinking (what a model that thinks first wrote before the answer), model, model_revision, finish_reason, temperature and seed (what was used), sampling (only when the "
          "temperature asked was not used), deterministic, "
          "served_by {layers [{device, first, last}], helpers, by_helper, carries}, metrics {queue_ms, first_token_ms, total_ms, "
          "input_tokens, output_tokens, tokens_per_second}, interrupted (not an error: what was written, and why it stopped), warnings}")

TOOLS = [
    {"name": "get_pool", "description": "Returns the pool as it stands: this machine and its role, the driver, how old the view is "
     "(age_s, stale), every machine's state (online, paused, yielded, offline) with why it is held (pause, full_screen, on_battery, input) "
     "and what each unit lends, and every model's layers by device (counted from 1, both ends included). Read only.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "list_models", "description": "Returns the models that can be asked: name, revision, bytes, layers, state (ready, downloaded, "
     "not_downloaded) and why one is not ready. Read only.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "ask_model", "description": f"Returns {ANSWER}. Asks one model and waits for its answer. To ask several at once, or for "
     "an answer that may take long, use start_job with ask instead.",
     "inputSchema": {"type": "object", "properties": {**ASK_PROPERTIES, "timeout_seconds": {"type": "integer", "description": "default 300, at most 800"}},
                     "required": ["model"]}},
    {"name": "start_job", "description": "Returns {job_id, state} at once. Starts an ask (the same as ask_model's arguments) or a command "
     "job (docs/job-contract.md), one of the two; then job_status and job_result. A command job is taken only from a project its owner let in, not as the owner. Use it to ask several questions at once.",
     "inputSchema": {"type": "object", "properties": {"ask": {"type": "object", "properties": ASK_PROPERTIES},
                                                       "command": {"description": "a command job as JSON: an object, or a list of them"}}}},
    {"name": "job_status", "description": "Returns a job's state (queued, running, done, failed, cancelled, lost) and how far it is; "
     "waits up to wait_seconds (at most 60) for the state to change. For a command job, also the jobs of a group by its name.",
     "inputSchema": {"type": "object", "properties": {"job_id": {"type": "string"}, "wait_seconds": {"type": "number"},
                                                       "which": {"type": "string", "description": "for a command job, in place of job_id: the key it was handed in with, or the name of its group or batch for all of their jobs"},
                                                       "full": {"type": "boolean", "description": "for a command job: its environment's whole package list too (left out by default)"}}}},
    {"name": "job_result", "description": f"Returns, for an ask, {ANSWER} (a long text in parts with from_char and max_chars); for a "
     "command job, its record, where each output's path is on this machine (it is read there, not moved), and with output that "
     "output's bytes (base64) for outputs marked return.",
     "inputSchema": {"type": "object", "properties": {"job_id": {"type": "string"}, "from_char": {"type": "integer"}, "max_chars": {"type": "integer"},
                                                       "key": {"type": "string", "description": "for a command job, in place of job_id: the key it was handed in with"}, "output": {"type": "string", "description": "the name of one of the job's outputs marked return, to get its bytes"}}}},
    {"name": "cancel_job", "description": "Returns the job's state after cancelling it. What an ask wrote is kept.",
     "inputSchema": {"type": "object", "properties": {"job_id": {"type": "string"}, "key": {"type": "string", "description": "for a command job, in place of job_id: the key it was handed in with"}}}},
    {"name": "list_jobs", "description": "Returns this caller's jobs, the newest first: job_id, state, kind (ask or command).",
     "inputSchema": {"type": "object", "properties": {"state": {"type": "string"}}}},
    {"name": "job_format", "description": "Returns how a command job is written: every field (inputs, outputs, environment, "
     "resources, requires), the states a job goes through and the record job_result gives (the job contract, in Traditional "
     "Chinese). Read only.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "job_room", "description": "Returns how much memory command jobs may have on this machine: now_gib (a job "
     "starting now, beside those running), usual_gib (with none running, the median of the last day) and most_gib (with "
     "nothing else running on it); with memory_gib, how many jobs asking that many fit at once in each. Read only.",
     "inputSchema": {"type": "object", "properties": {"memory_gib": {"type": "number"}}}},
    {"name": "hash_path", "description": "Returns the sha256 to give for a command job's input by path: a file's, or a "
     "folder's (the sha256 of one line per file, '<relative path>\\0<its sha256>\\n', in path order), its bytes, and with files "
     "each file's relative path and sha256. Reads the path on the machine this server runs on, where the job would read it. Read only.",
     "inputSchema": {"type": "object", "properties": {"path": {"type": "string", "description": "absolute"},
                                                       "files": {"type": "boolean"}}, "required": ["path"]}},
    {"name": "submit_job", "description": "Hands in one command job, or a list of them, and returns each one's state at once: the same as start_job with command, under the name some callers already use.",
     "inputSchema": {"type": "object", "properties": {"job": {"description": "the job as JSON: an object, or a list of objects"}}, "required": ["job"]}},
]


class Tools:
    def __init__(self, host: Host, desk, caller: str, clock: Callable[[], float] = time.monotonic):
        self.host, self.desk, self.caller, self.clock = host, desk, caller, clock

    def _desk(self, call):
        from .job.spec import Refused

        try:
            return call()
        except Refused as e:
            code = {"refused": "bad_request"}.get(e.reason, e.reason)
            raise ToolFailed(code if code in NEXT else "bad_request", e.detail, NEXT.get(code, NEXT["bad_request"]), reason=e.reason) from e

    def _id(self, arguments: dict, *older: str) -> str:
        for key in ("job_id", *older):
            if arguments.get(key):
                return str(arguments[key])
        raise ToolFailed("bad_request", "which job? give job_id", "call list_jobs to see your jobs")

    def get_pool(self, arguments: dict) -> dict:
        status = self.host.call("GET", "/api/status")
        try:
            pool = self.host.call("GET", "/api/pool")
        except ToolFailed as e:
            if e.code != "driver_unreachable":
                raise
            pool = None
        return pool_view(status, pool)

    def list_models(self, arguments: dict) -> dict:
        catalog = self.host.call("GET", "/api/catalog")
        try:
            pool = self.host.call("GET", "/api/pool")
        except ToolFailed:
            pool = None
        return {"models": models_view(catalog, pool)}

    def _ask(self, arguments: dict) -> dict:
        asked = {k: v for k, v in arguments.items() if k in ASK_PROPERTIES}
        return asked if asked.get("max_tokens") is not None else {**asked, "max_tokens": ASK_WRITES}

    def ask_model(self, arguments: dict) -> dict:
        timeout = arguments.get("timeout_seconds", 300)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= MOST_TIMEOUT_S:
            raise ToolFailed("bad_request", f"timeout_seconds is more than 0 and at most {MOST_TIMEOUT_S}", "give a timeout of 800 seconds or less, or use start_job")
        job = self.host.call("POST", "/api/asks", self._ask(arguments))["job_id"]
        end = self.clock() + timeout
        while True:
            left = end - self.clock()
            state = self.host.call("GET", f"/api/asks/{job}?wait={max(0, min(WAIT_STEP_S, left)):.0f}", timeout=WAIT_STEP_S + 30)["state"]
            if state in ("done", "failed", "cancelled", "lost"):
                return self.host.call("GET", f"/api/asks/{job}/result")
            if self.clock() >= end:
                raise ToolFailed("timeout", f"no answer within {timeout:g} s; the ask goes on as {job}",
                                 f"call job_result with job_id {job} later, or use start_job for long or many asks", job_id=job)

    def start_job(self, arguments: dict):
        if ("ask" in arguments) == ("command" in arguments):
            raise ToolFailed("bad_request", "give ask or command, one of the two", "start_job with ask: {model, prompt}, or with command: a job")
        if "ask" in arguments:
            if not isinstance(arguments["ask"], dict):
                raise ToolFailed("bad_request", "ask is an object: {model, prompt or messages, ...}")
            return self.host.call("POST", "/api/asks", self._ask(arguments["ask"]))
        return self.submit_job({"job": arguments["command"]})

    def submit_job(self, arguments: dict):
        from .job.callers import NOT_BY_AN_ASSISTANT, assistant_may_hand_in

        if not assistant_may_hand_in(self.caller):
            raise ToolFailed("refused", NOT_BY_AN_ASSISTANT, "give the owner the command to run")
        job = arguments.get("job")
        if isinstance(job, str):
            try:
                job = json.loads(job)
            except ValueError as e:
                raise ToolFailed("bad_request", f"the job is not JSON: {e}") from e
        for each in job if isinstance(job, list) else [job]:
            key = str((each or {}).get("key", "")) if isinstance(each, dict) else ""
            if key.startswith(ASK_ID_PREFIX):  # an ask's ids begin so: a command job's key may not
                raise ToolFailed("bad_request", f"a command job's key may not begin with {ASK_ID_PREFIX!r}", "choose another key")
        return self._desk(lambda: [self.desk.submit(self.caller, j) for j in job] if isinstance(job, list) else self.desk.submit(self.caller, job))

    def job_status(self, arguments: dict):
        which = self._id(arguments, "which")
        if which.startswith(ASK_ID_PREFIX):
            wait = arguments.get("wait_seconds", 0) or 0
            return self.host.call("GET", f"/api/asks/{which}?wait={max(0.0, min(float(wait), 60.0)):g}", timeout=90)
        return self._desk(lambda: self.desk.status(self.caller, which, bool(arguments.get("full"))))

    def job_result(self, arguments: dict):
        which = self._id(arguments, "key")
        if which.startswith(ASK_ID_PREFIX):
            answer = self.host.call("GET", f"/api/asks/{which}/result")
            begin = int(arguments.get("from_char") or 0)
            most = arguments.get("max_chars")
            text = answer.get("text") or ""
            part = text[begin:] if most is None else text[begin:begin + int(most)]
            return {**answer, "text": part, "from_char": begin, "total_chars": len(text)}
        if arguments.get("output"):
            import base64

            from .job.execute import packed

            path = self._desk(lambda: self.desk.output(self.caller, which, str(arguments["output"])))
            return {"output": arguments["output"], "directory": path.is_dir(), "base64": base64.b64encode(packed(path)).decode()}
        return self._desk(lambda: self.desk.result(self.caller, which))

    def cancel_job(self, arguments: dict):
        which = self._id(arguments, "key")
        if which.startswith(ASK_ID_PREFIX):
            return self.host.call("DELETE", f"/api/asks/{which}")
        return self._desk(lambda: self.desk.cancel(self.caller, which))

    def list_jobs(self, arguments: dict) -> dict:
        state = arguments.get("state")
        jobs = []
        try:
            asks = self.host.call("GET", "/api/asks" + (f"?state={state}" if state else ""))["jobs"]
            jobs += [{"job_id": a["job_id"], "state": a["state"], "kind": "ask", "created_at": a["created_at"], "model": a.get("model")} for a in asks]
        except ToolFailed as e:
            if e.code not in ("not_driver", "not_allowed"):
                raise
        for found in self.desk.listed(self.caller) if hasattr(self.desk, "listed") else []:
            if state is None or found.get("state") == state:
                jobs.append({**found, "kind": "command"})
        return {"jobs": sorted(jobs, key=lambda j: j.get("created_at") or 0, reverse=True)}

    def job_room(self, arguments: dict):
        given = arguments.get("memory_gib")
        return self._desk(lambda: self.desk.room(None if given is None else float(given)))

    def hash_path(self, arguments: dict):
        from .job.spec import hash_of

        return self._desk(lambda: hash_of(str(arguments.get("path", "")), files=bool(arguments.get("files"))))

    def job_format(self, arguments: dict):
        from .job.spec import format_text

        return {"format": format_text()}

    def call(self, name: str, arguments: dict):
        if name not in {tool["name"] for tool in TOOLS}:
            raise ToolFailed("bad_request", f"no tool {name!r}", "one of: " + ", ".join(tool["name"] for tool in TOOLS))
        return getattr(self, name)(arguments)


# -- the protocol ---------------------------------------------------------------------------------------------------


class Server:
    def __init__(self, tools: Tools | None, out, refusal: str | None = None, on_client: Callable[[str], None] = lambda name: None):
        self.tools, self.out, self.refusal, self.on_client = tools, out, refusal, on_client
        self._write = threading.Lock()
        self._busy = 0
        self._idle = threading.Condition()
        self.draining = False

    def send(self, message: dict) -> None:
        with self._write:
            self.out.write(json.dumps(message, ensure_ascii=False, default=str) + "\n")
            self.out.flush()

    def _tool(self, ident, params: dict) -> None:
        try:
            if self.refusal:
                raise ToolFailed("not_allowed" if "caller" in self.refusal else "failed", self.refusal,
                                 "call through brunna, which names the caller" if "caller" in self.refusal
                                 else "the machine's owner sets where its host is (mcp.local.toml), then calls again")
            if self.draining:
                raise ToolFailed("busy", "this server is being replaced by a newer one", "call again: the newer server answers")
            text, error = json.dumps(self.tools.call(params.get("name"), params.get("arguments") or {}), ensure_ascii=False, default=str), False
        except ToolFailed as e:
            text, error = json.dumps(e.body(), ensure_ascii=False, default=str), True
        except Exception as e:  # noqa: BLE001 - said to the agent, and the server goes on
            text, error = json.dumps({"error": f"{type(e).__name__}: {e}", "code": "failed", "next": NEXT["failed"]}), True
        self.send({"jsonrpc": "2.0", "id": ident, "result": {"content": [{"type": "text", "text": text}], "isError": error}})
        with self._idle:
            self._busy -= 1
            self._idle.notify_all()

    def handle(self, request: dict) -> bool:
        """One message; False when the server is to end (drained)."""
        method, ident = request.get("method"), request.get("id")
        if method == "notifications/brunna/drain":
            self.draining = True
            return False
        if ident is None:
            return True  # another notification: nothing is answered
        if method == "initialize":
            client = ((request.get("params") or {}).get("clientInfo") or {}).get("name")
            if client:
                self.on_client(str(client))
            self.send({"jsonrpc": "2.0", "id": ident, "result": {
                "protocolVersion": (request.get("params") or {}).get("protocolVersion", PROTOCOL), "capabilities": {"tools": {}},
                "serverInfo": {"name": "fjotur", "version": _version()}}})
        elif method == "ping":
            self.send({"jsonrpc": "2.0", "id": ident, "result": {}})
        elif method == "tools/list":
            self.send({"jsonrpc": "2.0", "id": ident, "result": {"tools": TOOLS}})
        elif method == "tools/call":
            with self._idle:
                self._busy += 1
            threading.Thread(target=self._tool, args=(ident, request.get("params") or {}), daemon=True).start()
        else:
            self.send({"jsonrpc": "2.0", "id": ident, "error": {"code": -32601, "message": f"no method {method}"}})
        return True

    def serve(self, lines) -> None:
        for line in lines:
            if not line.strip():
                continue
            try:
                going = self.handle(json.loads(line))
            except ValueError as e:
                self.send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(e)}})
                continue
            if not going:
                break
        with self._idle:  # what was asked is answered before the server ends
            while self._busy:
                self._idle.wait(1.0)


def main(argv=None, lines=None, out=None, environ=os.environ, cwd: pathlib.Path | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description="The pool for agents, as MCP tools over standard input and output.")
    parser.add_argument("--caller-from", choices=["brunna", "local"], default="local")
    parser.add_argument("--settings", default=None)
    args = parser.parse_args(argv)
    protocol_out = out or sys.stdout
    sys.stdout = sys.stderr  # whatever else prints goes to the log, never into the protocol
    from .job.__main__ import folder_from
    from .job.callers import WAYS
    from .job.store import Desk, Folder

    caller = WAYS[args.caller_from](environ)
    by_brunna = args.caller_from == "brunna"
    refusal = None if caller else "the caller is not known (brunna named none): nothing is done in no one's name"
    client: list[str | None] = [None]
    tools = None
    if caller:
        try:
            settings = settings_of(args.settings, environ, cwd or pathlib.Path.cwd(), by_brunna)
        except LookupError as e:  # it still answers, and every call says what is missing
            refusal, settings = str(e), None
            print(f"fjotur MCP: {e}", file=sys.stderr)
        if settings is not None:
            desk = Desk(Folder(folder_from(None, cwd or pathlib.Path.cwd(), settings)))
            tools = Tools(Host(settings, caller, lambda: client[0]), desk, caller)
    Server(tools, protocol_out, refusal, on_client=lambda name: client.__setitem__(0, name)).serve(lines or sys.stdin)


if __name__ == "__main__":
    main()
