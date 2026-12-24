"""The same four actions as the command line (``__main__``), as MCP tools over standard input and output.

    python -m fjotur.job.mcp

Each tool calls the ``Desk`` the command line calls, with the caller its entry point says (``--caller-from brunna``: BRUNNA_CALLER, and
nothing is taken without it; ``local``: this machine's owner); nothing here decides anything. A refusal is a tool result marked as an error, with the reason. The server
speaks just the part of the protocol tools need: ``initialize``, ``tools/list``, ``tools/call``, ``ping``.
"""

from __future__ import annotations

import base64
import json
import os
import pathlib
import sys

from .__main__ import folder_from
from .where import settings_here
from .callers import NOT_BY_AN_ASSISTANT, WAYS, assistant_may_hand_in
from .spec import Refused
from .store import Desk, Folder

PROTOCOL = "2025-06-18"


def _version() -> str:
    from ..app import VERSION

    return VERSION

TOOLS = [
    {"name": "submit_job", "action": "submit",
     "description": "Hand in one command job, or a list of them (docs/job-contract.md). Answers at once with each job's state.",
     "inputSchema": {"type": "object", "properties": {"job": {"description": "the job as JSON: an object, or a list of objects"}},
                     "required": ["job"]}},
    {"name": "job_status", "action": "status",
     "description": "Where one job (by its key) or every job of a group or a batch stands; with full, the environment's whole package list too.",
     "inputSchema": {"type": "object", "properties": {"which": {"type": "string", "description": "a job's key, a group or a batch"},
                                                       "full": {"type": "boolean", "description": "the environment's package list too (left out by default)"}},
                     "required": ["which"]}},
    {"name": "job_result", "action": "result",
     "description": "A job's record; with output, that output's bytes (base64; a folder as a tar), for outputs marked return.",
     "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}, "output": {"type": "string"}}, "required": ["key"]}},
    {"name": "hash_path", "action": "hash",
     "description": "The sha256 to give for an input by path: a file's, or a folder's (with files, each file's too). Read on this machine.",
     "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "files": {"type": "boolean"}}, "required": ["path"]}},
    {"name": "job_format", "action": "format",
     "description": "How a command job is written: its fields, states and the record job_result gives (the job contract).",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "job_room", "action": "room",
     "description": "How much memory command jobs may have on this machine: now (beside the jobs running), usually (with "
     "none running, the median of the last day) and at most (with nothing else running); with memory_gib, how many jobs "
     "asking that many fit at once in each. Read only.",
     "inputSchema": {"type": "object", "properties": {"memory_gib": {"type": "number"}}}},
    {"name": "cancel_job", "action": "cancel",
     "description": "Cancel a job that has not ended.",
     "inputSchema": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}},
]


def call(desk: Desk, caller: str | None, name: str, arguments: dict):
    """One tool call: the answer, or ``Refused``."""
    if caller is None:
        raise Refused("refused", "the caller is not known (brunna named none): nothing is taken in no one's name")
    if name == "submit_job":
        if not assistant_may_hand_in(caller):
            raise Refused("refused", NOT_BY_AN_ASSISTANT)
        job = arguments.get("job")
        if isinstance(job, str):
            job = json.loads(job)
        return [desk.submit(caller, j) for j in job] if isinstance(job, list) else desk.submit(caller, job)
    if name == "job_status":
        return desk.status(caller, str(arguments["which"]), bool(arguments.get("full")))
    if name == "job_result":
        if arguments.get("output"):
            path = desk.output(caller, str(arguments["key"]), str(arguments["output"]))
            from .execute import packed

            return {"output": arguments["output"], "directory": path.is_dir(), "base64": base64.b64encode(packed(path)).decode()}
        return desk.result(caller, str(arguments["key"]))
    if name == "cancel_job":
        return desk.cancel(caller, str(arguments["key"]))
    if name == "job_room":
        given = arguments.get("memory_gib")
        return desk.room(None if given is None else float(given))
    if name == "hash_path":
        from .spec import hash_of

        return hash_of(str(arguments.get("path", "")), files=bool(arguments.get("files")))
    if name == "job_format":
        from .spec import format_text

        return {"format": format_text()}
    raise Refused("refused", f"no tool {name!r}")


def answer(request: dict, desk: Desk, caller: str) -> dict | None:
    method, ident = request.get("method"), request.get("id")
    if ident is None:
        return None  # a notification: nothing is answered
    if method == "initialize":
        result = {"protocolVersion": (request.get("params") or {}).get("protocolVersion", PROTOCOL), "capabilities": {"tools": {}},
                  "serverInfo": {"name": "fjotur", "version": _version()}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": [{k: v for k, v in tool.items() if k != "action"} for tool in TOOLS]}
    elif method == "tools/call":
        params = request.get("params") or {}
        try:
            text, error = json.dumps(call(desk, caller, params.get("name"), params.get("arguments") or {}), ensure_ascii=False, default=str), False
        except Refused as e:
            text, error = json.dumps({"refused": e.reason, "detail": e.detail}, ensure_ascii=False), True
        result = {"content": [{"type": "text", "text": text}], "isError": error}
    else:
        return {"jsonrpc": "2.0", "id": ident, "error": {"code": -32601, "message": f"no method {method}"}}
    return {"jsonrpc": "2.0", "id": ident, "result": result}


def main(lines=sys.stdin, out=sys.stdout, environ=os.environ, cwd: pathlib.Path | None = None, caller_from: str = "local") -> None:
    desk = Desk(Folder(folder_from(None, cwd or pathlib.Path.cwd(), settings_here(environ))))
    caller = WAYS[caller_from](environ)
    for line in lines:
        if not line.strip():
            continue
        try:
            reply = answer(json.loads(line), desk, caller)
        except Exception as e:  # noqa: BLE001 - a malformed request is answered, not the end of the server
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(e)}}
        if reply is not None:
            out.write(json.dumps(reply, ensure_ascii=False) + "\n")
            out.flush()


if __name__ == "__main__":  # the way it has been started is kept, and starts the pool's whole server (fjotur.mcp)
    from ..mcp import main as whole

    whole(sys.argv[1:])
