"""The scheduler's two ways of looking at the pool: sending one piece to the front's entry on this machine, and reading
what the pool has for each model from the file the front keeps (``pool.json``)."""

from __future__ import annotations

import http.client
import json
from collections.abc import Callable

from ..request_log import CALLER_HEADER
from .schedule import Broken, Seats, Send, Sent, Unreached, Yielded


def machines_of(served_by: dict | None) -> tuple[str, ...]:
    """The devices that wrote an answer, as the entry says: the helper that wrote it, or the main line's devices."""
    if not served_by:
        return ()
    if served_by.get("by_helper") and served_by.get("helper"):
        return (served_by["helper"],)
    return tuple(dict.fromkeys(stage["device"] for stage in served_by.get("layers") or ()))


def entry_send(port: int, key: Callable[[], str], timeout: float = 3600.0, host: str = "127.0.0.1") -> Send:
    """Send a piece to the entry as batch work, streamed (closing the connection stops it there), and put the answer
    together as a whole one is: id, model, the message with its thinking apart, finish_reason, usage."""

    def send(body: dict, behind: int, stopped: Callable[[], bool]) -> Sent:
        request = {**body, "stream": True, "kind": "batch", **({"behind": behind} if behind else {})}
        link = http.client.HTTPConnection(host, port, timeout=timeout)
        try:
            return _asked(link, request, key, stopped)
        except (OSError, http.client.HTTPException, ValueError) as why:
            # The connection broke, or what came was cut off (IncompleteRead) or garbled: the front went away, as it
            # does when it or its host starts again. Not the piece's fault.
            raise Unreached(f"the front went away: {type(why).__name__}") from None
        finally:
            link.close()

    return send


def _asked(link, request: dict, key: Callable[[], str], stopped: Callable[[], bool]) -> Sent:
    try:
        link.request("POST", "/v1/chat/completions", json.dumps(request).encode(),
                     {"Authorization": f"Bearer {key()}", CALLER_HEADER: "batch", "Content-Type": "application/json"})
        answer = link.getresponse()
    except OSError as why:
        raise Unreached(f"the front could not be reached: {type(why).__name__}") from None
    if answer.status != 200:
        try:
            said = json.loads(answer.read() or b"{}")
        except (OSError, ValueError):
            said = {}
        if answer.status == 400:
            return Sent(400, said)
        if answer.status == 503:
            held = (said.get("interrupted") or {}).get("held") or {}
            raise Yielded((said.get("error") or {}).get("message", "no layout stands"), held, (said.get("error") or {}).get("code"))
        if answer.status in (502, 504):
            raise Unreached(f"the front answered {answer.status}")
        raise Broken(f"the front answered {answer.status}")
    return _gathered(answer, stopped)


def _gathered(answer, stopped: Callable[[], bool]) -> Sent:
    text, thinking, last, buffer = [], [], {}, b""
    finish = None
    while not stopped():
        try:
            chunk = answer.read1(65536) if hasattr(answer, "read1") else answer.read(65536)
        except OSError:
            raise Unreached("the front went away while it wrote") from None
        if not chunk:
            break
        buffer += chunk
        while b"\n\n" in buffer:
            event, buffer = buffer.split(b"\n\n", 1)
            for line in event.split(b"\n"):
                if not line.startswith(b"data: "):
                    continue
                data = line[6:].strip()
                if data == b"[DONE]":
                    if finish is None:
                        raise Unreached("the answer ended without saying how")
                    return _whole(text, thinking, last, finish)
                said = json.loads(data)
                if "error" in said:  # the stream began and then broke: said in it
                    error = said["error"] or {}
                    if said.get("interrupted"):  # machines were taken back, or left: the pool's to finish later
                        raise Yielded(said["interrupted"].get("why", "the answer was cut short"),
                                      said["interrupted"].get("held") or {}, error.get("code"))
                    if error.get("type") == "invalid_request_error":
                        return Sent(400, {"error": error})
                    raise Broken(error.get("message", "the answer broke off"))
                delta = ((said.get("choices") or [{}])[0].get("delta") or {}) if said.get("choices") else {}
                if delta.get("content"):
                    text.append(delta["content"])
                if delta.get("reasoning_content"):
                    thinking.append(delta["reasoning_content"])
                if said.get("choices") and said["choices"][0].get("finish_reason"):
                    finish = said["choices"][0]["finish_reason"]
                last = {**last, **{k: v for k, v in said.items() if k not in ("choices", "reading")}}
    if stopped():
        raise Unreached("stopped")  # cancelled: nothing is kept (the ledger refuses it anyway)
    raise Unreached("the answer broke off before it ended")


def _whole(text: list[str], thinking: list[str], last: dict, finish: str) -> Sent:
    message = {"role": "assistant", "content": "".join(text), **({"reasoning_content": "".join(thinking)} if thinking else {})}
    body = {"id": last.get("id"), "object": "chat.completion", "created": last.get("created"), "model": last.get("model"),
            "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": last.get("usage"),
            **({"served_by": last["served_by"]} if last.get("served_by") else {})}
    return Sent(200, body, machines_of(last.get("served_by")))


KINDS = ("nvidia", "mac", "cpu")  # what a unit is, as the host tells it


def _units(lend: dict, machines) -> dict:
    """For each unit asked to lend more, what a screen needs to name it in its own words: its machine, the name the
    owner gave that machine (None if none), and what the unit is (None where it cannot be told). Nothing else of the
    machine: not its hardware's model, not its other units."""
    machines = machines if isinstance(machines, dict) else {}
    named = {}
    for unit in lend:
        has = lambda m, part: isinstance(m, dict) and isinstance(m.get(part), dict) and unit in m[part]  # noqa: E731
        machine = next((name for name, m in machines.items() if has(m, "units") or has(m, "hardware")), unit.split(".")[0])
        # a unit not lent now (one too small to be taken) is not in ``units``; the machine's ``hardware`` still says it
        said = [m[part][unit] for m in (machines.get(machine),) for part in ("units", "hardware") if has(m, part)]
        kind = next((one.get("kind") for one in said if isinstance(one, dict) and one.get("kind") in KINDS), None)
        named[unit] = {"machine": machine, "display_name": _shown(machines.get(machine)), "kind": kind if kind in KINDS else None}
    return named


def _shown(machine) -> str | None:
    """The machine's display name as the host takes one (``members.shown_name``: 1 to 40 characters, none a control
    character), or None: a name that would not be taken now is not passed on."""
    from ..members import shown_name

    said = machine.get("display_name") if isinstance(machine, dict) else None
    try:
        return shown_name(said) or None if said == shown_name(said) else None
    except ValueError:
        return None


def _missing(said, machines=None) -> dict | None:
    """What would make a model fit, as the front's file says it, kept to what a program may be told: the bytes more each
    unit would have to lend, with each such unit's machine, that machine's display name and the unit's kind (``units``),
    and the bytes a machine not in the pool would have to bring. None when it says neither."""
    if not isinstance(said, dict):
        return None
    count = lambda v: isinstance(v, int) and not isinstance(v, bool) and v > 0  # noqa: E731
    lend = {unit: v for unit, v in (said.get("lend_more") or {}).items() if isinstance(unit, str) and count(v)} \
        if isinstance(said.get("lend_more"), dict) else {}
    another = said.get("another_machine") if count(said.get("another_machine")) else None
    return {"lend_more": lend, "units": _units(lend, machines), "another_machine": another} if lend or another is not None else None


def seats_from(read: Callable[[], dict | None]) -> Callable[[], dict[str, Seats]]:
    """What the pool has for each model, from the front's file (``read`` gives it, or None while there is none): the
    seats of the main line and of every helper, and the machines their owners have taken back."""

    def seats() -> dict[str, Seats]:
        pool = read() or {}
        held = {name: "taken back by its owner" for name, machine in (pool.get("machines") or {}).items() if machine.get("paused")}
        found = {}
        for model, said in (pool.get("models") or {}).items():
            if not said.get("layers"):
                found[model] = Seats(0, held, said.get("why_not"), _missing(said.get("missing"), pool.get("machines")))  # nothing can take its work
                continue
            found[model] = Seats(int(said.get("seats") or 0) + sum(int(n) for n in (said.get("helper_seats") or {}).values()), held)
        return found

    return seats


def entry_count(port: int, key: Callable[[], str], host: str = "127.0.0.1", timeout: float = 120.0):
    """How long requests' prompts are, as the front's entry reads them (``/v1/fjotur/count``); None when the front
    cannot be reached or cannot count (an older front): nothing is then marked too long ahead of time."""

    def count(requests: list[dict]) -> list[dict] | None:
        link = http.client.HTTPConnection(host, port, timeout=timeout)
        try:
            link.request("POST", "/v1/fjotur/count", json.dumps({"requests": requests}).encode(),
                         {"Authorization": f"Bearer {key()}", "Content-Type": "application/json"})
            answer = link.getresponse()
            said = json.loads(answer.read() or b"{}")
            return said.get("counts") if answer.status == 200 else None
        except (OSError, ValueError):
            return None
        finally:
            link.close()

    return count
