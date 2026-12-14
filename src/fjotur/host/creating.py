"""A pool made from the page, followed until it can be asked: the page shows where it stands (``creating``).

Making it ends the host that had no pool, and the host that starts after it is the pool's driver; so what was asked for
is kept in a file beside the settings (``MARKER``) for that host to go on saying, until the model is laid out. Where
it stands is read from what the host says anyway (its status and the pool's view), not kept apart from them.
A pool made with ``fjotur pool create`` has no such file: its owner follows it in the terminal.
"""

from __future__ import annotations

import json
import pathlib

MARKER = "creating.json"
FRONT_PARTS = ("meet", "front")  # the driver's processes without which nothing is laid out
# What stops the making that trying again does not mend, but another machine or lending more does: the pool is made,
# and the overview says what is short (``missing``); the making is not followed past it.
FOR_THE_OVERVIEW = ("not_enough_memory",)


def begin(folder: pathlib.Path, model: str, now: float) -> None:
    (folder / MARKER).write_text(json.dumps({"model": model, "started_at": int(now)}), encoding="utf-8")


def asked(folder: pathlib.Path) -> dict | None:
    try:
        found = json.loads((folder / MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) and isinstance(found.get("model"), str) else None


def done(folder: pathlib.Path) -> None:
    (folder / MARKER).unlink(missing_ok=True)


def progress(marker: dict, status: dict | None, pool: dict | None) -> dict | None:
    """Where the pool asked for in ``marker`` stands, as the page's ``creating``; None once its model is laid out."""
    model = marker["model"]
    placed = ((pool or {}).get("models") or {}).get(model) or {}
    if placed.get("layout"):
        return None
    said = {"model": model, "started_at": marker.get("started_at"), "error": None}
    processes = (status or {}).get("processes") or {}
    gave_up = {name: p.get("gave_up") for name, p in processes.items() if p.get("state") == "gave up" and name in FRONT_PARTS}
    roles = ((status or {}).get("models") or {}).get(model) or {}
    failed = [r for r in roles.values() if r.get("state") in ("failed", "unknown", "different")]
    getting = [r for r in roles.values() if r.get("state") != "ready"]
    # The meeting point turned a unit away for good ("refused: ..."): it tries again and is turned away again, while
    # the page would show it measuring for ever. One that could not reach it yet goes on trying, and is not said.
    turned_away = {name: p["cannot_join"] for name, p in processes.items()
                   if p.get("state") == "running" and str(p.get("cannot_join") or "").startswith("refused")}
    if turned_away:
        name, why = next(iter(turned_away.items()))
        return {**said, "step": "starting", "error": {"code": "cannot_join", "error": f"{name}: {why}"}}
    if gave_up:
        name, why = next(iter(gave_up.items()))
        return {**said, "step": "starting", "error": {"code": "gave_up", "error": f"{name}: {why}"}}
    if failed:
        code = "disk_full" if any(r.get("no_room") for r in failed) else "download_failed"
        return {**said, "step": "downloading", **_bytes(roles), "error": {"code": code, "error": failed[0].get("error") or ""}}
    if getting:
        return {**said, "step": "downloading", **_bytes(roles)}
    if not status or any((processes.get(name) or {}).get("state") != "running" for name in FRONT_PARTS) or not pool:
        return {**said, "step": "starting"}
    held = (status or {}).get("yielding") or {}
    if held.get("held"):  # this machine's units stepped aside: nothing is measured until they are back
        why = held.get("why") or "this machine is held for its owner"
        if held.get("for") == "memory":
            why += ("; it waits until more is free than the owner keeps: lower \"Keep for myself\" under Memory on this "
                    "machine's page, or keep_free_gib under [yield] in its settings")
        # for: the same code as status's yielding.for (pause, full_screen, on_battery, input, memory), for the page to say
        return {**said, "step": "measuring", "error": {"code": "held", "for": held.get("for"), "error": why}}
    if placed.get("missing") and not placed.get("measuring"):
        return {**said, "step": "measuring", "error": {"code": "not_enough_memory", "error": placed.get("why_not") or ""}}
    return {**said, "step": "measuring"}


def _bytes(roles: dict) -> dict:
    return {"done_bytes": sum(int(r.get("done_bytes") or 0) for r in roles.values()),
            "total_bytes": sum(int(r.get("total_bytes") or 0) for r in roles.values())}
