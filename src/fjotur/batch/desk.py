"""Where a person hands a batch in and gets its results back: files read into pieces, each checked against the model's
context before anything runs, a trial of three, and the results exported. The page's interface (``/api/batches``)
and the OpenAI batch API both come here; neither decides anything of its own.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .ledger import TOO_LONG, UNREADABLE, Ledger, NotFound
from .readers import Unreadable, read
from .schedule import Scheduler
from .shapes import THINKING_ROOM, Fields, shape_of

TRIAL = 3
ANSWER_ROOM = {"text": 1024, "fields": 512}  # what is left for an answer unless the caller says
MOST_PIECES = 10_000

Count = Callable[[list[dict]], list[dict] | None]  # chat requests -> [{prompt_tokens, context} or {error}], None: not now


class Refused(Exception):
    """What was handed in cannot be taken; the message says why, and ``code`` what the page answers."""

    def __init__(self, message: str, code: str = "bad_request") -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Handed:
    """A file as it was handed in: its name and its bytes."""

    name: str
    data: bytes


class Desk:
    def __init__(self, ledger: Ledger, scheduler: Scheduler, count: Count, thinking_of: Callable[[str], str | None],
                 machines_now: Callable[[], Sequence[str] | None] = lambda: None):
        """``count``: how long requests' prompts are, as the front reads them; ``thinking_of``: whether a model thinks
        ("optional", "always", or None), as the pool says; ``machines_now``: the machines of the pool now (all its
        owner's: a machine lent by someone else is given no content), or None while that is not known."""
        self._ledger, self._scheduler, self._count, self._thinking_of = ledger, scheduler, count, thinking_of
        self._machines_now = machines_now

    # -- handing in

    def hand_in(self, caller: str, model: str, instruction: str, shape: dict, files: Sequence[Handed], *,
                settings: dict | None = None, trial: bool = False, chosen: Sequence[int] | None = None,
                start_at: float | None = None, intent: str | None = None, destination: dict | None = None) -> dict:
        """A batch of the pieces in ``files``. With ``trial``, only three of them (``chosen``, by their number among
        all the pieces, or the first, the middle and the last). What cannot be read, or is too long for the model, is
        kept as such, with why, and not run. ``intent``: what the screen that showed it made; the same intent handed
        in again gets the batch it made (``Ledger.create``)."""
        if intent is not None and (not isinstance(intent, str) or not 0 < len(intent) <= 128):
            raise Refused("an intent is text, 1 to 128 characters")
        machines = self._where(destination or {"scope": "own"})
        if not isinstance(instruction, str) or not instruction.strip():
            raise Refused("an instruction says what to do with each piece")
        try:
            kind = shape_of(shape)
        except ValueError as why:
            raise Refused(str(why)) from None
        if shape.get("kind") == "request":
            raise Refused("whole requests are handed in through the batch API, not as files")
        if not files:
            raise Refused("a batch has one file or more")
        pieces: list[tuple[str, str]] = []
        marked: dict[int, tuple[str, str]] = {}
        for handed in files:
            try:
                for piece in read(handed.name, handed.data):
                    pieces.append((f"{handed.name}, {piece.where}" if piece.where else handed.name, piece.text))
            except Unreadable as why:
                marked[len(pieces)] = (UNREADABLE, str(why))
                pieces.append((handed.name, ""))
        if len(pieces) > MOST_PIECES:
            raise Refused(f"a batch has at most {MOST_PIECES} pieces; this would have {len(pieces)}")
        settings = self._settings(model, shape, settings or {})
        whole = len(pieces)
        if trial:
            readable = [n for n in range(len(pieces)) if n not in marked]
            picked = list(chosen) if chosen else sorted({readable[0], readable[len(readable) // 2], readable[-1]}) if readable else []
            if not picked or len(picked) > TRIAL or not all(n in readable for n in picked):
                raise Refused(f"a trial is up to {TRIAL} readable pieces, by their number")
            pieces, marked = [pieces[n] for n in picked], {}
        marked.update(self._too_long(model, instruction, kind, settings, pieces, marked))
        batch = self._ledger.create(caller, model, instruction, shape, settings, pieces, trial=trial, start_at=start_at, marked=marked,
                                    metadata={"trial_of": whole} if trial else None, intent=intent, machines=machines)
        self._scheduler.wake()
        return self.progress(caller, batch)

    def _where(self, destination: dict) -> list[str] | None:
        """The machines a batch may go to, fixed now (docs/web-api.md, Batches): ``own``, the pool's machines now;
        ``named``, those named, each of them one of the pool's. A machine that joins later is not among them."""
        scope, now = destination.get("scope"), self._machines_now()
        if scope not in ("own", "named"):
            raise Refused("where a batch may go is own (the pool's machines now) or named (some of them); no other is open yet")
        if scope == "own":
            return None if now is None else sorted(now)
        named = destination.get("machines")
        if not isinstance(named, list) or not named or not all(isinstance(m, str) and m for m in named):
            raise Refused("named: machines is a list of the pool's machines, by name")
        unknown = sorted(set(named) - set(now or ()))
        if now is not None and unknown:
            raise Refused(f"not machines of this pool: {', '.join(unknown)}")
        return sorted(set(named))

    def _settings(self, model: str, shape: dict, asked: dict) -> dict:
        unknown = set(asked) - {"max_tokens", "temperature", "seed"}
        if unknown:
            raise Refused(f"settings are max_tokens, temperature and seed; not {', '.join(sorted(unknown))}")
        thinks = self._thinking_of(model)
        out = {"max_tokens": asked.get("max_tokens") or ANSWER_ROOM[shape["kind"]], "temperature": asked.get("temperature", 0)}
        if "seed" in asked:
            out["seed"] = asked["seed"]
        if shape["kind"] == "fields" and thinks == "optional":
            out["thinking"] = False  # its thinking would only spend the room its answer needs
        if thinks == "always" and "max_tokens" not in asked:
            out["max_tokens"] = THINKING_ROOM
        return out

    def _too_long(self, model, instruction, kind, settings, pieces, marked) -> dict[int, tuple[str, str]]:
        """The pieces whose request would not fit the model's context with room for the answer. If the front cannot
        count now, none is marked: each is refused at its turn if it is too long."""
        numbers = [n for n in range(len(pieces)) if n not in marked]
        found: dict[int, tuple[str, str]] = {}
        for start in range(0, len(numbers), 500):
            some = numbers[start:start + 500]
            counts = self._count([kind.body(instruction, pieces[n][1], model, settings) for n in some])
            if counts is None:
                return found
            for n, said in zip(some, counts):
                if "prompt_tokens" in said and said["prompt_tokens"] + settings["max_tokens"] > said["context"]:
                    found[n] = (TOO_LONG, f"{said['prompt_tokens']} tokens with the instruction, and {settings['max_tokens']} "
                                          f"for the answer; {said['context']} fit")
        return found

    # -- what came of it

    def progress(self, caller: str, batch: str) -> dict:
        """The scheduler's account of it; a trial also says how many pieces the files it tried held (``trial_of``)."""
        out = self._scheduler.progress(caller, batch)
        if out["trial"]:
            out["trial_of"] = (out.get("metadata") or {}).get("trial_of")
        return out

    def open_batches(self) -> list[str]:
        """Every caller's batches running or waiting for their start (the model they need must not be taken away)."""
        return self._ledger.open_batches()

    def listed(self, caller: str) -> list[dict]:
        return [self.progress(caller, batch) for batch in self._ledger.batches(caller)]

    def results(self, caller: str, batch: str) -> list[dict]:
        """Every piece: where it came from, its state, what was taken from it or why it failed, and what computing it took."""
        return [{key: piece.get(key) for key in ("n", "place", "state", "value", "code", "reason", "machines", "plan", "batch", "usage", "tries", "used")}
                for piece in self._ledger.results(caller, batch)]

    def export(self, caller: str, batch: str) -> tuple[str, str, bytes]:
        """The results as a file: a table (CSV, a column a field) for fields, one JSON line a piece for text.
        ``(file name, type, bytes)``."""
        about = self._ledger.about(caller, batch)
        pieces = self._ledger.results(caller, batch)
        shape = shape_of(about["shape"])
        if isinstance(shape, Fields):
            out = io.StringIO()
            table = csv.writer(out)
            table.writerow(["source", "state", *shape.names, "why", "plan"])
            for piece in pieces:
                value = piece["value"] or {}
                table.writerow([piece["place"], piece["state"], *("" if value.get(name) is None else value[name] for name in shape.names),
                                piece["reason"] or "", piece.get("plan") or ""])
            return f"{batch}.csv", "text/csv; charset=utf-8", ("﻿" + out.getvalue()).encode()  # the mark: Excel reads it as UTF-8
        lines = [json.dumps({"source": p["place"], "state": p["state"], "text": p["value"], "why": p["reason"], "plan": p.get("plan")},
                            ensure_ascii=False) for p in pieces]
        return f"{batch}.jsonl", "application/jsonl; charset=utf-8", ("\n".join(lines) + "\n").encode()

    # -- changing it

    def retry(self, caller: str, batch: str, instruction: str | None = None, pieces: Sequence[int] | None = None,
              draft: bool = False) -> dict:
        """Do the failed pieces again as they were (new attempts, in this batch); or, with ``draft`` and a new
        ``instruction``, propose a plan that does them that way, which starts nothing until it is started
        (``start_plan``): another instruction is another plan, approved apart."""
        try:
            if draft:
                if not isinstance(instruction, str) or not instruction.strip():
                    raise ValueError("a plan that does pieces again another way says how: an instruction")
                return self._ledger.draft_retry(caller, batch, instruction, pieces)
            if instruction is not None:
                raise ValueError("another instruction is another plan: send it with draft, and start the plan that comes back")
            self._ledger.retry(caller, batch, None, pieces)
        except ValueError as why:
            raise Refused(str(why), getattr(why, "code", "bad_request")) from None
        self._scheduler.wake()
        return self.progress(caller, batch)

    def plan(self, caller: str, plan: str) -> dict:
        return self._ledger.plan(caller, plan)

    def start_plan(self, caller: str, plan: str, intent: str | None = None) -> dict:
        """Start a proposed plan: its batch's progress (the same intent again: the same batch)."""
        try:
            batch = self._ledger.start_plan(caller, plan, intent)
        except ValueError as why:
            raise Refused(str(why)) from None
        self._scheduler.wake()
        return self.progress(caller, batch)

    def cancel(self, caller: str, batch: str) -> dict:
        self._scheduler.cancel(caller, batch)
        return self.progress(caller, batch)

    def delete(self, caller: str, batch: str) -> None:
        self._scheduler.cancel(caller, batch)
        self._ledger.delete(caller, batch)


__all__ = ["Desk", "Handed", "NotFound", "Refused"]
