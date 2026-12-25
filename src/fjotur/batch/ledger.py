"""The batches' ledger: every batch, every piece of it, and each piece's one result, in one SQLite file.

What is promised (docs/batch.md): a piece handed in is never dropped without a word, and each revision of a piece has
at most one result. A piece may be computed more than once (a restart, a pool laid out anew); the first result to
reach here is the one kept, inside one transaction that also checks that the revision is still the piece's own and that
the batch was not cancelled or let expire. What is running is not written here: after a restart, whatever has no result
is simply still to do.

The file, the clock and how ids are made are handed in. Nothing here talks to the pool.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import threading
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass

from .spec import canonical, spec_hash

KEEP_S = 30 * 86400  # a batch is kept this long after it ended
KEEP_TRIAL_S = 7 * 86400  # a trial, which is looked at once; a file handed in for a batch, from when it was
KEEP_FILE_S = 7 * 86400
MOST_STRIKES = 3  # failures of the pool itself (not refusals, not yielding) before a piece is given up

OPEN, CANCELLED, EXPIRED = "open", "cancelled", "expired"
# A batch whose every piece came out keeps the state ``open``, since a retry takes it up again, and has its ``ended_at``.
STILL_OPEN = "state = 'open' AND ended_at IS NULL"
WAITING, DONE, FAILED, UNREADABLE, TOO_LONG = "waiting", "done", "failed", "unreadable", "too_long"
ENDED = (DONE, FAILED, UNREADABLE, TOO_LONG)  # a piece in one of these has nothing more to do

_SCHEMA = """
CREATE TABLE IF NOT EXISTS batches (
    id TEXT PRIMARY KEY, caller TEXT NOT NULL, model TEXT NOT NULL, instruction TEXT NOT NULL,
    shape TEXT NOT NULL, settings TEXT NOT NULL, source TEXT NOT NULL, trial INTEGER NOT NULL,
    metadata TEXT, start_at REAL NOT NULL, created_at REAL NOT NULL, expires_at REAL,
    state TEXT NOT NULL, ended_at REAL, yielded INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS pieces (
    batch TEXT NOT NULL REFERENCES batches(id) ON DELETE CASCADE, n INTEGER NOT NULL, place TEXT NOT NULL,
    content TEXT NOT NULL, digest TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 1, instruction TEXT,
    state TEXT NOT NULL, strikes INTEGER NOT NULL DEFAULT 0, continues TEXT, PRIMARY KEY (batch, n));
CREATE TABLE IF NOT EXISTS results (
    batch TEXT NOT NULL REFERENCES batches(id) ON DELETE CASCADE, n INTEGER NOT NULL, revision INTEGER NOT NULL,
    outcome TEXT NOT NULL, value TEXT, code TEXT, reason TEXT, thinking TEXT, machines TEXT, at REAL NOT NULL,
    PRIMARY KEY (batch, n, revision));
CREATE TABLE IF NOT EXISTS plans (
    id TEXT PRIMARY KEY, spec_hash TEXT NOT NULL, spec TEXT NOT NULL, labels TEXT, proposed_by TEXT NOT NULL,
    replaces TEXT, state TEXT NOT NULL, at REAL NOT NULL, draft TEXT);
CREATE TABLE IF NOT EXISTS approvals (
    id TEXT PRIMARY KEY, actor TEXT NOT NULL, intent TEXT, plan TEXT NOT NULL REFERENCES plans(id), spec_hash TEXT NOT NULL,
    scope TEXT NOT NULL, by_ TEXT NOT NULL, at REAL NOT NULL, not_after REAL, batch TEXT NOT NULL, machines TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS approvals_intent ON approvals (actor, intent) WHERE intent IS NOT NULL;
CREATE TABLE IF NOT EXISTS files (
    id TEXT PRIMARY KEY, caller TEXT NOT NULL, filename TEXT NOT NULL, purpose TEXT NOT NULL, bytes INTEGER NOT NULL,
    created_at REAL NOT NULL, content BLOB NOT NULL);
CREATE INDEX IF NOT EXISTS pieces_to_do ON pieces (state, batch);
CREATE INDEX IF NOT EXISTS pieces_digest ON pieces (digest);
"""


class NotFound(Exception):
    pass


@dataclass(frozen=True)
class Work:
    """One piece to compute, as it stands now: what to send, and the revision its result is for."""

    batch: str
    n: int
    revision: int
    content: str
    instruction: str
    shape: dict
    model: str
    settings: dict
    left: int  # pieces of its batch still to do, this one counted (``behind`` is this less what is already sent)
    trial: bool
    machines: tuple[str, ...] | None = None  # the only machines its content may go to, as approved; None: any


def usage_of(response: dict, seconds: float) -> dict:
    """What computing one piece took, as it is kept with its result: the tokens read and written, as the entry counted
    them (None where it did not say), and the seconds from sending it to its answer. A result taken over from a trial
    has none: it was computed once, and counted there."""
    said = response.get("usage") or {}
    tokens = lambda key: said[key] if isinstance(said.get(key), int) and not isinstance(said.get(key), bool) else None  # noqa: E731
    return {"prompt_tokens": tokens("prompt_tokens"), "completion_tokens": tokens("completion_tokens"),
            "seconds": round(max(seconds, 0.0), 3)}


def digest(content: str, instruction: str, shape: dict, model: str, settings: dict, weights: str | None = None) -> str:
    """What makes two pieces the same work: the same result may stand for both (a trial's, in the batch it tried).
    ``weights``: the digest of the model's weights; a model whose files changed under the same name is other work."""
    said = json.dumps([content, instruction, shape, model, settings, *([weights] if weights is not None else [])],
                      ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(said.encode()).hexdigest()


class SameAnswer(ValueError):
    """Doing a finished piece again as it was, when its settings give one answer (temperature 0, or a fixed seed): the
    same instruction, settings and weights give the same answer."""

    code = "same_answer"


def _found(piece: dict) -> int | None:
    """How much an answer found, to weigh it against another for the same piece: a finished one its fields found (a
    text, one), one that did not succeed -1, one not back yet None."""
    if piece["state"] == WAITING:
        return None
    if piece["state"] != DONE:
        return -1
    value = piece["value"]
    return sum(v is not None for v in value.values()) if isinstance(value, dict) else 1


def open_in(path) -> int:
    """How many batches of the ledger kept at ``path`` run or wait for their start, read beside the host that keeps it;
    0 where there is none, or it is empty yet. ``sqlite3.Error`` where it cannot be read."""
    import pathlib

    try:
        if not pathlib.Path(path).stat().st_size:
            return 0
    except FileNotFoundError:
        return 0
    link = sqlite3.connect(f"{pathlib.Path(path).resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    try:
        return link.execute(f"SELECT count(*) FROM batches WHERE {STILL_OPEN}").fetchone()[0]
    finally:
        link.close()


class Ledger:
    def __init__(self, path: str, clock: Callable[[], float], new_id: Callable[[], str] = lambda: "batch_" + secrets.token_hex(8),
                 weights_of: Callable[[str], str | None] = lambda model: None):
        """``weights_of``: the digest of a model's weights as this version pins them (``whole:`` or ``files:`` and a
        SHA-256), or None where that is not known: a plan names the weights it runs, not only the model's name, so that
        a model whose files changed under the same name is other work."""
        self._clock, self._new_id, self._lock, self._weights_of = clock, new_id, threading.Lock(), weights_of
        if path != ":memory:" and not os.path.exists(path):  # the documents handed in are their owner's: no one else reads them
            os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)  # transactions are said
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript(_SCHEMA)
        have = {row[1] for row in self._db.execute("PRAGMA table_info(batches)")}
        for column in ("plan", "approval"):  # a ledger made before plans and approvals: given the columns, empty
            if column not in have:
                self._db.execute(f"ALTER TABLE batches ADD COLUMN {column} TEXT")
        if "machines" not in {row[1] for row in self._db.execute("PRAGMA table_info(approvals)")}:
            self._db.execute("ALTER TABLE approvals ADD COLUMN machines TEXT")  # approvals made before destinations: any
        if "continues" not in {row[1] for row in self._db.execute("PRAGMA table_info(pieces)")}:
            self._db.execute("ALTER TABLE pieces ADD COLUMN continues TEXT")  # pieces made before continuing: none
        if "draft" not in {row[1] for row in self._db.execute("PRAGMA table_info(plans)")}:
            self._db.execute("ALTER TABLE plans ADD COLUMN draft TEXT")
        if "usage" not in {row[1] for row in self._db.execute("PRAGMA table_info(results)")}:
            self._db.execute("ALTER TABLE results ADD COLUMN usage TEXT")  # results kept before usage: not known
        if "weights" not in {row[1] for row in self._db.execute("PRAGMA table_info(batches)")}:
            self._db.execute("ALTER TABLE batches ADD COLUMN weights TEXT")  # batches made before weights were named: not known

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _write(self, do: Callable[[sqlite3.Connection], object]):
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                out = do(self._db)
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            self._db.execute("COMMIT")
            return out

    def _read(self, sql: str, args: Sequence = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    # -- handing in

    def create(self, caller: str, model: str, instruction: str, shape: dict, settings: dict,
               pieces: Iterable[tuple[str, str]], *, source: str = "web", trial: bool = False, start_at: float | None = None,
               metadata: dict | None = None, expires_at: float | None = None,
               marked: dict[int, tuple[str, str]] | None = None, intent: str | None = None,
               proposed_by: str | None = None, replaces: str | None = None, machines: Sequence[str] | None = None,
               continues: dict[int, str] | None = None, plan_id: str | None = None) -> str:
        """A batch of ``pieces`` (where each came from, and its content), all or nothing, with the plan it carries out
        and the approval that started it (docs/web-api.md, Batches). ``marked``: pieces that will not be computed, by their
        number: ``(UNREADABLE or TOO_LONG, why)``. A piece that is the same work as one of the caller's trials that
        came out well takes the trial's result.

        ``intent``: what the caller's screen or terminal made when it showed what would be handed in. The same caller
        handing in the same intent again (a second click, a request sent again after a lost answer) gets the batch
        the first made, and nothing new is made; running the same thing again is a new intent.

        ``machines``: the only machines its content may go to, as they were when it was approved (a snapshot: a
        machine that joins later is not among them); ``None``: any of the pool's.

        ``continues``: of a batch that does again pieces of another (``draft_retry``), the piece each of its pieces
        does again, by number: "batch:n". ``plan_id``: a plan proposed before (a draft), approved now."""
        if intent is not None:
            found = self._read("SELECT batch FROM approvals WHERE actor = ? AND intent = ?", (caller, intent))
            if found:
                return found[0]["batch"]
        now, batch, weights = self._clock(), self._new_id(), self._weights_of(model)
        marked = dict(marked or {})
        rows = [(n, place, content, digest(content, instruction, shape, model, settings, weights)) for n, (place, content) in enumerate(pieces)]
        if not rows:
            raise ValueError("a batch has one piece or more")
        if any(state not in (UNREADABLE, TOO_LONG) for state, _ in marked.values()):
            raise ValueError("a piece is marked unreadable or too long, nothing else")

        spec = self._spec(model, instruction, shape, settings, [(n, content) for n, _, content, _ in rows], machines, weights)
        plan, approval = plan_id or f"plan_{int(now * 1000):012x}{secrets.token_hex(4)}", f"appr_{secrets.token_hex(8)}"

        def do(db: sqlite3.Connection) -> str:
            if intent is not None:  # asked again while the first was being made: the first stands
                found = db.execute("SELECT batch FROM approvals WHERE actor = ? AND intent = ?", (caller, intent)).fetchone()
                if found is not None:
                    return found["batch"]
            if plan_id is None:
                db.execute("INSERT INTO plans (id, spec_hash, spec, labels, proposed_by, replaces, state, at) VALUES (?,?,?,?,?,?,?,?)",
                           (plan, spec_hash(spec), canonical(spec).decode(), json.dumps({str(n): place for n, place, _, _ in rows}, ensure_ascii=False),
                            proposed_by or caller, replaces, "approved", now))
            elif db.execute("UPDATE plans SET state = 'approved' WHERE id = ? AND state = 'proposed' AND spec_hash = ?",
                            (plan_id, spec_hash(spec))).rowcount != 1:
                raise ValueError(f"{plan_id} is not a proposed plan of this work")
            db.execute("INSERT INTO approvals (id, actor, intent, plan, spec_hash, scope, by_, at, not_after, batch, machines)"
                       " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                       (approval, caller, intent, plan, spec_hash(spec), "trial" if trial else "full", caller, now, expires_at, batch,
                        None if machines is None else json.dumps(sorted(machines))))
            if replaces is not None:
                db.execute("UPDATE plans SET state = 'superseded' WHERE id = ? AND state != 'superseded'", (replaces,))
            db.execute("INSERT INTO batches (id, caller, model, instruction, shape, settings, source, trial, metadata, start_at,"
                       " created_at, expires_at, state, plan, approval, weights) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (batch, caller, model, instruction, json.dumps(shape, ensure_ascii=False), json.dumps(settings), source,
                        int(trial), json.dumps(metadata) if metadata is not None else None,
                        now if start_at is None else start_at, now, expires_at, OPEN, plan, approval, weights))
            for n, place, content, same in rows:
                state = marked[n][0] if n in marked else WAITING
                db.execute("INSERT INTO pieces (batch, n, place, content, digest, state, continues) VALUES (?,?,?,?,?,?,?)",
                           (batch, n, place, content, same, state, (continues or {}).get(n)))
                if n in marked:
                    db.execute("INSERT INTO results (batch, n, revision, outcome, code, reason, at) VALUES (?,?,1,?,?,?,?)",
                               (batch, n, state, state, marked[n][1], now))
                    continue
                tried = db.execute(
                    "SELECT r.value, r.thinking, r.machines FROM pieces p JOIN batches b ON b.id = p.batch "
                    "JOIN results r ON r.batch = p.batch AND r.n = p.n AND r.revision = p.revision "
                    "WHERE p.digest = ? AND b.caller = ? AND b.trial = 1 AND r.outcome = ? LIMIT 1", (same, caller, DONE)).fetchone()
                if tried is not None and not trial:
                    db.execute("INSERT INTO results (batch, n, revision, outcome, value, thinking, machines, at) VALUES (?,?,1,?,?,?,?,?)",
                               (batch, n, DONE, tried["value"], tried["thinking"], tried["machines"], now))
                    db.execute("UPDATE pieces SET state = ? WHERE batch = ? AND n = ?", (DONE, batch, n))
            self._settle(db, batch, now)
            return batch

        return self._write(do)

    # -- what is to be done

    def to_do(self, most: int, leaving: Collection[tuple[str, int]] = (), model: str | None = None) -> list[Work]:
        """Up to ``most`` pieces to compute now (of ``model``, or of any): of open batches whose start has come,
        trials first, then the batches in the order they were handed in, each batch's pieces in order. ``leaving``:
        pieces already being computed (batch, number), left out.

        Asked after every piece that comes back, so it reads no more than it gives: the pieces are chosen by their
        keys, and only those chosen are read whole."""
        if most <= 0:
            return []
        now, leaving = self._clock(), set(leaving)
        chosen = [(r["batch"], r["n"]) for r in self._read(
            "SELECT p.batch, p.n FROM pieces p JOIN batches b ON b.id = p.batch"
            " WHERE p.state = ? AND b.state = ? AND b.start_at <= ? AND (b.expires_at IS NULL OR b.expires_at > ?)"
            + (" AND b.model = ?" if model is not None else "") +
            " ORDER BY b.trial DESC, b.created_at, p.batch, p.n LIMIT ?",
            (WAITING, OPEN, now, now, *([model] if model is not None else []), most + len(leaving)))
            if (r["batch"], r["n"]) not in leaving][:most]
        if not chosen:
            return []
        batches = sorted({batch for batch, _ in chosen})
        marks = ",".join("?" * len(batches))
        left = {r["batch"]: r["k"] for r in self._read(
            f"SELECT batch, COUNT(*) AS k FROM pieces WHERE state = ? AND batch IN ({marks}) GROUP BY batch", (WAITING, *batches))}
        rows = {(r["batch"], r["n"]): r for r in self._read(
            "SELECT p.batch, p.n, p.revision, p.content, COALESCE(p.instruction, b.instruction) AS instruction, b.shape,"
            " b.model, b.settings, b.trial, a.machines FROM pieces p JOIN batches b ON b.id = p.batch"
            " LEFT JOIN approvals a ON a.id = b.approval"
            " WHERE " + " OR ".join("(p.batch = ? AND p.n = ?)" for _ in chosen), [x for key in chosen for x in key])}
        return [Work(batch, n, rows[(batch, n)]["revision"], rows[(batch, n)]["content"], rows[(batch, n)]["instruction"],
                     json.loads(rows[(batch, n)]["shape"]), rows[(batch, n)]["model"], json.loads(rows[(batch, n)]["settings"]),
                     left[batch], bool(rows[(batch, n)]["trial"]),
                     None if rows[(batch, n)]["machines"] is None else tuple(json.loads(rows[(batch, n)]["machines"])))
                for batch, n in chosen if (batch, n) in rows]

    def next_start(self) -> float | None:
        """When the earliest batch that has not started yet is to start; None if none is waiting to."""
        rows = self._read("SELECT MIN(start_at) FROM batches WHERE state = ? AND start_at > ?", (OPEN, self._clock()))
        return rows[0][0]

    # -- results

    def commit(self, work: Work, outcome: str, value=None, reason: str | None = None, thinking: str | None = None,
               machines: Sequence[str] = (), code: str | None = None, usage: dict | None = None) -> bool:
        """Keep a piece's result, if it is still wanted: the revision is the piece's own, the piece has none yet, and
        its batch is open. Whether it was kept; one that was not is dropped (another computing of it came first).
        ``usage``: what computing it took (``usage_of``), kept with it; None where that is not known."""
        if outcome not in (DONE, FAILED):
            raise ValueError("a result is done or failed")
        now = self._clock()

        def do(db: sqlite3.Connection) -> bool:
            row = db.execute("SELECT p.revision, p.state, b.state AS batch_state FROM pieces p JOIN batches b ON b.id = p.batch"
                             " WHERE p.batch = ? AND p.n = ?", (work.batch, work.n)).fetchone()
            if row is None or row["revision"] != work.revision or row["state"] != WAITING or row["batch_state"] != OPEN:
                return False
            db.execute("INSERT INTO results (batch, n, revision, outcome, value, code, reason, thinking, machines, at, usage)"
                       " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                       (work.batch, work.n, work.revision, outcome, None if value is None else json.dumps(value, ensure_ascii=False),
                        code if outcome == FAILED else None, reason, thinking, json.dumps(list(machines)), now,
                        None if usage is None else json.dumps(usage)))
            db.execute("UPDATE pieces SET state = ? WHERE batch = ? AND n = ?", (outcome, work.batch, work.n))
            self._settle(db, work.batch, now)
            return True

        return self._write(do)

    def strike(self, work: Work, reason: str) -> bool:
        """A failure of the pool itself (an error that is neither a refusal nor a machine yielding): counted, and
        on the ``MOST_STRIKES``-th the piece fails with ``reason``. Whether it failed now."""
        def do(db: sqlite3.Connection) -> int:
            db.execute("UPDATE pieces SET strikes = strikes + 1 WHERE batch = ? AND n = ? AND revision = ? AND state = ?",
                       (work.batch, work.n, work.revision, WAITING))
            row = db.execute("SELECT strikes FROM pieces WHERE batch = ? AND n = ?", (work.batch, work.n)).fetchone()
            return row["strikes"] if row else 0

        if self._write(do) >= MOST_STRIKES:
            return self.commit(work, FAILED, reason=reason, code="pool_error")
        return False

    def yielded(self, batch: str) -> None:
        """A piece of ``batch`` was put back to wait because the pool could not finish it (a machine yielded, the
        front started again)."""
        self._write(lambda db: db.execute("UPDATE batches SET yielded = yielded + 1 WHERE id = ?", (batch,)))

    def _settle(self, db: sqlite3.Connection, batch: str, now: float) -> None:
        """A batch with no piece left to do has ended; one given more to do (a retry) has not."""
        left = db.execute("SELECT COUNT(*) FROM pieces WHERE batch = ? AND state = ?", (batch, WAITING)).fetchone()[0]
        db.execute("UPDATE batches SET ended_at = CASE WHEN ? = 0 THEN COALESCE(ended_at, ?) ELSE NULL END"
                   " WHERE id = ? AND state = ?", (left, now, batch, OPEN))

    # -- the caller's actions

    def _own(self, db_or_none, caller: str, batch: str) -> sqlite3.Row:
        rows = self._read("SELECT * FROM batches WHERE id = ? AND caller = ?", (batch, caller)) if db_or_none is None else \
            db_or_none.execute("SELECT * FROM batches WHERE id = ? AND caller = ?", (batch, caller)).fetchall()
        if not rows:
            raise NotFound(f"no batch {batch} of yours")
        return rows[0]

    def retry(self, caller: str, batch: str, instruction: str | None = None, pieces: Sequence[int] | None = None) -> int:
        """Do the failed pieces again (or those of ``pieces`` that failed), as a new revision of each, with
        ``instruction`` if one is given. The earlier result stays, as what happened. How many were put back."""
        now = self._clock()

        def do(db: sqlite3.Connection) -> int:
            row = self._own(db, caller, batch)
            if row["state"] != OPEN:
                raise ValueError(f"the batch is {row['state']}: it does nothing more")
            settings = json.loads(row["settings"] or "{}")
            repeats = not settings.get("temperature") or settings.get("seed") is not None  # greedy, or sampled from a fixed seed
            if pieces and instruction is None and repeats and db.execute(
                    f"SELECT 1 FROM pieces WHERE batch = ? AND state = ? AND n IN ({','.join('?' * len(pieces))})",
                    (batch, DONE, *pieces)).fetchone():
                raise SameAnswer("the same instruction gives the same answer: to look again for what a finished piece"
                                 " did not find, ask another way (a draft with another instruction)")
            chosen = db.execute("SELECT n, state FROM pieces WHERE batch = ? AND state IN (?, ?)", (batch, FAILED, DONE)).fetchall()
            numbers = [r["n"] for r in chosen if (r["state"] == FAILED and (pieces is None or r["n"] in set(pieces)))
                       or (r["state"] == DONE and pieces and r["n"] in set(pieces))]  # finished ones: named, drawn again
            for n in numbers:
                db.execute("UPDATE pieces SET revision = revision + 1, state = ?, strikes = 0, instruction = COALESCE(?, instruction)"
                           " WHERE batch = ? AND n = ?", (WAITING, instruction, batch, n))
            self._settle(db, batch, now)
            return len(numbers)

        return self._write(do)

    def end(self, caller: str | None, batch: str, why: str) -> None:
        """Cancel a batch (``CANCELLED``, by its caller) or let it expire (``EXPIRED``): nothing more of it is done, and
        what came out before stays."""
        if why not in (CANCELLED, EXPIRED):
            raise ValueError("a batch is ended cancelled or expired")
        now = self._clock()

        def do(db: sqlite3.Connection) -> None:
            if caller is not None:
                self._own(db, caller, batch)
            db.execute("UPDATE batches SET state = ?, ended_at = COALESCE(ended_at, ?) WHERE id = ? AND state = ?",
                       (why, now, batch, OPEN))

        self._write(do)

    def expire_due(self) -> list[str]:
        """Batches whose time to finish has passed with pieces still to do: ended ``EXPIRED``."""
        now = self._clock()
        due = [r["id"] for r in self._read("SELECT id FROM batches WHERE state = ? AND expires_at IS NOT NULL AND expires_at <= ?"
                                          " AND ended_at IS NULL", (OPEN, now))]
        for batch in due:
            self.end(None, batch, EXPIRED)
        return due

    def forget_old(self) -> int:
        """Batches ended long enough ago are deleted, with every piece and result."""
        now = self._clock()

        def do(db: sqlite3.Connection) -> int:
            db.execute("DELETE FROM files WHERE created_at < ?", (now - KEEP_FILE_S,))
            return db.execute("DELETE FROM batches WHERE ended_at IS NOT NULL AND ended_at < ? - CASE trial WHEN 1 THEN ? ELSE ? END",
                              (now, KEEP_TRIAL_S, KEEP_S)).rowcount

        return self._write(do)

    def delete(self, caller: str, batch: str) -> None:
        def do(db: sqlite3.Connection) -> None:
            self._own(db, caller, batch)
            db.execute("DELETE FROM batches WHERE id = ?", (batch,))

        self._write(do)

    # -- looking

    def about(self, caller: str, batch: str) -> dict:
        """A batch: what it is, and its counts as its pieces stand now, followed into the batches that did them again
        (``continued_by``): a piece failed here and done in a later batch is counted done."""
        row = self._own(None, caller, batch)
        counts = {state: 0 for state in (WAITING, *ENDED)}
        used = {"prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0, "pieces": 0}  # of the pieces computed and kept
        for piece in self.results(caller, batch):  # the counts: as the answers that stand now
            counts[piece["state"]] = counts.get(piece["state"], 0) + 1
        for piece in self._own_results(batch).values():  # what this batch computed, whichever answer stands for a piece
            if piece.get("usage"):
                used["pieces"] += 1
                for key in ("prompt_tokens", "completion_tokens", "seconds"):
                    used[key] += piece["usage"][key] or 0
        return {"id": row["id"], "model": row["model"], "instruction": row["instruction"], "shape": json.loads(row["shape"]),
                "settings": json.loads(row["settings"]), "source": row["source"], "trial": bool(row["trial"]),
                "metadata": json.loads(row["metadata"]) if row["metadata"] else None, "start_at": row["start_at"],
                "created_at": row["created_at"], "expires_at": row["expires_at"], "state": row["state"],
                "ended_at": row["ended_at"], "yielded": row["yielded"], "counts": {**counts, "total": sum(counts.values())},
                "usage": {**used, "seconds": round(used["seconds"], 3)},
                "plan": row["plan"], "approval": row["approval"], "weights": row["weights"],
                "continued_by": self._continued_by(caller, batch)}

    def open_batches(self) -> list[str]:
        """Every caller's batches running or waiting for their start, oldest first."""
        return [r["id"] for r in self._read(f"SELECT id FROM batches WHERE {STILL_OPEN} ORDER BY created_at")]

    def batches(self, caller: str) -> list[str]:
        return [r["id"] for r in self._read("SELECT id FROM batches WHERE caller = ? ORDER BY created_at DESC", (caller,))]

    def _continued_by(self, caller: str, batch: str) -> list[str]:
        return [r["batch"] for r in self._read(
            "SELECT DISTINCT p.batch FROM pieces p JOIN batches b ON b.id = p.batch"
            " WHERE b.caller = ? AND p.continues LIKE ? ORDER BY b.created_at", (caller, f"{batch}:%"))]

    def _own_results(self, batch: str) -> dict[int, dict]:
        rows = self._read(
            "SELECT p.n, p.place, p.state, p.revision, r.outcome, r.value, r.code, r.reason, r.thinking, r.machines, r.at, r.usage, b.plan"
            " FROM pieces p JOIN batches b ON b.id = p.batch"
            " LEFT JOIN results r ON r.batch = p.batch AND r.n = p.n AND r.revision = p.revision"
            " WHERE p.batch = ? ORDER BY p.n", (batch,))
        return {r["n"]: {"n": r["n"], "place": r["place"], "state": r["state"], "revision": r["revision"],
                         "value": json.loads(r["value"]) if r["value"] is not None else None, "code": r["code"],
                         "reason": r["reason"], "thinking": r["thinking"],
                         "machines": json.loads(r["machines"]) if r["machines"] else [], "at": r["at"],
                         "usage": json.loads(r["usage"]) if r["usage"] else None,
                         "plan": r["plan"], "batch": batch} for r in rows}

    def results(self, caller: str, batch: str) -> list[dict]:
        """Every piece, in order, followed into the batches that did it again (with another instruction,
        ``draft_retry``), with the answer that stands for it: a later answer takes the place of the one before when it
        found as many fields or more (a failure finds none, and a finished answer stays while the one doing it again has
        not come back), so doing a piece again never loses what was found. Each says which plan and which batch gave
        it, how many answers there are (``tries``) and which of them it is (``used``, counted from 1)."""
        self._own(None, caller, batch)
        own = self._own_results(batch)
        loaded: dict[str, dict[int, dict]] = {batch: own}
        out = []
        for n, chain in self._chains(caller, batch, own).items():
            for where, _ in chain:
                if where not in loaded:
                    loaded[where] = self._own_results(where)
            best, used = chain[0], 1
            for i, (where, at) in enumerate(chain[1:], start=2):
                now_found, best_found = _found(loaded[where][at]), _found(loaded[best[0]][best[1]])
                if (now_found is None and loaded[best[0]][best[1]]["state"] == DONE) or (
                        now_found is not None and best_found is not None and now_found < best_found):
                    continue  # the answer before stands: the new one is not back, or found less
                best, used = (where, at), i
            piece = dict(loaded[best[0]][best[1]])
            piece["n"], piece["place"], piece["held_as"] = n, own[n]["place"], best[1]  # held_as: its number in the batch that holds it
            piece["tries"], piece["used"] = len(chain), used
            out.append(piece)
        return out

    def _chains(self, caller: str, batch: str, own: dict[int, dict]) -> dict[int, list[tuple[str, int]]]:
        """Each piece of ``batch`` and every piece that did it again, in the order they were made: (batch, n)."""
        later = {}  # "batch:n" -> (batch, n) of the piece that does it again
        for r in self._read("SELECT p.batch, p.n, p.continues FROM pieces p JOIN batches b ON b.id = p.batch"
                            " WHERE b.caller = ? AND p.continues IS NOT NULL ORDER BY b.created_at", (caller,)):
            later[r["continues"]] = (r["batch"], r["n"])
        chains = {}
        for n in sorted(own):
            chain, where, at, seen = [(batch, n)], batch, n, set()
            while f"{where}:{at}" in later and (where, at) not in seen:
                seen.add((where, at))
                where, at = later[f"{where}:{at}"]
                chain.append((where, at))
            chains[n] = chain
        return chains

    # -- doing pieces again, another way

    def draft_retry(self, caller: str, batch: str, instruction: str, pieces: Sequence[int] | None = None) -> dict:
        """A proposed plan to do the failed pieces of ``batch`` (or those of ``pieces`` that failed) again with
        ``instruction``: nothing runs until it is started (``create`` with ``plan_id``). What it would do, what it
        replaces, and what differs."""
        about, now = self._own(None, caller, batch), self._clock()
        named = set(pieces) if pieces is not None else None
        failed = [p for p in self.results(caller, batch)
                  if (p["state"] == FAILED and (named is None or p["n"] in named))
                  or (named is not None and p["n"] in named and p["state"] == DONE and isinstance(p["value"], dict)
                      and None in p["value"].values())]  # a finished one with a field not found, when it is named
        if not failed:
            raise ValueError("no failed pieces, nor named ones with a field not found, to do again")
        shape, settings = json.loads(about["shape"]), json.loads(about["settings"])
        approval = self._read("SELECT machines FROM approvals WHERE id = ?", (about["approval"],)) if about["approval"] else []
        machines = json.loads(approval[0]["machines"]) if approval and approval[0]["machines"] else None
        contents = {p["n"]: self.content(caller, p["batch"], p["held_as"]) for p in failed}
        spec = self._spec(about["model"], instruction, shape, settings,
                          [(i, contents[p["n"]]) for i, p in enumerate(failed)], machines, self._weights_of(about["model"]))
        plan = f"plan_{int(now * 1000):012x}{secrets.token_hex(4)}"
        last = {n: chain[-1] for n, chain in self._chains(caller, batch, self._own_results(batch)).items()}
        draft = {"from": batch, "pieces": [p["n"] for p in failed], "instruction": instruction,
                 "after": {str(p["n"]): f"{last[p['n']][0]}:{last[p['n']][1]}" for p in failed}}  # the answers it follows
        self._write(lambda db: db.execute(
            "INSERT INTO plans (id, spec_hash, spec, labels, proposed_by, replaces, state, at, draft) VALUES (?,?,?,?,?,?,?,?,?)",
            (plan, spec_hash(spec), canonical(spec).decode(), json.dumps({str(i): p["place"] for i, p in enumerate(failed)}, ensure_ascii=False),
             caller, about["plan"], "proposed", now, json.dumps(draft, ensure_ascii=False))))
        return {"plan": plan, "replaces": about["plan"], "spec_hash": spec_hash(spec),
                "items": [{"n": p["n"], "place": p["place"], "code": p["code"]} for p in failed],
                "diff": {"instruction": [about["instruction"], instruction]}}

    def _spec(self, model, instruction, shape, settings, items, machines, weights=None) -> dict:
        """The plan's spec. The method names the model's weights where they are known (``weights_of``); where they are
        not, the spec is as it was before weights were named, so a plan made then keeps its hash."""
        method = {"model": model, **({"weights": weights} if weights is not None else {}), "instruction": instruction,
                  "shape": shape, "settings": settings}
        return {"kind": "command" if shape.get("kind") == "command" else "ask",
                "method": method,
                "items": [{"id": n, "inputs": [{"sha256": digest(content, instruction, shape, model, settings, weights)}]} for n, content in items],
                "destination": {"machines": sorted(machines)} if machines is not None else {"scope": "any"}}

    def start_plan(self, caller: str, plan: str, intent: str | None = None) -> str:
        """Start a proposed plan (``draft_retry``): its batch, of the pieces it does again, each continuing the one it
        does again; the same intent again gets the same batch."""
        rows = self._read("SELECT * FROM plans WHERE id = ?", (plan,))
        if not rows or not rows[0]["draft"]:
            raise NotFound(f"no proposed plan {plan}")
        if intent is not None:
            found = self._read("SELECT batch FROM approvals WHERE actor = ? AND intent = ?", (caller, intent))
            if found:
                return found[0]["batch"]
        draft = json.loads(rows[0]["draft"])
        old = self._own(None, caller, draft["from"])
        if rows[0]["state"] != "proposed":
            raise ValueError(f"{plan} is {rows[0]['state']}: it was started, or another took its place")
        by_n = {p["n"]: p for p in self.results(caller, draft["from"])}
        last = {n: chain[-1] for n, chain in self._chains(caller, draft["from"], self._own_results(draft["from"])).items()}
        if any(draft.get("after", {}).get(str(n), f"{last[n][0]}:{last[n][1]}") != f"{last[n][0]}:{last[n][1]}" for n in draft["pieces"]):
            raise ValueError(f"another plan did these pieces again after {plan} was drafted: draft it again from what stands now")
        pieces = [(by_n[n]["place"], self.content(caller, by_n[n]["batch"], by_n[n]["held_as"])) for n in draft["pieces"]]
        approval = self._read("SELECT machines FROM approvals WHERE id = ?", (old["approval"],)) if old["approval"] else []
        machines = json.loads(approval[0]["machines"]) if approval and approval[0]["machines"] else None
        return self.create(caller, old["model"], draft["instruction"], json.loads(old["shape"]), json.loads(old["settings"]), pieces,
                           source=old["source"], intent=intent, replaces=rows[0]["replaces"], machines=machines,
                           continues={i: f"{last[n][0]}:{last[n][1]}" for i, n in enumerate(draft["pieces"])},  # the latest of its answers
                           plan_id=plan)

    def content(self, caller: str, batch: str, n: int) -> str:
        self._own(None, caller, batch)
        rows = self._read("SELECT content FROM pieces WHERE batch = ? AND n = ?", (batch, n))
        if not rows:
            raise NotFound(f"no piece {n} in {batch}")
        return rows[0]["content"]

    # -- files handed in for batches (the OpenAI batch API's)

    def put_file(self, caller: str, filename: str, purpose: str, content: bytes) -> dict:
        found = {"id": "file-" + secrets.token_hex(12), "caller": caller, "filename": filename, "purpose": purpose,
                 "bytes": len(content), "created_at": self._clock()}
        self._write(lambda db: db.execute("INSERT INTO files (id, caller, filename, purpose, bytes, created_at, content)"
                                          " VALUES (?,?,?,?,?,?,?)", (*found.values(), content)))
        return {key: value for key, value in found.items() if key != "caller"}

    def file(self, caller: str, file: str, content: bool = False) -> dict:
        rows = self._read("SELECT id, filename, purpose, bytes, created_at" + (", content" if content else "")
                          + " FROM files WHERE id = ? AND caller = ?", (file, caller))
        if not rows:
            raise NotFound(f"no file {file} of yours")
        return dict(rows[0])

    def files(self, caller: str) -> list[dict]:
        return [dict(r) for r in self._read("SELECT id, filename, purpose, bytes, created_at FROM files WHERE caller = ?"
                                            " ORDER BY created_at DESC", (caller,))]

    def delete_file(self, caller: str, file: str) -> None:
        self.file(caller, file)
        self._write(lambda db: db.execute("DELETE FROM files WHERE id = ? AND caller = ?", (file, caller)))

    def plan(self, caller: str, plan: str) -> dict:
        """A plan of the caller's: what it does (its spec and the spec's hash), its labels, who proposed it, what it
        replaces, its state."""
        rows = self._read("SELECT * FROM plans WHERE id = ?", (plan,))
        row = rows[0] if rows else None
        mine = row is not None and (
            self._read("SELECT 1 FROM approvals WHERE plan = ? AND actor = ? LIMIT 1", (plan, caller))
            or (row["draft"] and self._read("SELECT 1 FROM batches WHERE id = ? AND caller = ?",
                                            (json.loads(row["draft"])["from"], caller))))  # a draft: the batch it does again
        if not mine:
            raise NotFound(f"no plan {plan} of yours")
        return {"id": row["id"], "spec_hash": row["spec_hash"], "spec": json.loads(row["spec"])["spec"],
                "labels": json.loads(row["labels"] or "{}"), "proposed_by": row["proposed_by"], "replaces": row["replaces"],
                "state": row["state"], "at": row["at"]}
