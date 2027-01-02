"""Trading a machine's invite for its credential, done by its host rather than by ``fjotur join``.

The trade is the one step of joining that reaches across the network. Done by the command, it is the terminal that
reaches out, and on macOS the terminal is what the system then asks about ("Terminal would like to find devices on
your local network"), which an owner has no reason to allow. So ``fjotur join`` keeps the invite here, readable by its
owner only, and starts the host; the host, which runs inside Fjotur.app on macOS, trades it as it starts, and records
how that went where ``fjotur join`` waits for it. The machine's settings change only once the pool took the invite:
an invite refused leaves a machine already in a pool as it was.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pathlib
import ssl
import time
from typing import Callable

from . import members, snapshot
from .only_the_owners import write_text

PENDING = pathlib.Path("secrets") / "invite.json"  # beside the settings
RESULT = "joining.json"  # beside the settings: how the trade of the invite went, for ``fjotur join``
CREDENTIAL = "secrets/credential.json"


def keep(folder: pathlib.Path, text: str, took: bool = False) -> None:
    """The invite, for the host to trade; how a trade of an earlier one went is forgotten. ``took``: this machine took it
    already, so there is nothing to trade: the host asks the pool whether the machine is still in it (``still_in``)."""
    with _alone(folder):
        members.write_private(folder / PENDING, {"invite": text, **({"took": True} if took else {})})
    (folder / RESULT).unlink(missing_ok=True)


@contextlib.contextmanager
def _alone(folder: pathlib.Path):
    """While the invite kept here is changed, by ``fjotur join`` or by the host: no other changes it meanwhile. The
    system lets go of the lock when a program ends, however it ends."""
    lock = folder / PENDING.with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "a+b") as held:
        if os.name == "nt":
            import msvcrt

            held.seek(0)
            msvcrt.locking(held.fileno(), msvcrt.LK_LOCK, 1)  # (waits, ten seconds at most)
            try:
                yield
            finally:
                held.seek(0)
                msvcrt.locking(held.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(held, fcntl.LOCK_EX)
            yield


def done_with(folder: pathlib.Path, text: str) -> None:
    """The invite ``text`` was traded, or refused: it is no longer kept. Another one given meanwhile stays, to be traded."""
    with _alone(folder):
        if pending(folder) == text:
            (folder / PENDING).unlink(missing_ok=True)


def pending(folder: pathlib.Path) -> str | None:
    try:
        return json.loads((folder / PENDING).read_text(encoding="utf-8"))["invite"]
    except (OSError, ValueError, KeyError):
        return None


def _took(folder: pathlib.Path) -> bool:
    try:
        return json.loads((folder / PENDING).read_text(encoding="utf-8")).get("took") is True
    except (OSError, ValueError):
        return False


def invite_id(text: str) -> str:
    try:
        return str(members.decode_invite(text).get("c", ""))
    except ValueError:  # one kept here that is not whole: told apart all the same, so that what is wrong can be recorded
        return "sha256:" + hashlib.sha256(text.encode()).hexdigest()


def taken(settings: pathlib.Path, text: str) -> dict | None:
    """How the trade of ``text`` went when this machine's host has made it already (its owner stopped waiting for it, and
    the host went on), and the machine is still in that pool; else None. An invite is good once: trading it again would
    be refused, on a machine that is in the pool by it."""
    found, _ = snapshot.read(settings.parent / RESULT)
    if not found or found.get("state") != "joined" or found.get("invite") != invite_id(text):
        return None
    return found if (settings.parent / _credential_path(_text_of(settings))).exists() else None


ASK_AGAIN_S = 2.0  # before a pool that seemed not to know this machine is asked once more


class Known:
    """Whether the pool still knows this machine, by how the host's asks of it end (one every little while). The pool ends
    the connection of a credential it does not know before anything is said (``ssl.SSLError``), as a network that fails
    just then or a driver that is starting again would: so it takes two of those with nothing else between them. A
    driver that is off cannot be reached (another ``OSError``), and says neither that it does nor that it does not."""

    def __init__(self) -> None:
        self._ended = 0
        self.taken_out = False

    def answered(self) -> None:
        self._ended, self.taken_out = 0, False

    def failed(self, error: Exception) -> None:
        self._ended = self._ended + 1 if isinstance(error, ssl.SSLError) else 0
        self.taken_out = self.taken_out or self._ended >= 2


TAKEN_OUT = ("this machine was taken out of its pool: ask for a new invite on the driver (`fjotur invite <this machine's name>` there) "
             "and give it to `fjotur join` here")


def still_in(settings: pathlib.Path, ask: Callable = members.ask_pool, sleep: Callable[[float], None] = time.sleep, tries: int = 2) -> members.Credential:
    """This machine's credential, once the pool has answered to it. ``ValueError`` where the pool does not know it any more
    (the driver took this machine out), ``OSError`` where the pool cannot be reached. The pool ends the connection of a
    credential it does not know before anything is said, as a network that fails just then or a driver that is starting
    again would: so it is asked twice, a moment apart, and what is said of it leaves room for that."""
    body = _text_of(settings)
    credential = members.Credential.from_json(json.loads((settings.parent / _credential_path(body)).read_text(encoding="utf-8")))
    for left in range(tries - 1, -1, -1):
        try:
            ask(_joins(settings) or "", credential)
            return credential
        except ssl.SSLError:
            if not left:
                raise ValueError("the pool does not know this machine any more: it may have been taken out of it. Ask for a new invite "
                                 "(`fjotur invite` on the driver)") from None
            sleep(ASK_AGAIN_S)
    raise AssertionError


def trade(settings: pathlib.Path, text: str, take: Callable = members.take_invite) -> members.Credential:
    """Trade ``text`` for this machine's credential, and only then write it and point the settings at its pool."""
    from .app import set_top

    credential, address = take(text)
    folder = settings.parent
    body = _text_of(settings)
    path_text = _credential_path(body)
    members.write_private(folder / path_text, credential.to_json())
    for key, value in (("machine", credential.machine), ("join", address), ("credential_file", path_text)):
        body = set_top(body, key, json.dumps(value))
    write_text(settings, body)
    done_with(folder, text)
    return credential


def _text_of(settings: pathlib.Path) -> str:
    return settings.read_text(encoding="utf-8-sig") if settings.exists() else ""


def _joins(settings: pathlib.Path) -> str | None:
    import tomllib

    try:
        return tomllib.loads(_text_of(settings)).get("join")
    except tomllib.TOMLDecodeError:
        return None


def _credential_path(body: str) -> str:
    import tomllib

    try:
        return tomllib.loads(body).get("credential_file") or CREDENTIAL
    except tomllib.TOMLDecodeError:
        return CREDENTIAL


def record(folder: pathlib.Path, text: str, state: str, **said) -> None:
    snapshot.write(folder / RESULT, {"invite": invite_id(text), "state": state, **said})


ASKING_S = 30.0  # kept off the local network longer than this: no one is answering a question, it was answered "no"


def until_joined(settings: pathlib.Path, say, *, take: Callable = members.take_invite, sleep=time.sleep,
                 blocked: Callable[[], bool] = lambda: False, clock=time.monotonic,
                 every: float = 3.0, most_every: float = 15.0, turn: Callable[[], None] = lambda: None,
                 ask: Callable = members.ask_pool) -> None:
    """For the host as it starts: trade an invite kept here, trying again while the pool cannot be reached; return once
    there is none to trade. Why it cannot is recorded for ``fjotur join`` to say in its owner's language: ``asking``
    (the system keeps it off the local network, as while its owner has not yet answered whether it may be on it),
    ``denied`` (kept off for longer than an answer takes: its owner said no once, and is not asked again), or
    ``unreachable`` (on the network, and the driver is not answering: it may be off, or on another network).
    ``blocked``: whether the system keeps this program off the local network. An invite the pool refused is said, and
    the host waits here for another rather than starting without a pool."""
    folder, wait, told, kept_off_since = settings.parent, every, None, None
    while (text := pending(folder)) is not None:
        turn()
        try:
            if _took(folder):
                credential = still_in(settings, ask, sleep)
                done_with(folder, text)
            else:
                credential = trade(settings, text, take)
        except ValueError as e:  # used up, ended, not this pool's: trying again changes nothing
            record(folder, text, "refused", why=str(e))
            done_with(folder, text)
            if (folder / _credential_path(_text_of(settings))).exists():  # still in the pool it was in: it goes on there
                say(f"JOINING refused: {e}; this machine stays in the pool it is in")
                wait, told = every, None
                continue  # (to another invite, where one was given meanwhile; else there is none, and it goes on)
            say(f"JOINING refused: {e}; waiting for another invite (`fjotur join`)")
            while pending(folder) is None:
                turn()
                sleep(most_every)
            wait, told = every, None
            continue
        except OSError as e:
            address = members.decode_invite(text).get("a", "the pool's driver")
            if blocked():
                kept_off_since = kept_off_since if kept_off_since is not None else clock()
                reason = "asking" if clock() - kept_off_since < ASKING_S else "denied"
            else:
                kept_off_since, reason = None, "unreachable"
            record(folder, text, "trying", reason=reason, driver=address, why=f"cannot reach {address}: {e}")
            if reason != told:
                say(f"JOINING {reason}: cannot reach the pool's driver at {address} ({e})")
            told = reason
            sleep(wait)
            wait = min(wait * 2, most_every)
            continue
        record(folder, text, "joined", pool=credential.pool, machine=credential.machine)
        say(f"JOINED pool {credential.pool} as {credential.machine}")
        named, used = members.decode_invite(text).get("a"), _joins(settings)
        if used and used != named:
            say(f"the driver is reached at {used}: its name, {named}, cannot be looked up here. If the router gives the driver "
                "another address, join again, or have the router keep that address for it")
