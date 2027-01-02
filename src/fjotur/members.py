"""Who may come into the pool: each machine with a credential of its own, given out once for an invite.

On the driver, in one folder (kept like any secret: only its owner can read it):

    members.json      the credentials given out, and the pool's id: written by ``fjotur pool create`` (the pool and
                      the driver's own credential), then only by the meeting point's process
    invites/<id>.json one invite each, written by ``fjotur invite``: the machine it is for, its one-time key, when it ends
    revoked/<machine> one file a machine taken out (``fjotur pool remove``, or the machine leaving)

So every file has one writer. A connection says who it is by its identity in the encrypted handshake, and holds that
identity's secret:

    m:<id>   a member machine, by its credential
    j:<id>   a machine joining with an invite: it may only ask for its credential
    <name>   the pool's one shared secret, from before machines had credentials of their own; taken only while
             ``shared`` is given, and never for a machine that has a credential

A credential is a secret of its own per machine (TLS with a pre-shared key, as before): it says which machine, it can
be taken back, and the meeting point holds who is who. It is not signed: what has to be signed later (a list of
standby drivers that other machines check) needs keys of another kind, and the format says its version for that.
"""

from __future__ import annotations

import dataclasses
import ipaddress
import json
import os
import pathlib
import re
import secrets
import threading
import time
import unicodedata
from typing import Callable

NAME = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
# A machine's own name has no '.': its units are <machine>.<unit>, so a machine called "lab" must not be able to
# say it is a unit of one called "lab.gpu".
MACHINE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
# A unit is known in the pool as <machine>.<unit>, and the meeting point takes names of 64 characters at most: a new
# machine's name leaves room for a unit's name of up to 12 (``programs``, ``commands``). One named before this keeps
# its name.
UNIT_NAME_ROOM = 13
MACHINE_NAME_MOST = 64 - UNIT_NAME_ROOM
FORMAT = 1
# What a member may do, by the role its invite gave it; decided on the driver, never by the member.
# owner: a machine of the pool's own owner (every machine of a personal pool); supplier: one lent in by someone else.
# sees_content: may be given work that holds what is asked, a model's layers or a helper's text or a command job. A
# device that computes part of a model sees what is asked half-way through, from which most of it can be read back,
# and a helper reads the whole of it; so a machine lent in by someone else is given none of it, whatever is set
# elsewhere, until there is a way for it to help without seeing what is asked (docs/privacy.md).
ROLES = {"owner": frozenset({"sees_pool", "asks", "sees_content"}), "supplier": frozenset()}
# Whether the owner's other machines may ask the pool's API at their own address at all, in this version. This one word
# is the whole switch: without it no machine is let ask, none opens the address, the driver says to nobody that there is
# such a thing, and neither its page nor its terminal has a switch. (Whose computer an invite is for is asked either
# way: it also decides whether that computer is given what is asked.)
# (What the documents say of it is taken out beside it.)
API_ELSEWHERE = True
SUPPLIER_WHY = "lent in by someone else: it is given no work that holds what is asked, so it does not run any yet"


def sees_content(role: str | None) -> bool:
    """Whether a machine of this role may be given work that holds what is asked (one that joined before roles: an owner)."""
    return "sees_content" in ROLES.get(role or "owner", frozenset())


@dataclasses.dataclass(frozen=True)
class Credential:
    id: str
    machine: str
    secret: str
    pool: str
    role: str = "owner"  # as the driver gave it: for the machine's own page to show; the driver decides by its own list

    def identity(self) -> str:
        return f"m:{self.id}"

    def to_json(self) -> dict:
        return {"v": FORMAT, "id": self.id, "machine": self.machine, "secret": self.secret, "pool": self.pool, "role": self.role}

    @staticmethod
    def from_json(data: dict) -> "Credential":
        if data.get("v") != FORMAT:
            raise ValueError(f"a credential of format {data.get('v')!r}; this reads {FORMAT}")
        return Credential(data["id"], data["machine"], data["secret"], data["pool"], data.get("role", "owner"))


def write_private(path: pathlib.Path, data: dict) -> None:
    """Written whole, readable by its owner only."""
    write_private_text(path, json.dumps(data))


def write_private_text(path: pathlib.Path, text: str) -> None:
    """Written whole, readable by its owner only."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.{secrets.token_hex(4)}.part")
    fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(part, path)


def _read(path: pathlib.Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def create(folder: pathlib.Path) -> str:
    """A new pool: its id, written once (``fjotur pool create``)."""
    existing = _read(folder / "members.json")
    if existing:
        return existing["pool"]
    pool = secrets.token_hex(8)
    write_private(folder / "members.json", {"v": FORMAT, "pool": pool, "members": {}})
    for part in ("invites", "revoked"):
        (folder / part).mkdir(parents=True, exist_ok=True)
    return pool


def own(folder: pathlib.Path, machine: str, clock: Callable[[], float] = time.time) -> Credential:
    """The driver's own credential, so the units it lends come in the way every other machine's do. Written with the
    pool (``fjotur pool create``), before its meeting point runs: ``members.json`` still has one writer at a time."""
    if not MACHINE.match(machine):
        raise ValueError(f"a machine's name is letters, digits, '_', '-', starting with a letter or digit: {machine!r}")
    data = _read(folder / "members.json")
    if not data:
        raise ValueError(f"no pool in {folder}: `fjotur pool create` first")
    credential = Credential(secrets.token_hex(8), machine, secrets.token_urlsafe(32), data["pool"], "owner")
    data["members"] = {k: v for k, v in data["members"].items() if v["machine"] != machine}
    data["members"][credential.id] = {"machine": machine, "secret": credential.secret, "issued": clock(), "role": "owner"}
    write_private(folder / "members.json", data)
    return credential


# Long enough to walk to the other machine and paste it; short, because the way in stays open while an invite lives.
INVITE_HOURS = 1.0


def invite(folder: pathlib.Path, machine: str, address: str, hours: float | None = None, clock: Callable[[], float] = time.time,
           role: str = "owner", ip: str | None = None) -> str:
    """An invite for one machine, by the name it will have and the role it will have: a one-time key that ends in
    ``hours``, an hour unless said. ``ip``: the address behind ``address``'s name now, for a machine that cannot look
    such a name up (``reach.behind_name``)."""
    hours = INVITE_HOURS if hours is None else hours
    if not MACHINE.match(machine):
        raise ValueError(f"a machine's name is letters, digits, '_', '-', starting with a letter or digit: {machine!r}")
    if len(machine) > MACHINE_NAME_MOST:
        raise ValueError(f"a machine's name is {MACHINE_NAME_MOST} characters at most, so that its units' names fit: "
                         f"{machine!r} has {len(machine)}")
    if role not in ROLES:
        raise ValueError(f"no role {role!r}: one of {', '.join(ROLES)}")
    pool = (_read(folder / "members.json") or {}).get("pool")
    if not pool:
        raise ValueError(f"no pool in {folder}: `fjotur pool create` first")
    # A machine taken out stays out until this invite is used: its old credential is still in members.json, and
    # taking the mark away now would let that credential in again. Joining replaces it, then takes the mark away.
    code, key = secrets.token_hex(6), secrets.token_urlsafe(24)
    path = folder / "invites" / f"{code}.json"
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"machine": machine, "key": key, "ends": clock() + hours * 3600, "role": role, "entry": role == "owner" and API_ELSEWHERE}, f)
    return encode_invite({"a": address, "c": code, "k": key, "m": machine, "p": pool, **({"i": ip} if ip else {})})


INVITE = "fj1."  # what an invite starts with: the app's own, and the version of what follows


def encode_invite(data: dict) -> str:
    import base64

    return INVITE + base64.urlsafe_b64encode(json.dumps(data, separators=(",", ":")).encode()).decode().rstrip("=")


def decode_invite(text: str) -> dict:
    import base64

    if not text.startswith(INVITE):
        raise ValueError(f"not an invite to a fjotur pool (it starts with {INVITE})")
    body = text[len(INVITE):]
    try:
        invite = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        whole = all(isinstance(invite[key], str) and invite[key] for key in ("a", "c", "k", "m", "p"))
        if whole and invite.get("i") is not None:  # the address behind the driver's name: an address, or not as it was made
            whole = isinstance(invite["i"], str) and bool(ipaddress.ip_address(invite["i"]))
    except (ValueError, KeyError, TypeError):
        whole = False
    if not whole:
        raise ValueError(f"this invite is not whole, or a letter of it is wrong: copy all of it, from {INVITE} to its end")
    return invite


def remove(folder: pathlib.Path, machine: str) -> None:
    """Take a machine out: its credentials no longer let it in, the meeting point drops what it has open, and the
    invites for it not used yet end (one made after this takes it back in, once it is used)."""
    if not NAME.match(machine) or machine in (".", ".."):
        raise ValueError(f"no machine {machine!r}")
    (folder / "revoked").mkdir(parents=True, exist_ok=True)
    (folder / "revoked" / machine).touch()
    (folder / "entry" / machine).unlink(missing_ok=True)
    for path in (folder / "invites").glob("*.json") if (folder / "invites").exists() else ():
        if (_read(path) or {}).get("machine") == machine:
            path.unlink(missing_ok=True)


def entry_machines(folder: pathlib.Path) -> set[str]:
    """The machines whose programs may ask the pool's LLM entry: a mark each, so that the host turns one on or off while
    the meeting point writes the list of members."""
    try:
        return {p.name for p in (folder / "entry").iterdir()}
    except FileNotFoundError:
        return set()


def entry_for(folder: pathlib.Path, machine: str, on: bool) -> None:
    if not MACHINE.match(machine):
        raise ValueError(f"no machine {machine!r}")
    if on:
        (folder / "entry").mkdir(parents=True, exist_ok=True)
        (folder / "entry" / machine).touch()
    else:
        (folder / "entry" / machine).unlink(missing_ok=True)


class Members:
    """The meeting point's view of who may come in (``Keys``), and the one writer of ``members.json``."""

    def __init__(self, folder: pathlib.Path, shared: bytes | None = None, clock: Callable[[], float] = time.time):
        self.folder, self.shared, self.clock = folder, shared, clock
        self._joining = threading.Lock()  # each connection is greeted on a thread of its own

    def _members(self) -> dict:
        return (_read(self.folder / "members.json") or {}).get("members", {})

    def known(self) -> bool:
        """Whether the list of members can be read now, and holds any."""
        try:
            return bool(self._members())
        except (OSError, ValueError):
            return False

    def revoked_machines(self) -> set[str]:
        folder = self.folder / "revoked"
        return {p.name for p in folder.iterdir()} if folder.exists() else set()

    def identities(self) -> set[str] | None:
        """Those of the members that are not taken out; None where the list cannot be read now, or is not there."""
        try:
            members, out = self._members(), self.revoked_machines()
        except (OSError, ValueError):
            return None
        return {f"m:{found}" for found, member in members.items() if member["machine"] not in out} if members else None

    def machine_of(self, identity: str) -> str | None:
        """The machine a member identity stands for, while it is not taken out."""
        if not identity.startswith("m:"):
            return None
        member = self._members().get(identity[2:])
        if member is None or member["machine"] in self.revoked_machines():
            return None
        return member["machine"]

    def credentialed(self, machine: str) -> bool:
        return any(m["machine"] == machine for m in self._members().values())

    def secret_for(self, identity: str) -> bytes | None:
        if identity.startswith("m:"):
            return self._members()[identity[2:]]["secret"].encode() if self.machine_of(identity) else None
        if identity.startswith("j:"):
            wanted = self._invite(identity[2:])
            return wanted["key"].encode() if wanted else None
        # The shared secret: only while it is still taken, and never in the name of a machine that has a credential.
        if self.shared and NAME.match(identity) and not self.credentialed(identity.split(".")[0]):
            return self.shared
        return None

    def _invite(self, code: str) -> dict | None:
        if not re.match(r"^[0-9a-f]{12}$", code):
            return None
        found = _read(self.folder / "invites" / f"{code}.json")
        if not found or found["ends"] < self.clock():
            return None  # (taking a machine out deletes the invites made for it before)
        return found

    def join(self, identity: str) -> Credential:
        """The credential for an invite, given out once: the invite is used up by it."""
        code = identity[2:]
        with self._joining:
            wanted = self._invite(code)
            if wanted is None:
                raise ValueError("the invite is used up, has ended, or never was")
            try:  # used up first, so two connections with one invite cannot both get a credential
                os.replace(self.folder / "invites" / f"{code}.json", self.folder / "invites" / f"{code}.used")
            except FileNotFoundError:
                raise ValueError("the invite is used up, has ended, or never was") from None
            data = _read(self.folder / "members.json")
            role = wanted.get("role", "owner")
            credential = Credential(secrets.token_hex(8), wanted["machine"], secrets.token_urlsafe(32), data["pool"], role)
            data["members"] = {k: v for k, v in data["members"].items() if v["machine"] != wanted["machine"]}  # joining again replaces
            data["members"][credential.id] = {"machine": credential.machine, "secret": credential.secret, "issued": self.clock(), "role": role}
            write_private(self.folder / "members.json", data)
            # Whoever made the invite chose this machine as their own, which asks the pool's entry; an invite of a version
            # before that was so says nothing of it, and then it does not.
            entry_for(self.folder, credential.machine, role == "owner" and wanted.get("entry") is True)
            (self.folder / "revoked" / credential.machine).unlink(missing_ok=True)  # its old credential is gone now
            return credential

    def role_of(self, identity: str) -> str | None:
        """The role a member identity has (one that joined before roles were kept is an owner), while it is not taken out."""
        if self.machine_of(identity) is None:
            return None
        return self._members().get(identity[2:], {}).get("role", "owner")

    def machines(self) -> list[str]:
        """The machines that have a credential and are not taken out, by name."""
        out = self.revoked_machines()
        return sorted({m["machine"] for m in self._members().values()} - out)

    def role_of_machine(self, machine: str) -> str | None:
        """The role of a machine by its name, while it is not taken out."""
        found = [m.get("role", "owner") for m in self._members().values() if m["machine"] == machine]
        return found[0] if found and machine not in self.revoked_machines() else None

    def may(self, identity: str, what: str) -> bool:
        return what in ROLES.get(self.role_of(identity) or "", frozenset())

    def may_use_entry(self, identity: str) -> bool:
        """Whether this machine may ask the pool's LLM entry from its own programs: its role asks, and the pool's owner
        turned it on for it (a machine that joined before there was such a thing has it off). Raises ``OSError`` or
        ``ValueError`` where that cannot be looked up."""
        machine = self.machine_of(identity)
        return API_ELSEWHERE and machine is not None and self.may(identity, "asks") and machine in entry_machines(self.folder)

    def leave(self, identity: str) -> None:
        machine = self.machine_of(identity)
        if machine:
            remove(self.folder, machine)

    def machines(self) -> set[str]:
        """The machines that are members now, by their own names (the driver has no credential of its own, and is not one)."""
        return {member["machine"] for member in self._members().values()} - self.revoked_machines()

    def names(self) -> dict[str, str]:
        """The names people gave machines to be shown by (``names.json``), by the machine's own name."""
        found = _read(self.folder / "names.json") or {}
        return {k: v for k, v in found.items() if isinstance(k, str) and isinstance(v, str)}

    def name(self, identity: str, machine: str, shown: str, driver: str | None = None) -> str | None:
        """Give ``machine`` a name to be shown by, asked by ``identity``: a machine names itself, a machine whose role sees
        the pool names any (the driver among them: ``driver``, its machine name, which has no credential of its own).
        The machine's own name, its credential and its membership stay as they are. An empty name takes the shown one
        away (the machine is shown by its own name again). The name kept, or None."""
        asker = self.machine_of(identity)
        if asker is None:
            raise ValueError("not a member of this pool")
        if machine != asker and not self.may(identity, "sees_pool"):
            raise ValueError("a machine of this role names only itself")
        return self.name_by_owner(machine, shown, driver)

    def name_by_owner(self, machine: str, shown: str, driver: str | None = None) -> str | None:
        """``name`` as the pool's owner gives it on the driver, whose host keeps this folder: any machine of the pool."""
        if not isinstance(machine, str) or not MACHINE.match(machine) or not (
                self.credentialed(machine) or machine in self.names() or machine == driver):
            raise ValueError(f"no machine {machine!r} in this pool")
        shown = shown_name(shown)
        with self._joining:
            names = self.names()
            if shown:
                names[machine] = shown
            else:
                names.pop(machine, None)
            write_private(self.folder / "names.json", names)
        return shown or None


SHOWN_MOST = 40


def shown_name(text) -> str:
    """A name to show a machine by, as given: trimmed, at most ``SHOWN_MOST`` characters, none of them a control
    character (a line break, an escape); empty takes it away."""
    if not isinstance(text, str):
        raise ValueError("a name to show is text")
    text = unicodedata.normalize("NFC", text).strip()
    if len(text) > SHOWN_MOST:
        raise ValueError(f"a name to show is at most {SHOWN_MOST} characters")
    if any(unicodedata.category(c).startswith("C") for c in text):
        raise ValueError("a name to show has no control characters")
    return text


def ask(address: tuple[str, int], identity: str, secret: str, message: dict, timeout: float = 20.0) -> dict:
    """One question to the meeting point under an identity (an invite's, or a member's), and its answer."""
    import socket

    from .link import MAX_MESSAGE_DEFAULT, _context, _Link

    raw = socket.create_connection(address, timeout=timeout)
    link = _Link(_context(secret.encode(), server=False, identity=identity).wrap_socket(raw), MAX_MESSAGE_DEFAULT)
    from . import wire

    try:
        link.send({**wire.hello_versions(), **message})  # the versions of the protocol this program speaks, with every question
        return link.receive()
    finally:
        link.close()


def take_invite(text: str) -> tuple[Credential, str]:
    """Trade an invite for this machine's credential; also the meeting point's address, as this machine reaches it: by
    the driver's name, or, where that name cannot be looked up here (``something.local`` in a container, or on a Linux
    machine that resolves no such names), by the address the invite says was behind it."""
    invite_data = decode_invite(text)
    address = invite_data["a"]
    host, _, port = address.rpartition(":")
    import socket
    import ssl

    def traded(at: str) -> dict:
        return ask((at, int(port)), f"j:{invite_data['c']}", invite_data["k"], {"join": True})

    try:
        try:
            answer = traded(host)
        except socket.gaierror:  # the name was not found, so nothing was asked yet and the invite is as good as it was
            if not invite_data.get("i"):
                raise
            answer, address = traded(invite_data["i"]), f"{invite_data['i']}:{port}"
    except ssl.SSLError:
        # An invite used up, ended, or taken back is answered like a wrong key: nothing tells it apart from outside.
        raise ValueError("the pool did not take the invite: it is used up, has ended, or is not this pool's") from None
    if "credential" not in answer:
        raise ValueError(f"the pool did not take the invite: {answer.get('refused', answer)}")
    return Credential.from_json(answer["credential"]), address


def ask_pool(address: str, credential: Credential, report: dict | None = None, timeout: float = 20.0) -> dict:
    """What the pool says to this machine: the models it serves (``models``), this machine's role (``role``), the
    driver's name (``driver``), and, to a member whose role may see it, the pool as its driver sees it (``pool``).
    ``report``: what this machine's host says of it at the same time."""
    host, _, port = address.rpartition(":")
    answer = ask((host, int(port)), credential.identity(), credential.secret, {"models": True, **({"report": report} if report else {})}, timeout)
    if "models" not in answer:
        raise ValueError(answer.get("refused", "the meeting point did not say which models the pool serves"))
    return answer


def pool_models(address: str, credential: Credential, timeout: float = 20.0, report: dict | None = None) -> list | None:
    """The models the pool serves (each its name and catalog fingerprint), as its front last said them; None when it
    has not said yet."""
    return ask_pool(address, credential, report, timeout)["models"]


def relay_asks(address: str, credential: Credential, caller: str, method: str, path: str, body=None, timeout: float = 100.0):
    """An ask (or a question about one) to the pool's models, by way of the meeting point to the driver's host:
    ``(status, answer)`` as that host gave them."""
    host, _, port = address.rpartition(":")
    said = ask((host, int(port)), credential.identity(), credential.secret,
               {"asks": {"caller": caller, "method": method, "path": path, "body": body}}, timeout)
    if "status" not in said:
        raise ValueError(said.get("refused", "the meeting point did not hand the ask on"))
    return int(said["status"]), said.get("answer") or {}


def name_machine(address: str, credential: Credential, machine: str, shown: str) -> dict:
    """Ask the pool's meeting point to show ``machine`` by ``shown`` (empty: by its own name again)."""
    host, _, port = address.rpartition(":")
    return ask((host, int(port)), credential.identity(), credential.secret, {"display_name": shown, "machine": machine})


def leave_pool(address: str, credential: Credential) -> dict:
    host, _, port = address.rpartition(":")
    return ask((host, int(port)), credential.identity(), credential.secret, {"leave": True})
