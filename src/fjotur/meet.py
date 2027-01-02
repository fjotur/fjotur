"""The pool's meeting point as a program of its own, on the driver: the one place every machine's units, and the
driver's front and job service, connect to.

    FJOTUR_COORDINATOR=… [FJOTUR_SECRET=…] python -m fjotur.meet --port 47311 \
        [--members DIR [--accept-shared-secret]]

It knows who is here, on which machine, and puts one through to another by name; it computes nothing and decides
nothing. The coordinators (the front, ``c:front``, and the job service, ``c:jobs``) come in with the secret the host
gives them for this run; machines with their credentials (``--members``), or the pool's shared secret while it is
still taken. It runs until its standard input ends (the host closing it) or it is told to stop. Every few seconds it
drops what machines taken out of the pool still have open.
"""

from __future__ import annotations

import argparse
import errno
import os
import pathlib
import signal
import sys
import threading

from .transport import MeetingPoint
from .vouched import PAGE, headers_for

COORDINATOR_VARIABLE = "FJOTUR_COORDINATOR"
SECRET_VARIABLE = "FJOTUR_SECRET"
KEY_VARIABLE = "FJOTUR_KEY"  # the front's entry's, as the host gives it to the front for the same run


def page_relay(token_file: pathlib.Path, vouches: bytes, timeout: float = 90.0):
    """Hand a member's ask to this machine's host (its page interface), under the caller the meeting point gives it and
    with the member's identity as its credential proved it, marked so that the host knows who says it (``vouched``)."""
    import http.client
    import json

    def relay(caller: str, method: str, path: str, body, member: str):
        try:
            data = json.loads(token_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return 503, {"error": "the driver's host is not running", "code": "busy"}
        link = http.client.HTTPConnection("127.0.0.1", int(data["port"]), timeout=timeout)
        try:
            link.request(method, path, None if body is None else json.dumps(body).encode(),
                         {"Host": f"127.0.0.1:{data['port']}", "X-Fjotur-Token": data["token"], "X-Fjotur-Caller": caller, **headers_for(vouches, member, PAGE),
                          "Content-Type": "application/json"})
            answer = link.getresponse()
            return answer.status, json.loads(answer.read() or b"{}")
        except (OSError, ValueError) as e:
            return 502, {"error": f"the driver's host did not answer: {e}", "code": "failed"}
        finally:
            link.close()

    return relay


def entry_side(port: int, key: str, vouches: bytes):
    """Carries the requests of the owner's other machines to the pool's entry on this one; nothing where this version
    has no such thing, and then a machine that asks is told that, as by a driver from before there was."""
    from . import members
    from .member_entry import DriverSide, EntryRequest

    if not members.API_ELSEWHERE:
        return None

    def opened(method: str, path: str, headers: list, length: int) -> EntryRequest:
        return EntryRequest(port, key, method, path, headers, length)

    return DriverSide(opened, vouch=lambda member: headers_for(vouches, member)).serve


DROPS_EVERY_S = 1.0  # how soon a machine taken out of the pool has nothing open here any more


def port_taken(bind: str, port: int) -> str:
    """Why the meeting point cannot listen, said so its owner can find what holds the port. A program that listens on
    one address of this machine only (``tailscale serve --tcp``, which listens on the tailnet's address) keeps every
    address from being taken, and tools such as lsof may not show it."""
    where = "on one of this machine's addresses" if bind in ("0.0.0.0", "::") else f"on {bind}"
    return (f"port {port} is already taken {where}: another program listens there, perhaps on one address only "
            f"(such as `tailscale serve --tcp {port}`, which lsof may not show); stop it, or choose another port for the pool")


def main(argv=None, environ=os.environ) -> None:
    parser = argparse.ArgumentParser(description="The pool's meeting point.")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--allow-non-loopback", action="store_true")
    parser.add_argument("--members", default=None, help="the pool's members folder: each machine comes in by its own credential")
    parser.add_argument("--accept-shared-secret", action="store_true", help="with --members: still take machines on the shared secret")
    parser.add_argument("--every", type=float, default=DROPS_EVERY_S, help="seconds between drops of machines taken out")
    parser.add_argument("--page-token", default=None, help="the driver host's page token file: members' asks are handed to its interface")
    parser.add_argument("--entry-port", type=int, default=None,
                        help=f"the pool's LLM entry on this machine: requests of the owner's other machines are carried to it, with its key ({KEY_VARIABLE})")
    parser.add_argument("--home-network", action="store_true",
                        help="listen on every address of this machine, for the machines on its home network to come to without a tailnet; "
                             "connections from beyond it are closed before anything is read from them")
    args = parser.parse_args(argv)
    coordinator = environ.get(COORDINATOR_VARIABLE, "").encode()
    if not coordinator:
        raise SystemExit(f"{COORDINATOR_VARIABLE} is not set: the front and the job service could not come in")
    secret, key = environ.get(SECRET_VARIABLE, "").encode() or None, environ.get(KEY_VARIABLE, "").strip()
    members = None
    if args.members:
        from .members import Members

        members = Members(pathlib.Path(args.members), shared=secret if args.accept_shared_secret else None)
    elif not secret:
        raise SystemExit(f"{SECRET_VARIABLE} or --members must be given: no machine could come in")
    only_from = None
    if args.home_network:  # every address, not one: the one the router gives this machine may change
        from .reach import on_home_network

        args.bind, args.allow_non_loopback, only_from = "0.0.0.0", True, on_home_network
    try:
        point = MeetingPoint(secret if not members else None, bind=args.bind, port=args.port, allow_non_loopback=args.allow_non_loopback,
                             only_from=only_from,
                             reserved={"front"}, members=members, coordinators={"c:front": coordinator, "c:jobs": coordinator},
                             relay_asks=page_relay(pathlib.Path(args.page_token), coordinator) if args.page_token else None,
                             entry=entry_side(args.entry_port, key, coordinator) if args.entry_port and key else None)
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise
        raise SystemExit(port_taken(args.bind, args.port)) from None
    print(f"MEETING {point.address[1]}", flush=True)
    ended = threading.Event()
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: ended.set())
    threading.Thread(target=lambda: (sys.stdin.read(), ended.set()), daemon=True).start()
    told: set = set()
    while not ended.wait(args.every):
        for name in point.drop_revoked():
            print(f"DROPPED {name}: its machine may no longer come in", flush=True)
        for why in sorted(set(point.turned_away) - told):  # each reason once, when it first happens
            told.add(why)
            print(f"TURNED AWAY a connection: {why}", flush=True)
    point.close()
    print("STOPPED the meeting point", flush=True)


if __name__ == "__main__":
    main()
