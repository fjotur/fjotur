"""Who a request to the front's entry is for, where someone else sends it: a member of the pool whose question the
driver's host hands on with the pool's own key.

The key says only that whoever sends a request may ask. A name beside it is a claim, and anything on this machine
that holds the key could make it. What is kept of a member's conversations is that member's alone (``starts``), so the
front takes a member's identity only with a mark over it that the host can make and a holder of the key cannot: it is
made with this run's secret between the host and the programs it starts (``FJOTUR_COORDINATOR``), which is in no file.

The identity is that of the member's credential (``members.Credential.identity``), as the meeting point proved it, and
not its machine's name: a name can be given to another machine once the one that had it was taken out.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Mapping

MEMBER_HEADER, MARK_HEADER = "X-Fjotur-Member", "X-Fjotur-Vouched"
KEY_HOLDER = "key"  # whoever asks with the pool's key and is vouched for by nobody: one caller, however many people hold it
MEMBER = re.compile(r"^m:[A-Za-z0-9_-]{1,64}$")


# Whom a mark is made for: one shown to the page is of no use at the front's entry, nor the other way.
ENTRY, PAGE = "entry", "page"


class NotVouched(Exception):
    """A member is named, and nothing shows that the host named it."""


def _mark(secret: bytes, member: str, to: str) -> str:
    return hmac.new(secret, f"fjotur {to} asks for the member\0{member}".encode(), hashlib.sha256).hexdigest()


def headers_for(secret: bytes, member: str, to: str = ENTRY) -> dict[str, str]:
    """What the host sends beside the key with a request of this member's (its identity, ``m:<id>``)."""
    return {MEMBER_HEADER: member, MARK_HEADER: _mark(secret, member, to)}


def caller_in(headers: Mapping[str, str], secret: bytes | None, here: str = ENTRY) -> str:
    """Who a request that carries the pool's key is for. A member with no mark, or another's, is refused, not taken for
    the key's holder: the member's conversations would be kept with the owner's, and nobody would see it."""
    member = headers.get(MEMBER_HEADER)
    if member is None:
        return KEY_HOLDER
    if (not secret or not MEMBER.match(member)
            or not hmac.compare_digest(_mark(secret, member, here).encode(), (headers.get(MARK_HEADER) or "").encode())):
        raise NotVouched("a member is named only by this pool's own host")
    return member
