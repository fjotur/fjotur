"""Says who is no longer a member of the pool, so that nothing goes on for them and nothing is kept of what they asked.

A machine is taken out by a file in the members' folder (``members.remove``: by the owner, or the machine itself
leaving), and one that joins again gets a new credential in the place of the old. The front, which keeps the
conversations, does not read that folder. The host looks every second."""

from __future__ import annotations

from collections.abc import Callable, Collection


class TakenOut:
    def __init__(self, members: Callable[[], Collection[str] | None], gone: Callable[[list[str]], None]):
        """``members``: the identities that may come in now; None where the list cannot be read just now. ``gone``: told
        those that no longer may, once each."""
        self._members, self._gone = members, gone
        self._known: frozenset[str] | None = None

    def look(self) -> None:
        now = self._members()
        if now is None:
            return
        now, before = frozenset(now), self._known
        self._known = now
        if before is not None and before - now:
            self._gone(sorted(before - now))
