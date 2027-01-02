"""What this process's group may have of a Linux machine: a container's ``--memory`` and ``--cpus``, or a systemd
service's ``MemoryMax``, ``MemoryHigh`` and ``CPUQuota``.

``/proc/meminfo`` tells of the whole machine whatever the group may have of it, and a process that takes more than its
group may is killed. The kernel keeps the limits as files, in one tree of groups (cgroup v2) or one for each kind of
thing limited (v1); a limit on any group above holds too, so each is looked at up to the top of what is seen from
here (inside a container, the container's own group). They are read at every look: an owner can change them while
the host runs (``docker update``).
"""

from __future__ import annotations

import dataclasses
import pathlib


@dataclasses.dataclass(frozen=True)
class MemoryLimit:
    limit_bytes: int  # the least any group from this one up may have
    left_bytes: int  # what the nearest to its limit may still take: file cache, which the kernel gives back, not counted
    stalls: pathlib.Path | None = None  # v2: the file saying how long this group's own programs waited for memory


class CgroupLimits:
    def __init__(self, proc: pathlib.Path = pathlib.Path("/proc"), root: pathlib.Path = pathlib.Path("/")):
        """``proc``, ``root``: where the kernel's files and the mounted trees are (a test's own, in a test)."""
        self._proc, self._root = proc, root
        self._places: dict[str, tuple[int, list[pathlib.Path]]] | None = None
        self.unsure = False  # whether, when memory was last asked for, a limit or what is left of it could not be read

    # -- where this process's groups are --------------------------------------------------------------------------

    def _groups(self, kind: str) -> tuple[int, list[pathlib.Path]]:
        """The version of the tree that limits ``kind`` ("memory", "cpu"), and this process's group in it with each
        above it, nearest first."""
        if self._places is None:
            try:
                self._places = self._find()
            except (OSError, ValueError, IndexError):  # not Linux as we know it, or not read just now: looked for again next time
                return 0, []
        return self._places.get(kind, (0, []))

    def _find(self) -> dict[str, tuple[int, list[pathlib.Path]]]:
        paths = {}  # the kinds a tree limits ("" for v2's one tree) -> this process's group in it
        for line in (self._proc / "self" / "cgroup").read_text().splitlines():
            _, kinds, path = line.split(":", 2)
            for kind in kinds.split(","):
                paths[kind] = path
        found = {}
        for line in (self._proc / "self" / "mountinfo").read_text().splitlines():
            before, _, after = line.partition(" - ")
            within, at = (_unescaped(word) for word in before.split()[3:5])
            system, _, options = after.split(" ", 2)
            if system == "cgroup2" and "" in paths:
                for kind in ("memory", "cpu"):
                    # A machine with both keeps a kind in one of them; v1's, where it is mounted, is the one that limits it.
                    found.setdefault(kind, (2, self._up(at, within, paths[""])))
            elif system == "cgroup":
                for kind in {"memory", "cpu"} & set(options.replace(",", " ").split()) & set(paths):
                    found[kind] = (1, self._up(at, within, paths[kind]))
        return found

    def _up(self, at: str, within: str, path: str) -> list[pathlib.Path]:
        """The group ``path`` where its tree is mounted (``at`` shows the tree from ``within`` down) and each above it.
        A path that is not under what is mounted (a container shown its own group only): what is mounted is the group."""
        top = self._root / at.lstrip("/")
        under = path[len(within.rstrip("/")):].strip("/") if path == within or path.startswith(within.rstrip("/") + "/") else ""
        here = top / under
        if ".." in pathlib.PurePosixPath(under).parts or not here.is_dir():
            here = top
        return [here, *(p for p in here.parents if p == top or top in p.parents)] if here != top else [top]

    # -- what they say --------------------------------------------------------------------------------------------

    def memory(self) -> MemoryLimit | None:
        """None where no group from this one up is limited."""
        version, groups = self._groups("memory")
        limits, left = [], []
        self.unsure = not groups
        for group in groups:
            for limit, used in (self._memory_v2(group) if version == 2 else self._memory_v1(group)):
                limits.append(limit)
                left.append(max(0, limit - used))
        return MemoryLimit(min(limits), min(left), groups[0] / "memory.pressure" if version == 2 else None) if limits else None

    def _memory_v2(self, group: pathlib.Path):
        # memory.high does not kill: past it the kernel holds the group's programs back until they give memory back,
        # which a model cannot. Swap has a limit of its own (memory.swap.max) and adds nothing to what is memory.
        limit = min((n for n in (_number(group / "memory.max"), _number(group / "memory.high")) if n is not None), default=None)
        used = _number(group / "memory.current")
        if limit is None or used is None:
            self.unsure = self.unsure or limit is not None
            return
        said = _said(group / "memory.stat")
        given_back = sum(said.get(name, 0) for name in ("active_file", "inactive_file", "slab_reclaimable"))
        yield limit, max(0, used - given_back)

    def _memory_v1(self, group: pathlib.Path):
        said = _said(group / "memory.stat")
        given_back = sum(said.get(name, 0) for name in ("total_active_file", "total_inactive_file"))
        # memsw is memory and swap together: with something already swapped out, it can be the nearer of the two.
        for kind in ("memory", "memory.memsw"):
            limit, used = _number(group / f"{kind}.limit_in_bytes"), _number(group / f"{kind}.usage_in_bytes")
            if limit is not None and limit < NO_LIMIT and used is None:
                self.unsure = True
            elif limit is not None and used is not None and limit < NO_LIMIT:
                yield limit, max(0, used - given_back)

    def processors(self) -> float | None:
        """How many processors' time the group may use (``--cpus 1.5``: 1.5); None where that is not limited."""
        version, groups = self._groups("cpu")
        shares = []
        for group in groups:
            if version == 2:
                words = (_text(group / "cpu.max") or "").split()
                quota, period = (words + ["100000"])[:2] if words else ("max", "100000")
            else:
                quota, period = _text(group / "cpu.cfs_quota_us") or "-1", _text(group / "cpu.cfs_period_us") or "100000"
            if quota.isdigit() and period.isdigit() and int(period):  # ("max", "-1": not limited)
                shares.append(int(quota) / int(period))
        return min(shares) if shares else None


NO_LIMIT = 1 << 60  # v1 says "no limit" as the most its counter holds, less than a page short of 2^63


def whole_processors(count: int, share: float | None) -> int:
    """How many of ``count`` processors to give threads to where a group may use ``share`` of them: whole ones only.
    The threads of one product wait for each other, so one more than there is time for holds up all of them."""
    return count if share is None else max(1, min(count, int(share)))


def processors_here(count: int | None) -> int | None:
    """``count`` processors, or the fewer this process's group may use; as given on a system with no such groups."""
    import sys

    return count if count is None or sys.platform != "linux" else whole_processors(count, CgroupLimits().processors())


def _unescaped(word: str) -> str:
    """A path as ``mountinfo`` writes it: a space, a tab, a line's end and a backslash as three octal digits."""
    for code, char in (("\\040", " "), ("\\011", "\t"), ("\\012", "\n"), ("\\134", "\\")):
        word = word.replace(code, char)
    return word


def _text(path: pathlib.Path) -> str | None:
    try:
        return path.read_text().strip()
    except (OSError, ValueError):  # the top of the tree has no limits, and a kernel can be without a file
        return None


def _number(path: pathlib.Path) -> int | None:
    text = _text(path)
    return int(text) if text and text.isdigit() else None  # ("max": not limited)


def _said(path: pathlib.Path) -> dict[str, int]:
    rows = (line.split() for line in (_text(path) or "").splitlines())
    return {row[0]: int(row[1]) for row in rows if len(row) == 2 and row[1].isdigit()}
