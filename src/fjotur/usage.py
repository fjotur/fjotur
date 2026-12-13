"""Usage statistics (docs/usage-data.md): four small reports of one subject each, built from facts handed in.

Nothing here reads a file, a clock or the network: whoever calls says what is known (``Facts``), and gets back the
reports as they would be sent, which is also what the page shows before anything is. Each field is coarse on purpose:
a machine is a class (``apple-m-64gb``), a combination of machines not on the public list of common ones is ``other``,
time and tokens are ranges, a model is named only if it is on the public catalogue. No machine's name, no number of
it, no address, nothing anyone asked or was answered goes in.

The pool's reports (A, B, C) are the driver's to send, since every machine of a pool would send the same; every
machine sends its own D.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

VERSION = 1  # what is collected; when it changes, everyone is asked again

GIB = 2**30
# The memory a class is said by: the largest of these that what the machine reports reaches, give or take a tenth (a
# machine with 32 GB reports a little less, what the system keeps for itself), so that every 32 GB machine says 32.
CARD_SIZES = (4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 80)
MAC_SIZES = (8, 16, 18, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512)
X86_SIZES = (8, 16, 32, 64, 128, 256)


def _size(memory_bytes: int | None, sizes: Sequence[int]) -> int | None:
    if not memory_bytes:
        return None
    gb = memory_bytes / GIB
    return max((s for s in sizes if s <= gb * 1.1), default=sizes[0])


def class_of(hardware: Mapping[str, Mapping]) -> str | None:
    """A machine's class, from what it says of its units (kind, model, memory): its card where it has one (what it is
    in a pool for), else its processor. None where it says nothing."""
    found = list(hardware.values())
    card = next((h for h in found if h.get("kind") == "nvidia"), None)
    if card is not None:
        size = _size(card.get("memory_total_bytes"), CARD_SIZES)
        return f"nvidia-{size}gb" if size else "nvidia"
    mac = next((h for h in found if h.get("kind") == "mac"), None)
    if mac is not None:
        size = _size(mac.get("memory_total_bytes"), MAC_SIZES)
        return f"apple-m-{size}gb" if size else "apple-m"
    cpu = next((h for h in found if h.get("kind") == "cpu"), None)
    if cpu is not None:
        size = _size(cpu.get("memory_total_bytes"), X86_SIZES)
        return f"x86-{size}gb" if size else "x86"
    return None


def machines_said(count: int) -> str:
    return "1" if count <= 1 else "2+"


WEEKS = ((1, "<1"), (2, "1-2"), (4, "2-4"), (13, "4-13"))  # under so many weeks -> said so; past the last, "13+"
TOKENS = ((1, "0"), (10_000, "1-10k"), (100_000, "10k-100k"), (1_000_000, "100k-1M"))  # past the last, "1M+"
SPEEDS = ((1, "<1"), (5, "1-5"), (10, "5-10"), (20, "10-20"), (50, "20-50"))  # tokens a second; past the last, "50+"


def _range(value: float, ranges, past: str) -> str:
    return next((said for under, said in ranges if value < under), past)


@dataclass(frozen=True)
class Facts:
    """What is known of this machine and, on the driver, of its pool. ``machines``: each machine of the pool's units'
    hardware, as the machines report it (on the driver; empty elsewhere). ``weeks``: how long the pool has been used.
    ``tokens_week``: tokens the pool wrote this week, None where not known. ``model``: the model the pool serves first;
    named only if on ``catalogue``. ``tokens_per_s``: how fast it wrote lately, None where not measured. ``carried``:
    whether a job went on over another layout this week. ``errors``: kinds of failure this week and how often."""

    driver: bool
    version: str
    os_kind: str
    machines: Sequence[Mapping[str, Mapping]] = ()
    weeks: float = 0.0
    tokens_week: int | None = None
    model: str | None = None
    tokens_per_s: float | None = None
    carried: bool = False
    errors: Mapping[str, int] = field(default_factory=dict)


def reports(facts: Facts, common: Collection[tuple[str, ...]], catalogue: Collection[str]) -> list[dict]:
    """The reports this machine would send this week, in the order the page shows them."""
    out = []
    count = machines_said(len(facts.machines))
    if facts.driver:
        classes = tuple(sorted(c for c in (class_of(m) for m in facts.machines) if c))
        out.append({"topic": "pool", "body": {"machines": count, "classes": list(classes) if classes in common else "other"}})
        used = None if facts.tokens_week is None else facts.tokens_week > 0
        out.append({"topic": "use", "body": {
            "machines": count, "weeks": _range(facts.weeks, WEEKS, "13+"), "used_this_week": used,
            "tokens_this_week": None if facts.tokens_week is None else _range(facts.tokens_week, TOKENS, "1M+")}})
        out.append({"topic": "models", "body": {
            "machines": count, "model": facts.model if facts.model in catalogue else ("other" if facts.model else None),
            "tokens_per_second": None if facts.tokens_per_s is None else _range(facts.tokens_per_s, SPEEDS, "50+"),
            "carried": facts.carried}})
    out.append({"topic": "problems", "body": {"version": facts.version, "os": facts.os_kind,
                                              "errors": {kind: n for kind, n in sorted(facts.errors.items()) if n}}})
    return out


# The common combinations of machine classes, as published (a pool's classes sorted). A combination not here is said
# as "other": a rare one could tell who it is. Started from the classes of the machines this project knows to be
# common; it grows as the device catalog shows what people have.
COMMON: frozenset[tuple[str, ...]] = frozenset({
    *((c,) for c in ("apple-m-16gb", "apple-m-24gb", "apple-m-32gb", "apple-m-36gb", "apple-m-48gb", "apple-m-64gb",
                     "apple-m-96gb", "apple-m-128gb", "nvidia-8gb", "nvidia-12gb", "nvidia-16gb", "nvidia-24gb",
                     "x86-16gb", "x86-32gb", "x86-64gb")),
    ("apple-m-16gb", "nvidia-12gb"), ("apple-m-16gb", "nvidia-16gb"), ("apple-m-16gb", "nvidia-24gb"),
    ("apple-m-24gb", "nvidia-12gb"), ("apple-m-24gb", "nvidia-16gb"), ("apple-m-24gb", "nvidia-24gb"),
    ("apple-m-32gb", "nvidia-12gb"), ("apple-m-32gb", "nvidia-16gb"), ("apple-m-32gb", "nvidia-24gb"),
    ("apple-m-64gb", "nvidia-12gb"), ("apple-m-64gb", "nvidia-16gb"), ("apple-m-64gb", "nvidia-24gb"),
    ("apple-m-16gb", "apple-m-64gb"), ("apple-m-16gb", "apple-m-32gb"), ("apple-m-24gb", "apple-m-64gb"),
    ("nvidia-12gb", "nvidia-24gb"), ("nvidia-24gb", "nvidia-24gb"), ("apple-m-64gb", "apple-m-64gb"),
})
