"""Whose runtime a core computes on, and what is asked of it.

A card is reached through PyTorch by a module of its maker's (``torch.cuda`` for NVIDIA's), which tells how much
of the card's memory is free and held, waits for it, hands memory back, may record a pass to play it again, and
may compile a kernel from text. Each maker also has settings that round sums of products to fewer bits than
32-bit floating point holds, and each has its own; the whole-number core's sums are exact only where none of
them is on. So the core asks its maker for all of this and never the module itself: another maker is one more
file here with its class and one more line in ``for_device``, and the core is not changed.

``Nvidia``: NVIDIA's cards, by ``torch.cuda``. ``Amd``: AMD's, by the same module of a PyTorch built for
ROCm, which names its cards ``cuda`` too. What is asked of that module alike for the two is ``ThroughCuda``, which
each of them is one of: neither has anything from the other. ``Intel``: Intel's, by ``torch.xpu``. ``Plain``: PyTorch's device as it is, with no card memory to tell
and nothing recorded or compiled (the processor standing in for a card: the tests, and
``device_hashes.py --card-device cpu``, go by it, through the same code a card goes by).

A maker's cards that have not yet been checked on a real one, on a system, to give what the processor's core
gives, to the bit, are not in ``TRIED`` for that system: ``for_device`` refuses them unless told to take them
all the same (``untried``), so that nobody computes on them before they have been checked. (A maker's runtime
is another program on each system: AMD's on Windows is not what it is on Linux.)
"""

from __future__ import annotations

import os

from .amd import (
    _AMD_FEWS_EACH_BY_MATRICES,
    AMD_BYTES_BY_MATRICES,
    AMD_FEWS_EACH_GROUPS,
    AMD_FIVES_EACH_BY_MATRICES,
    AMD_FOURS_EACH_BY_MATRICES,
    AMD_SIXES_BY_MATRICES,
    AMD_THREES_EACH_BY_MATRICES,
    AMD_THREES_EACH_GROUPS,
    Amd,
    memory_the_kernel_counts,
)
from .base import ByMatrices, Maker, Plain
from .intel import Intel
from .nvidia import (
    NVIDIA_BYTES_BY_MATRICES,
    NVIDIA_SIXES_BY_MATRICES,
    NVIDIA_SIXES_GROUPS,
    NVIDIA_THREES_EACH_BY_MATRICES,
    NVIDIA_THREES_EACH_GROUPS,
    Nvidia,
)
from .texts import SIX_BITS_AS_BYTES, THREE_BITS_AS_BYTES
from .through_cuda import ThroughCuda

# Every name the makers' files give is had from here as well: what is outside asks this module and not a maker's file.
__all__ = [
    "AMD_BYTES_BY_MATRICES",
    "AMD_FEWS_EACH_GROUPS",
    "AMD_FIVES_EACH_BY_MATRICES",
    "AMD_FOURS_EACH_BY_MATRICES",
    "AMD_SIXES_BY_MATRICES",
    "AMD_THREES_EACH_BY_MATRICES",
    "AMD_THREES_EACH_GROUPS",
    "NVIDIA_BYTES_BY_MATRICES",
    "NVIDIA_SIXES_BY_MATRICES",
    "NVIDIA_SIXES_GROUPS",
    "NVIDIA_THREES_EACH_BY_MATRICES",
    "NVIDIA_THREES_EACH_GROUPS",
    "SIX_BITS_AS_BYTES",
    "THREE_BITS_AS_BYTES",
    "TRIED",
    "_AMD_FEWS_EACH_BY_MATRICES",
    "Amd",
    "ByMatrices",
    "Intel",
    "Maker",
    "Nvidia",
    "Plain",
    "ThroughCuda",
    "for_device",
    "memory_the_kernel_counts",
    "this_system",
]

# Makers whose cards have given, on a real one, what the processor's core gives: on the systems named (None: on
# any, as the core went before there was more than one maker). AMD's are not here yet: one kind of them has given it on
# Linux, but a maker's name lets every kind through, and memory given back there goes on being counted as used, so
# that a card which has recorded many passes says it is full.
TRIED: dict = {"nvidia": None, "plain": None}


def this_system(system=None, release=None) -> str:
    """The system a card is reached on, as ``TRIED`` names it: ``platform.system()``'s name, but ``WSL2`` for Linux
    under Windows, whose cards are reached through Windows' driver and are checked apart."""
    import platform

    system = system or platform.system()
    if system == "Linux" and "microsoft" in (release if release is not None else platform.release()).lower():
        return "WSL2"
    return system


def for_device(device, t, untried: bool = False, system: str | None = None) -> Maker:
    """The maker whose runtime a PyTorch device of this type is reached by: ``cuda`` is AMD's where this PyTorch
    was built for ROCm, NVIDIA's otherwise; ``xpu`` is Intel's. ``system``: the one this runs on (``this_system()`` if not said). One not in
    ``TRIED`` for it is refused unless ``untried``."""
    kind = getattr(device, "type", None) or str(device).split(":")[0]
    if kind == "cuda":
        maker = Amd(t, kept_back=os.environ.get("HIP_HIDDEN_FREE_MEM", "0") not in ("", "0")) if getattr(t.version, "hip", None) else Nvidia(t)
    else:
        maker = Intel(t) if kind == "xpu" else Plain(t)
    system = system or this_system()
    if not untried and (maker.name not in TRIED or (TRIED[maker.name] is not None and system not in TRIED[maker.name])):
        raise NotImplementedError(f"the card's core has not yet been checked on {maker.name}'s cards on {system} to compute "
                                  "what the processor's does: it does not compute on them there yet")
    return maker
