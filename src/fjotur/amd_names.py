"""The name an AMD graphics card is sold by, from its numbers, as AMD's own table has it.

The installer carries this file with it and asks before the package is there, so it needs the standard library alone.
"""

from __future__ import annotations

from typing import Callable

# Where AMD's driver packages keep their table of cards' names (ROCm's first: the system's may be older than the card)
AMD_IDS = ("/opt/amdgpu/share/libdrm/amdgpu.ids", "/usr/share/libdrm/amdgpu.ids")


def ids_name(read: Callable[[str], str], device: str | None, revision: str | None) -> str | None:
    """The card's name in AMD's own table (lines ``7590,\tC0,\tAMD Radeon RX 9060 XT``), by PCI number and revision."""
    if not device or not revision:
        return None
    key = (device.lower().removeprefix("0x"), revision.lower().removeprefix("0x"))
    for path in AMD_IDS:
        try:
            table = read(path)
        except OSError:
            continue
        for line in table.splitlines():
            parts = [part.strip() for part in line.split(",", 2)]
            if len(parts) == 3 and (parts[0].lower(), parts[1].lower()) == key:
                return parts[2]
    return None
