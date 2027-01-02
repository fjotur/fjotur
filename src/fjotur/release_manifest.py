"""A release's manifest: what the owner signs, and what a machine checks before installing or upgrading.

The manifest is a small JSON file: the product, the channel, the version, when it was published and when the signature
stops counting, and every file of the release with its size and sha256 (the wheel, the installers, the pinned
dependency lists of each platform). The owner signs its exact bytes with ``ssh-keygen -Y sign -n fjotur-release``
(``signed``), after rebuilding the release on their own machine and finding it the same as what CI built.

A machine remembers the newest version it has accepted (``Seen``) and never takes an older one, so an old release with a
known flaw, still validly signed, cannot be served to it again. A manifest past its expiry does not stop what already
runs; it says the newest release may be kept from this machine, so whoever holds updates back cannot do it unseen.

Standard library only, with ``signed``: the installer carries both files and checks a release before installing it.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import time
from dataclasses import dataclass

from fjotur import signed

NAMESPACE = "fjotur-release"
# The owner's signing keys (public lines, as ``ssh-keygen`` writes them in a ``.pub`` file): the one releases are signed
# with and its spare, kept apart. Both are passphrase-protected software keys for now; a hardware key comes in with a
# release one of these signed, and the one it replaces goes out the same way.
TRUSTED: tuple[str, ...] = (
    "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOFjKzjpWF9/MAwoH307+drxzvLI9e1qWPYTBIKphnpm fjotur-release",
    "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIIw4mbLSYXg4ve1yPGNZBBVaBq9dD6DRw0eX4K2jrP/F fjotur-release-spare",
)
PRODUCT = "fjotur"
DAYS = 90  # how long a signature counts; the owner signs the same manifest again to make it longer
_VERSION = re.compile(r"(\d+)\.(\d+)\.(\d+)")


def version_key(version: str) -> tuple[int, int, int]:
    found = _VERSION.fullmatch(version)
    if not found:
        raise signed.Bad(f"not a version: {version!r}")
    return tuple(int(part) for part in found.groups())


def write(version: str, files: dict[str, bytes], *, channel: str = "stable", now: float | None = None,
          days: int = DAYS) -> bytes:
    """A manifest's bytes for ``files`` (name: contents), as the owner then signs them."""
    version_key(version)
    published = int(time.time() if now is None else now)
    body = {
        "product": PRODUCT,
        "channel": channel,
        "version": version,
        "published": published,
        "expires": published + days * 86400,
        "files": {name: {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()} for name, data in sorted(files.items())},
    }
    return (json.dumps(body, indent=1, sort_keys=True) + "\n").encode()


@dataclass(frozen=True)
class Release:
    version: str
    channel: str
    published: int
    expires: int
    files: dict[str, dict]
    key: bytes  # the owner's key that signed it

    def expired(self, now: float) -> bool:
        return now >= self.expires

    def check_file(self, name: str, data: bytes) -> None:
        """Raises ``signed.Bad`` unless ``data`` is the file ``name`` this release lists."""
        listed = self.files.get(name)
        if listed is None:
            raise signed.Bad(f"{name} is not a file of release {self.version}")
        if len(data) != listed["size"] or hashlib.sha256(data).hexdigest() != listed["sha256"]:
            raise signed.Bad(f"{name} is not the file release {self.version} signed")


class Seen:
    """The newest release this machine has accepted, kept in a small file in its settings folder (a reinstall reads
    it too)."""

    def __init__(self, path: pathlib.Path):
        self._path = path

    def newest(self, channel: str) -> tuple[str, int] | None:
        try:
            found = json.loads(self._path.read_text(encoding="utf-8")).get(channel)
        except (OSError, ValueError):
            return None
        return (found["version"], found["published"]) if found else None

    def accept(self, release: Release) -> None:
        try:
            kept = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            kept = {}
        kept[release.channel] = {"version": release.version, "published": release.published}
        self._path.parent.mkdir(parents=True, exist_ok=True)
        partial = self._path.with_suffix(".partial")
        partial.touch(mode=0o600)  # (not by ``only_the_owners``: an installer carries this file without it)
        partial.write_text(json.dumps(kept, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        partial.replace(self._path)


def check(manifest: bytes, signature: str, trusted: list[bytes], seen: Seen, *, channel: str = "stable",
          now: float | None = None) -> Release:
    """The release ``manifest`` describes, once its signature is one of ``trusted``'s and it is not older than what
    ``seen`` has accepted; raises ``signed.Bad`` otherwise. It does not accept the release into ``seen``: the caller does
    that once the release is installed."""
    key = signed.verify(signature, manifest, NAMESPACE, trusted)
    try:
        body = json.loads(manifest)
        release = Release(version=body["version"], channel=body["channel"], published=int(body["published"]),
                          expires=int(body["expires"]), files=dict(body["files"]), key=key)
        product = body["product"]
    except (ValueError, KeyError, TypeError) as e:
        raise signed.Bad(f"not a release manifest: {e}") from e
    if product != PRODUCT:
        raise signed.Bad(f"a manifest of {product!r}, not of {PRODUCT!r}")
    if release.channel != channel:
        raise signed.Bad(f"a release of the {release.channel!r} channel, not {channel!r}")
    for name, listed in release.files.items():
        if not isinstance(listed, dict) or not re.fullmatch(r"[0-9a-f]{64}", str(listed.get("sha256"))) or not isinstance(listed.get("size"), int):
            raise signed.Bad(f"{name}: not listed with its size and sha256")
    version, newest = version_key(release.version), seen.newest(channel)
    if newest is not None:
        if version < version_key(newest[0]):
            raise signed.Bad(f"release {release.version} is older than {newest[0]}, which this machine already has")
        if version == version_key(newest[0]) and release.published < newest[1]:
            raise signed.Bad(f"an older signing of release {release.version} than this machine has seen")
    return release
