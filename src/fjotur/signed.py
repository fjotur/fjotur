"""Checking what the owner signed: an OpenSSH signature (``ssh-keygen -Y sign``, the SSHSIG format) made with an
Ed25519 key, on a hardware key (``sk-ssh-ed25519@openssh.com``, FIDO2) or not (``ssh-ed25519``).

Standard library only, and nothing else of this package: the installer carries this file and checks a release with it
before anything is installed, when there is nothing but Python itself. So Ed25519 is written out here (RFC 8032's
verification; it handles only public data, so it need not take the same time for every input).

The formats are OpenSSH's own (PROTOCOL.sshsig, PROTOCOL.u2f), so anyone can check the same signature with
``ssh-keygen -Y verify`` and need not trust this code.
"""

from __future__ import annotations

import base64
import hashlib
import struct

# --- Ed25519 (RFC 8032, section 5.1.7) ---

_P = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = -121665 * pow(121666, _P - 2, _P) % _P
_I = pow(2, (_P - 1) // 4, _P)  # a square root of -1
_BY = 4 * pow(5, _P - 2, _P) % _P


def _x_of(y: int, sign: int) -> int | None:
    if y >= _P:
        return None
    xx = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P) % _P
    if xx == 0:
        return None if sign else 0
    x = pow(xx, (_P + 3) // 8, _P)
    if (x * x - xx) % _P:
        x = x * _I % _P
    if (x * x - xx) % _P:
        return None
    if x & 1 != sign:
        x = _P - x
    return x


_B = (_x_of(_BY, 0), _BY, 1, _x_of(_BY, 0) * _BY % _P)  # extended coordinates (X, Y, Z, T)
_ZERO = (0, 1, 1, 0)


def _add(a, b):
    x1, y1, z1, t1 = a
    x2, y2, z2, t2 = b
    aa = (y1 - x1) * (y2 - x2) % _P
    bb = (y1 + x1) * (y2 + x2) % _P
    cc = 2 * t1 * t2 * _D % _P
    dd = 2 * z1 * z2 % _P
    e, f, g, h = bb - aa, dd - cc, dd + cc, bb + aa
    return (e * f % _P, g * h % _P, f * g % _P, e * h % _P)


def _times(n: int, point):
    result = _ZERO
    while n:
        if n & 1:
            result = _add(result, point)
        point = _add(point, point)
        n >>= 1
    return result


def _same(a, b) -> bool:
    return (a[0] * b[2] - b[0] * a[2]) % _P == 0 and (a[1] * b[2] - b[1] * a[2]) % _P == 0


def _decoded(data: bytes):
    if len(data) != 32:
        return None
    y = int.from_bytes(data, "little")
    sign = y >> 255
    y &= (1 << 255) - 1
    x = _x_of(y, sign)
    return None if x is None else (x, y, 1, x * y % _P)


def ed25519_verify(public: bytes, message: bytes, signature: bytes) -> bool:
    """Whether ``signature`` is ``public``'s Ed25519 signature of ``message``."""
    if len(signature) != 64:
        return False
    a, r = _decoded(public), _decoded(signature[:32])
    s = int.from_bytes(signature[32:], "little")
    if a is None or r is None or s >= _L:
        return False
    k = int.from_bytes(hashlib.sha512(signature[:32] + public + message).digest(), "little") % _L
    return _same(_times(s, _B), _add(r, _times(k, a)))


# --- OpenSSH's wire format and SSHSIG ---

ED25519 = "ssh-ed25519"
SK_ED25519 = "sk-ssh-ed25519@openssh.com"
USER_PRESENT, USER_VERIFIED = 0x01, 0x04  # FIDO2 flags: the key was touched; its PIN was given


class Bad(ValueError):
    """Not a good signature, and why."""


class _Reader:
    def __init__(self, data: bytes):
        self.data, self.at = data, 0

    def take(self, n: int) -> bytes:
        if self.at + n > len(self.data):
            raise Bad("cut short")
        got = self.data[self.at:self.at + n]
        self.at += n
        return got

    def uint32(self) -> int:
        return struct.unpack(">I", self.take(4))[0]

    def string(self) -> bytes:
        return self.take(self.uint32())

    def done(self) -> None:
        if self.at != len(self.data):
            raise Bad("more than was expected")


def _string(data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + data


def public_key(line: str) -> bytes:
    """The key itself (its wire form) from a public key line, ``<type> <base64> [comment]`` (a ``.pub`` file's line)."""
    words = line.split()
    if len(words) < 2:
        raise Bad("not a public key line")
    blob = base64.b64decode(words[1], validate=True)
    if _Reader(blob).string().decode() != words[0]:
        raise Bad("the key's type and its contents disagree")
    return blob


def _armored(text: str) -> bytes:
    lines = [line.strip() for line in text.strip().splitlines()]
    if not lines or lines[0] != "-----BEGIN SSH SIGNATURE-----" or lines[-1] != "-----END SSH SIGNATURE-----":
        raise Bad("not an SSH signature")
    return base64.b64decode("".join(lines[1:-1]), validate=True)


def verify(signature_text: str, message: bytes, namespace: str, trusted: list[bytes], *, need_pin: bool = True) -> bytes:
    """Check an ``ssh-keygen -Y sign -n <namespace>`` signature of ``message`` by one of the ``trusted`` keys (wire
    forms, from ``public_key``). A hardware key's signature must say it was touched, and, with ``need_pin``, that its
    PIN was given. Returns the key that signed; raises ``Bad`` otherwise."""
    blob = _Reader(_armored(signature_text))
    if blob.take(6) != b"SSHSIG" or blob.uint32() != 1:
        raise Bad("not version 1 of the SSH signature format")
    key, said_namespace, _reserved, hash_name, signature = (blob.string() for _ in range(5))
    blob.done()
    if said_namespace.decode() != namespace:
        raise Bad(f"signed for {said_namespace.decode()!r}, not {namespace!r}")
    if key not in trusted:
        raise Bad("signed by a key that is not trusted")
    hashes = {b"sha512": hashlib.sha512, b"sha256": hashlib.sha256}
    if hash_name not in hashes:
        raise Bad(f"an unknown hash {hash_name!r}")
    signed = b"SSHSIG" + _string(namespace.encode()) + _string(_reserved) + _string(hash_name) + _string(hashes[hash_name](message).digest())

    pk = _Reader(key)
    kind = pk.string().decode()
    point = pk.string()
    application = pk.string() if kind == SK_ED25519 else None
    pk.done()
    sig = _Reader(signature)
    if sig.string().decode() != kind:
        raise Bad("the signature's type is not its key's")
    raw = sig.string()
    if kind == ED25519:
        sig.done()
        if not ed25519_verify(point, signed, raw):
            raise Bad("the signature does not match")
        return key
    if kind != SK_ED25519:
        raise Bad(f"a key type that is not checked here: {kind}")
    flags, counter = sig.take(1)[0], sig.uint32()
    sig.done()
    if not flags & USER_PRESENT:
        raise Bad("the hardware key was not touched")
    if need_pin and not flags & USER_VERIFIED:
        raise Bad("the hardware key's PIN was not given")
    # What a FIDO2 key signs (PROTOCOL.u2f): the application's hash, the flags, the counter, then the message's hash.
    asserted = hashlib.sha256(application).digest() + bytes([flags]) + struct.pack(">I", counter) + hashlib.sha256(signed).digest()
    if not ed25519_verify(point, asserted, raw):
        raise Bad("the signature does not match")
    return key
