import base64
import hashlib
import shutil
import struct
import subprocess

import pytest

from fjotur import signed

# RFC 8032, section 7.1, tests 1 and 2.
RFC = [
    ("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
    ("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"),
]
SSH_KEYGEN = shutil.which("ssh-keygen")
NAMESPACE = "fjotur-release"


@pytest.mark.parametrize("public,message,signature", RFC)
def test_ed25519_as_the_rfc_gives_it(public, message, signature):
    public, message, signature = bytes.fromhex(public), bytes.fromhex(message), bytes.fromhex(signature)
    assert signed.ed25519_verify(public, message, signature)
    assert not signed.ed25519_verify(public, message + b"x", signature)
    assert not signed.ed25519_verify(public, message, signature[:-1] + bytes([signature[-1] ^ 1]))


# A software Ed25519 signer, for making the hardware key's signatures here (no key is plugged in for a test); what it
# makes is checked by OpenSSH too, so this is not the code checking itself.
def _sign(seed: bytes, message: bytes) -> tuple[bytes, bytes]:
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little") & ((1 << 254) - 8) | (1 << 254)

    def encoded(point):
        x, y, z, _ = point
        inverse = pow(z, signed._P - 2, signed._P)
        x, y = x * inverse % signed._P, y * inverse % signed._P
        return (y | ((x & 1) << 255)).to_bytes(32, "little")

    public = encoded(signed._times(a, signed._B))
    r = int.from_bytes(hashlib.sha512(h[32:] + message).digest(), "little") % signed._L
    big_r = encoded(signed._times(r, signed._B))
    k = int.from_bytes(hashlib.sha512(big_r + public + message).digest(), "little") % signed._L
    return public, big_r + ((r + k * a) % signed._L).to_bytes(32, "little")


def _s(data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + data


def _hardware_signature(message: bytes, *, flags: int = signed.USER_PRESENT | signed.USER_VERIFIED,
                        application: bytes = b"ssh:fjotur-release", namespace: str = NAMESPACE) -> tuple[str, str]:
    """A signature as ``ssh-keygen -Y sign`` makes it with an ``ed25519-sk`` key; and that key's public line."""
    seed = b"\x07" * 32
    public, _ = _sign(seed, b"")
    key = _s(signed.SK_ED25519.encode()) + _s(public) + _s(application)
    to_sign = b"SSHSIG" + _s(namespace.encode()) + _s(b"") + _s(b"sha512") + _s(hashlib.sha512(message).digest())
    counter = 7
    asserted = hashlib.sha256(application).digest() + bytes([flags]) + struct.pack(">I", counter) + hashlib.sha256(to_sign).digest()
    _, raw = _sign(seed, asserted)
    signature = _s(signed.SK_ED25519.encode()) + _s(raw) + bytes([flags]) + struct.pack(">I", counter)
    blob = b"SSHSIG" + struct.pack(">I", 1) + _s(key) + _s(namespace.encode()) + _s(b"") + _s(b"sha512") + _s(signature)
    text = base64.b64encode(blob).decode()
    armored = "-----BEGIN SSH SIGNATURE-----\n" + "\n".join(text[i:i + 70] for i in range(0, len(text), 70)) + "\n-----END SSH SIGNATURE-----\n"
    return armored, f"{signed.SK_ED25519} {base64.b64encode(key).decode()} test"


def test_a_hardware_keys_signature_is_checked_and_openssh_agrees(tmp_path):
    message = b'{"version": "1.5.0"}\n'
    armored, line = _hardware_signature(message)
    key = signed.public_key(line)
    assert signed.verify(armored, message, NAMESPACE, [key]) == key
    with pytest.raises(signed.Bad, match="does not match"):
        signed.verify(armored, message + b" ", NAMESPACE, [key])
    with pytest.raises(signed.Bad, match="not trusted"):
        signed.verify(armored, message, NAMESPACE, [])
    with pytest.raises(signed.Bad, match="signed for"):
        signed.verify(armored, message, "something-else", [key])
    if SSH_KEYGEN:
        (tmp_path / "message").write_bytes(message)
        (tmp_path / "message.sig").write_text(armored)
        (tmp_path / "allowed").write_text(f"owner {line}\n")
        done = subprocess.run([SSH_KEYGEN, "-Y", "verify", "-f", str(tmp_path / "allowed"), "-I", "owner", "-n", NAMESPACE,
                               "-s", str(tmp_path / "message.sig")], input=message, capture_output=True)
        assert done.returncode == 0, done.stderr


def test_a_hardware_key_must_have_been_touched_and_its_pin_given():
    message = b"m"
    untouched, line = _hardware_signature(message, flags=signed.USER_VERIFIED)
    with pytest.raises(signed.Bad, match="not touched"):
        signed.verify(untouched, message, NAMESPACE, [signed.public_key(line)])
    no_pin, line = _hardware_signature(message, flags=signed.USER_PRESENT)
    with pytest.raises(signed.Bad, match="PIN"):
        signed.verify(no_pin, message, NAMESPACE, [signed.public_key(line)])
    assert signed.verify(no_pin, message, NAMESPACE, [signed.public_key(line)], need_pin=False)


@pytest.mark.skipif(SSH_KEYGEN is None, reason="needs OpenSSH's ssh-keygen")
def test_what_ssh_keygen_signs_with_an_ordinary_key_is_checked(tmp_path):
    subprocess.run([SSH_KEYGEN, "-q", "-t", "ed25519", "-N", "", "-C", "test", "-f", str(tmp_path / "key")], check=True)
    message = b"a release manifest\n"
    (tmp_path / "manifest").write_bytes(message)
    subprocess.run([SSH_KEYGEN, "-q", "-Y", "sign", "-f", str(tmp_path / "key"), "-n", NAMESPACE, str(tmp_path / "manifest")],
                   check=True, capture_output=True)
    armored = (tmp_path / "manifest.sig").read_text()
    key = signed.public_key((tmp_path / "key.pub").read_text())
    assert signed.verify(armored, message, NAMESPACE, [key]) == key
    with pytest.raises(signed.Bad):
        signed.verify(armored, b"another manifest\n", NAMESPACE, [key])
